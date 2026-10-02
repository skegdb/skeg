//! The conversion proper: what a 0.7 source holds - its indexes' live rows,
//! their payloads, its KV records - read apart from the engine, carried into
//! the destination through the store's own write path, and verified after a
//! reopen against what was read.
//!
//! What the source holds is decided as 0.7 serves it, shard by shard:
//!
//! - a row is live if the replay of its index leaves it, on the shard its id
//!   routes to;
//! - a record keyed like a payload blob of a live row, on that row's shard,
//!   is the row's payload; a GET of the same key, if it routes there, also
//!   read it, and that KV observation is carried too;
//! - any other record a GET reaches (its key routes to its shard) is a KV
//!   record, carried as it is - the reserved namespace included;
//! - anything else is not decided: a blob-shaped record of a row that is not
//!   live (a stale blob or a user's record, the store cannot say), a record
//!   no read of 0.7 reaches, an index of a tenant (not qualified), a defect
//!   of the reader. Each makes the conversion INCOMPLETE: nothing is written
//!   and the destination stays marked.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use bytes::Bytes;
use futures_util::stream::{self, StreamExt};

use super::source072::{self, Defect};
use super::{Destination, SourceLocks};
use crate::shard::{ShardError, ShardSet, shard_for};

/// The 0.7 payload blob key: tenant, marker, name, id.
const BLOB_MARKER: &[u8] = b"\0vp";
/// The tier an index from the older registry, which records none, is
/// created with: the one this build creates an index with by default.
const DEFAULT_KIND: u8 = 4;
const DISK_BACKEND: u8 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SourceIndex {
    pub dim: u32,
    pub kind: Option<u8>,
    pub rows: BTreeMap<u64, Vec<u32>>,
}

/// What the source holds, as 0.7 serves it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct SourceContent {
    pub indexes: BTreeMap<String, SourceIndex>,
    pub payloads: BTreeMap<(String, u64), Vec<u8>>,
    /// Every record a GET reaches, payload observations included.
    pub kv: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The routed indexes, carried by hash.
    pub routed: Vec<RoutedCarried>,
}

/// Whose the old layout's long keys are. The old layout stored an
/// anonymous key raw and a tenant's as `T ‖ k`: a key of sixteen bytes or
/// more whose first sixteen are not zero is either, and nothing in the store
/// says which. The operator's declaration does, for the whole store; without
/// one, such a key leaves the conversion incomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixedKeys {
    Undeclared,
    /// Each is the key, after its prefix, of the tenant the prefix names.
    Tenant,
    /// Each is the anonymous subject's, whole.
    Anonymous,
}

/// A source key's destination in the owner-prefixed key space, or `None`
/// when only a declaration can say. A key shorter than an owner, or whose
/// first sixteen bytes are zero, is the anonymous subject's and kept whole -
/// the zeros are part of it, never taken for its owner.
fn destination_key(key: &[u8], prefixed: PrefixedKeys) -> Option<Vec<u8>> {
    use skeg_core::keyspace::{OWNER_LEN, stored};
    let anonymous = key.len() < OWNER_LEN || key[..OWNER_LEN] == [0u8; OWNER_LEN];
    match (anonymous, prefixed) {
        (true, _) | (false, PrefixedKeys::Anonymous) => Some(stored(0, key)),
        (false, PrefixedKeys::Tenant) => Some(key.to_vec()),
        (false, PrefixedKeys::Undeclared) => None,
    }
}

/// What was carried, once verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Carried {
    pub indexes: usize,
    pub rows: usize,
    pub payloads: usize,
    pub kv: usize,
    /// KV records of the reserved namespace among `kv`: carried and
    /// readable, and, as every key of that namespace, no user KV command
    /// writes or deletes them in this build.
    pub reserved_kv: usize,
    /// Indexes the source routed, now placed by hash.
    pub routed: Vec<RoutedCarried>,
    /// The declaration the conversion ran under, and how many keys it decided.
    pub prefixed: (PrefixedKeys, usize),
}

/// A routed index of the source, carried to a destination placed by hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedCarried {
    pub name: String,
    /// The source router's epoch.
    pub epoch: u64,
    /// Copies beyond the first of an id, found identical and not carried.
    pub copies_collapsed: usize,
    pub ids: usize,
}

/// How the conversion of the rows ended, short of an error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Converted {
    /// Carried and verified after a reopen.
    Verified(Carried),
    /// Not carried: what could not be decided, each said.
    Incomplete(Vec<String>),
}

/// The tenant an index belongs to: none for a plain name; for a scoped one,
/// the 16 bytes its 32 hex digits spell, little-endian, as 0.7 wrote them.
fn index_tenant(name: &str) -> Result<u128, String> {
    let Some((hex, rest)) = name.split_once("::") else {
        return Ok(0);
    };
    // Bytes, not string slices: a name is UTF-8, and a digit pair cut inside
    // a character is no pair at all. Lowercase only: the engine writes the
    // prefix lowercase and refuses to open any other spelling of it.
    let digits = hex.as_bytes();
    let lower_hex = |b: &u8| matches!(b, b'0'..=b'9' | b'a'..=b'f');
    let bytes: Option<Vec<u8>> = (digits.len() == 32 && digits.iter().all(lower_hex) && !rest.is_empty())
        .then(|| digits.chunks(2).map(|p| u8::from_str_radix(std::str::from_utf8(p).ok()?, 16).ok()).collect())
        .flatten();
    match bytes {
        Some(b) if b.iter().any(|x| *x != 0) => Ok(u128::from_le_bytes(b.try_into().expect("16 bytes"))),
        _ => Err(format!("index {name} names no tenant: its prefix is not one tenant's 32 lowercase hex digits")),
    }
}

fn defect_line(d: &Defect) -> String {
    match d.offset {
        Some(at) => format!("{} at byte {at}: {:?}: {}", d.file.display(), d.kind, d.detail),
        None => format!("{}: {:?}: {}", d.file.display(), d.kind, d.detail),
    }
}

/// `(tenant, name, id)` of a 0.7 payload blob key naming an index of the
/// source.
fn blob_of<'a>(key: &'a [u8], names: &BTreeSet<&str>) -> Option<(u128, &'a str, u64)> {
    let head = 16 + BLOB_MARKER.len();
    if key.len() < head + 1 + 8 || &key[16..head] != BLOB_MARKER {
        return None;
    }
    let name = std::str::from_utf8(&key[head..key.len() - 8]).ok()?;
    if !names.contains(name) {
        return None;
    }
    let tenant = u128::from_le_bytes(key[..16].try_into().expect("16 bytes"));
    let id = u64::from_le_bytes(key[key.len() - 8..].try_into().expect("8 bytes"));
    Some((tenant, name, id))
}

/// Read what the source holds. `Ok(Err(..))` lists what could not be
/// decided; `Err` is an I/O failure.
pub(crate) async fn read_source(locks: &SourceLocks) -> io::Result<Result<SourceContent, Vec<String>>> {
    let n = locks.shards().len();
    let vectors = source072::read_vectors(locks)?;
    if !vectors.whole() {
        // Damage in the indexes decides the outcome; their records are not
        // read past it.
        return Ok(Err(vectors.defects.iter().map(defect_line).collect()));
    }
    let mut undecided = Vec::new();
    let mut content = SourceContent::default();
    // A routed index: a router sidecar at the root says where rows went.
    let mut routers = BTreeMap::new();
    for ix in &vectors.indexes {
        if routers.contains_key(&ix.name) {
            continue;
        }
        match source072::read_router(locks, &ix.name, ix.base.dim)? {
            None => {}
            Some(Ok(r)) => {
                routers.insert(ix.name.clone(), r);
            }
            Some(Err(d)) => undecided.push(defect_line(&d)),
        }
    }
    // Per routed index, every copy of every id, by shard.
    type Copies = BTreeMap<u64, Vec<(usize, Vec<u32>)>>;
    let mut copies: BTreeMap<String, Copies> = BTreeMap::new();
    for ix in &vectors.indexes {
        if let Err(why) = index_tenant(&ix.name) {
            undecided.push(why);
            continue;
        }
        let kind = vectors
            .registries
            .iter()
            .find(|(s, _)| *s == ix.shard)
            .and_then(|(_, r)| r.as_ref())
            .and_then(|r| r.entries.iter().find(|e| e.name == ix.name))
            .and_then(|e| e.kind);
        let entry = content.indexes.entry(ix.name.clone()).or_insert_with(|| SourceIndex {
            dim: ix.base.dim,
            kind,
            rows: BTreeMap::new(),
        });
        if entry.dim != ix.base.dim {
            undecided.push(format!("index {} has dim {} on shard-{} and {} elsewhere", ix.name, ix.base.dim, ix.shard, entry.dim));
        }
        let routed = routers.contains_key(&ix.name);
        for (id, v) in source072::replay(&ix.base.rows, &ix.wal) {
            if routed {
                copies.entry(ix.name.clone()).or_default().entry(id).or_default().push((ix.shard, v));
            } else if shard_for(&id.to_le_bytes(), n) != ix.shard {
                undecided.push(format!("row {id} of {} is on shard-{}, where no read of it goes", ix.name, ix.shard));
            } else {
                entry.rows.insert(id, v);
            }
        }
    }
    // One logical row per routed id, and only if every copy is the same.
    let mut copy_shards: BTreeMap<(String, u64), Vec<usize>> = BTreeMap::new();
    for (name, ids) in &copies {
        let mut collapsed = 0;
        for (id, cs) in ids {
            copy_shards.insert((name.clone(), *id), cs.iter().map(|(s, _)| *s).collect());
            collapsed += cs.len() - 1;
            if cs.iter().all(|(_, v)| *v == cs[0].1) {
                content.indexes.get_mut(name).expect("an index of the source").rows.insert(*id, cs[0].1.clone());
            } else {
                let on: Vec<String> = cs.iter().map(|(s, _)| format!("shard-{s}")).collect();
                undecided.push(format!("copies of row {id} of {name} differ ({})", on.join(", ")));
            }
        }
        content.routed.push(RoutedCarried {
            name: name.clone(),
            epoch: routers[name].epoch,
            copies_collapsed: collapsed,
            ids: ids.len(),
        });
    }
    let names: BTreeSet<&str> = content.indexes.keys().map(String::as_str).collect();
    let mut payloads = BTreeMap::new();
    // The payload record each copy of a routed row has on its own shard.
    let mut copy_payloads: BTreeMap<(String, u64), BTreeMap<usize, Vec<u8>>> = BTreeMap::new();
    let mut kv = BTreeMap::new();
    for shard in locks.shards() {
        let (path, lock) = locks.shard_held(shard)?;
        // Recovery takes the first unreadable record for the end of the log:
        // what follows it would be missing from the source and from the
        // verification alike. Every segment read to a determinate end first.
        let scanned = path.clone();
        let report = tokio::task::spawn_blocking(move || skeg_core::verify::verify_store(&scanned))
            .await
            .map_err(io::Error::other)?
            .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
        if report.structure != skeg_core::verify::Structure::Intact {
            let found: Vec<String> = report
                .segments
                .iter()
                .filter_map(|s| s.finding.as_ref().map(|f| format!("segment {}: {f:?}", s.id)))
                .chain((report.snapshot != skeg_core::verify::SnapshotCheck::Absent)
                    .then(|| format!("snapshot: {:?}", report.snapshot)))
                .collect();
            undecided.push(format!(
                "shard-{shard}: the value log is {} and its records are not read: {}",
                format!("{:?}", report.structure).to_lowercase(),
                found.join("; ")
            ));
            continue;
        }
        let vlog =skeg_core::vlog::VLog::open_read_only_held(&path, lock)
            .await
            .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
        let mut keys = vlog.keys();
        keys.sort_unstable();
        for key in keys {
            let value = vlog
                .get(&key)
                .await
                .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?
                .ok_or_else(|| io::Error::other(format!("{}: a listed key has no value", path.display())))?
                .to_vec();
            let reached = shard_for(&key, n) == shard;
            if let Some((tenant, name, id)) = blob_of(&key, &names) {
                let on_its_shard = shard_for(&id.to_le_bytes(), n) == shard;
                let live = content.indexes[name].rows.contains_key(&id);
                let owner = index_tenant(name).expect("an index read above");
                if tenant != owner {
                    undecided.push(format!(
                        "shard-{shard} holds a record keyed like the payload of row {id} of {name} under tenant \
                         {tenant:#x}, and the index is tenant {owner:#x}'s"
                    ));
                    continue;
                }
                if routers.contains_key(name) {
                    match copy_shards.get(&(name.to_owned(), id)) {
                        Some(on) if on.contains(&shard) => {
                            copy_payloads.entry((name.to_owned(), id)).or_default().insert(shard, value.clone());
                        }
                        _ => {
                            undecided.push(format!(
                                "shard-{shard} holds no copy of row {id} of {name}, and a record keyed like its \
                                 payload: a stale blob or a user's record"
                            ));
                            continue;
                        }
                    }
                } else if on_its_shard && live {
                    payloads.insert((name.to_owned(), id), value.clone());
                } else if on_its_shard {
                    undecided.push(format!(
                        "shard-{shard} holds a record keyed like the payload of row {id} of {name}, which is \
                         not live: a stale blob or a user's record"
                    ));
                    continue;
                } else if !reached {
                    undecided.push(format!("shard-{shard} holds a payload-shaped record of {name} {id} no read reaches"));
                    continue;
                }
            } else if !reached {
                undecided.push(format!("shard-{shard} holds a record no GET reaches (its key routes elsewhere)"));
                continue;
            }
            if reached {
                kv.insert(key, value);
            }
        }
    }
    // A routed row's payload: what every copy's shard holds for it - absent
    // and empty told apart - or nothing decided.
    for ((name, id), on) in &copy_shards {
        let held = copy_payloads.get(&(name.clone(), *id));
        let per: Vec<Option<&Vec<u8>>> = on.iter().map(|s| held.and_then(|h| h.get(s))).collect();
        if per.iter().all(|p| *p == per[0]) {
            if let Some(p) = per[0] {
                payloads.insert((name.clone(), *id), p.clone());
            }
        } else {
            undecided.push(format!("payloads of row {id} of {name} differ between its copies"));
        }
    }
    content.payloads = payloads;
    content.kv = kv;
    Ok(if undecided.is_empty() { Ok(content) } else { Err(undecided) })
}

fn bits_to_f32(v: &[u32]) -> Vec<f32> {
    v.iter().map(|b| f32::from_bits(*b)).collect()
}

fn storage(what: &str, e: ShardError) -> io::Error {
    io::Error::other(format!("{what}: {e}"))
}

/// Write `content` into the destination, which is marked `CONVERTING`.
pub(crate) async fn write(
    dest: &Destination,
    n: usize,
    content: &SourceContent,
    kv: &BTreeMap<Vec<u8>, Vec<u8>>,
) -> io::Result<()> {
    let s = ShardSet::open_for_conversion(dest.path(), n, false)?;
    let result = async {
        // The records first: an index created after them certifies its blob
        // namespace only if none of them is in it, so an import is never
        // taken for the engine's.
        // Concurrently: each write is durable, and the group committer folds
        // the ones in flight into one sync instead of one sync per record.
        let written: Vec<_> = stream::iter(kv)
            .map(|(key, value)| s.set_converted(key, value))
            .buffer_unordered(256)
            .collect()
            .await;
        for r in written {
            r.map_err(|e| storage("writing a KV record", e))?;
        }
        for (name, ix) in &content.indexes {
            // A tenant's index keeps its scoped name, and its rows are that
            // tenant's writes: the payload blobs land under its tenant.
            let tenant = index_tenant(name).map_err(io::Error::other)?;
            s.vindex_create_scoped(name, ix.dim, ix.kind.unwrap_or(DEFAULT_KIND), DISK_BACKEND)
                .await
                .map_err(|e| storage(&format!("creating index {name}"), e))?;
            let rows: Vec<(u64, Vec<f32>, Option<Bytes>)> = ix
                .rows
                .iter()
                .map(|(id, v)| (*id, bits_to_f32(v), content.payloads.get(&(name.clone(), *id)).map(|p| Bytes::copy_from_slice(p))))
                .collect();
            for chunk in rows.chunks(1024) {
                for r in s.vmset(name, chunk.to_vec(), tenant, None).await {
                    r.map_err(|e| storage(&format!("writing rows of {name}"), e))?;
                }
            }
        }
        Ok::<(), io::Error>(())
    }
    .await;
    s.shutdown().await.map_err(|e| io::Error::other(format!("closing the destination: {e:?}")))?;
    result
}

/// Read the destination back after a reopen and compare it with what the
/// source holds: every row by bits, every payload, every KV record, and
/// nothing else - each key the destination holds is a carried record or the
/// payload blob of a carried row.
pub(crate) async fn verify(
    dest: &Destination,
    n: usize,
    content: &SourceContent,
    kv: &BTreeMap<Vec<u8>, Vec<u8>>,
) -> io::Result<Vec<String>> {
    let s = ShardSet::open_for_conversion(dest.path(), n, true)?;
    let result = verify_open(&s, content, kv).await;
    s.shutdown().await.map_err(|e| io::Error::other(format!("closing the destination: {e:?}")))?;
    result
}

async fn verify_open(s: &ShardSet, content: &SourceContent, kv: &BTreeMap<Vec<u8>, Vec<u8>>) -> io::Result<Vec<String>> {
    let mut wrong = Vec::new();
    for (name, ix) in &content.indexes {
        for (id, v) in &ix.rows {
            let back = s.vget(name, *id).await.map_err(|e| storage("reading a row back", e))?;
            if back.map(|b| b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).as_ref() != Some(v) {
                wrong.push(format!("row {id} of {name} reads back different"));
            }
        }
    }
    let shards = s.contents().await.map_err(|e| storage("listing the destination", e))?;
    let mut expected_keys: BTreeSet<Vec<u8>> = kv.keys().cloned().collect();
    let mut held_rows: BTreeMap<String, BTreeMap<u64, Option<Bytes>>> = BTreeMap::new();
    let mut held_keys = BTreeSet::new();
    let n = shards.len();
    for (at, shard) in shards.iter().enumerate() {
        held_keys.extend(shard.keys.iter().cloned());
        for ix in &shard.indexes {
            let rows = held_rows.entry(ix.name.clone()).or_default();
            for (id, version, payload) in &ix.rows {
                // Placed by hash, a routed source's rows included.
                if shard_for(&id.to_le_bytes(), n) != at {
                    wrong.push(format!("row {id} of {} is on shard-{at}, not on the shard its id routes to", ix.name));
                }
                rows.insert(*id, payload.clone());
                if payload.is_some() {
                    let key = crate::shard::payload_blob_key(
                        index_tenant(&ix.name).unwrap_or(0),
                        crate::shard::IndexGeneration::new(ix.generation),
                        &ix.name,
                        *id,
                        *version,
                    );
                    // One key, two writes: whichever came last is what the
                    // destination holds. Refused by name, never settled.
                    if kv.contains_key(&key) {
                        wrong.push(format!(
                            "a KV record and the payload of row {id} of {} have one destination key",
                            ix.name
                        ));
                    }
                    expected_keys.insert(key);
                }
            }
        }
    }
    let source_names: BTreeSet<&String> = content.indexes.keys().collect();
    let held_names: BTreeSet<&String> = held_rows.keys().collect();
    if source_names != held_names {
        wrong.push(format!("indexes {held_names:?}, the source's {source_names:?}"));
    }
    for (name, ix) in &content.indexes {
        let held = held_rows.get(name).cloned().unwrap_or_default();
        let ids: BTreeSet<&u64> = held.keys().collect();
        let want: BTreeSet<&u64> = ix.rows.keys().collect();
        if ids != want {
            wrong.push(format!("{name}: {} live rows, the source {}", ids.len(), want.len()));
        }
        for (id, payload) in &held {
            if payload.as_deref() != content.payloads.get(&(name.clone(), *id)).map(Vec::as_slice) {
                wrong.push(format!("the payload of row {id} of {name} reads back different"));
            }
        }
    }
    for key in held_keys.symmetric_difference(&expected_keys) {
        wrong.push(format!("a key {} the source does not account for", if held_keys.contains(key) { "held" } else { "missing" }));
    }
    for (key, value) in kv {
        let back = s.get(key).await.map_err(|e| storage("reading a KV record back", e))?;
        if back.as_deref() != Some(value.as_slice()) {
            wrong.push("a KV record reads back different".to_owned());
        }
    }
    Ok(wrong)
}

/// The conversion's report, kept in the destination beside its manifest.
pub const REPORT_FILE: &str = "CONVERSION-REPORT";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn write_synced(dest: &Destination, name: &str, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write as _;
    let mut f = dest.dir().create_new(std::ffi::OsStr::new(name))?;
    f.write_all(bytes)?;
    skeg_platform::sync_file(&f)
}

/// Publish a verified conversion: its report, then the manifest - written
/// beside `CONVERTING` as a temporary, synced, renamed into place without
/// replacing anything, the directory synced - then `CONVERTING` removed and
/// the directory synced again. Until that last step every open refuses the
/// store (a marker of an unfinished conversion is present); after it, the
/// manifest declares neither authentication nor quotas, so activation waits
/// for `skeg convert --declare-auth … --declare-quotas …`.
pub(crate) fn publish(dest: &Destination, source_listing_sha256: &[u8; 32], report: &str) -> io::Result<()> {
    use crate::conversion_marker::{CONVERTED, CONVERTED_TMP, CONVERTING, Declared, Manifest, Security};
    use sha2::Digest as _;
    let dir = dest.dir();
    write_synced(dest, REPORT_FILE, report.as_bytes())?;
    let manifest = Manifest {
        converter: format!("skeg {}", env!("CARGO_PKG_VERSION")),
        source: hex(source_listing_sha256),
        report: hex(&sha2::Sha256::digest(report.as_bytes())),
        security: Security { auth: Declared::Undeclared, quotas: Declared::Undeclared },
    };
    write_synced(dest, CONVERTED_TMP, &manifest.encode()?)?;
    dir.rename_noreplace(std::ffi::OsStr::new(CONVERTED_TMP), std::ffi::OsStr::new(CONVERTED))?;
    dir.sync()?;
    dir.remove_file(std::ffi::OsStr::new(CONVERTING))?;
    dir.sync()
}

/// The report of a verified conversion.
#[must_use]
pub(crate) fn report_text(c: &Carried, source_listing_sha256: &[u8; 32]) -> String {
    format!(
        "skeg convert: VERIFIED\nsource listing sha256 {}\nindexes {}\nrows {}\npayloads {}\nkv records {}\n\
         kv records in the reserved payload namespace {} (carried and readable; no user KV command writes or \
         deletes that namespace in this build)\n",
        hex(source_listing_sha256),
        c.indexes,
        c.rows,
        c.payloads,
        c.kv,
        c.reserved_kv
    ) + &prefixed_line(c)
        + &routed_lines(c)
}

/// The keys only the operator's declaration decided.
fn prefixed_line(c: &Carried) -> String {
    match c.prefixed {
        (_, 0) => "keys decided by a declaration 0 (none needed one)\n".to_owned(),
        (PrefixedKeys::Tenant, n) => format!(
            "keys decided by a declaration {n}: declared the tenant's their prefix names \
             (--declare-prefixed-keys tenant)\n"
        ),
        (PrefixedKeys::Anonymous, n) => format!(
            "keys decided by a declaration {n}: declared the anonymous subject's, whole \
             (--declare-prefixed-keys anonymous)\n"
        ),
        (PrefixedKeys::Undeclared, n) => format!("keys decided by a declaration {n}\n"),
    }
}

/// What changed for an index the source routed.
fn routed_lines(c: &Carried) -> String {
    c.routed
        .iter()
        .map(|r| {
            format!(
                "index {} was routed in the source (router epoch {}): {} ids, {} further copies found identical \
                 and not carried; the destination has it placed by hash, so its query recall and cost may \
                 differ from the source's\n",
                r.name, r.epoch, r.ids, r.copies_collapsed
            )
        })
        .collect()
}

/// Records by destination key, and how many only the declaration decided.
type DestinationKv = (BTreeMap<Vec<u8>, Vec<u8>>, usize);

/// Every record's destination key, before anything is written, and how many
/// only the declaration decided; or why not every one can be decided.
pub(crate) fn destination_kv(content: &SourceContent, prefixed: PrefixedKeys) -> Result<DestinationKv, Vec<String>> {
    let mut kv = BTreeMap::new();
    let (mut undeclared, mut declared) = (Vec::new(), 0usize);
    for (key, value) in &content.kv {
        match destination_key(key, prefixed) {
            Some(to) => {
                declared += usize::from(destination_key(key, PrefixedKeys::Undeclared).is_none());
                if kv.insert(to, value.clone()).is_some() {
                    return Err(vec![format!("two records have one destination key ({})", hex(key))]);
                }
            }
            None => undeclared.push(key),
        }
    }
    if !undeclared.is_empty() {
        return Err(vec![format!(
            "{} key{} of sixteen bytes or more begin with a non-zero prefix (first: {}): the old layout does \
             not say whether each is an anonymous key or a tenant's; declare it with \
             --declare-prefixed-keys tenant|anonymous",
            undeclared.len(),
            if undeclared.len() == 1 { "" } else { "s" },
            hex(undeclared[0])
        )]);
    }
    Ok((kv, declared))
}

/// Read, write, verify. Damage, ambiguity or a destination that does not read
/// back as the source is INCOMPLETE; an I/O failure is an error.
pub(crate) async fn convert(locks: &SourceLocks, dest: &Destination, prefixed: PrefixedKeys) -> io::Result<Converted> {
    let n = locks.shards().len();
    let content = match read_source(locks).await? {
        Ok(c) => c,
        Err(undecided) => return Ok(Converted::Incomplete(undecided)),
    };
    let (kv, declared) = match destination_kv(&content, prefixed) {
        Ok(d) => d,
        Err(why) => return Ok(Converted::Incomplete(why)),
    };
    write(dest, n, &content, &kv).await?;
    let wrong = verify(dest, n, &content, &kv).await?;
    if !wrong.is_empty() {
        return Ok(Converted::Incomplete(wrong));
    }
    Ok(Converted::Verified(Carried {
        indexes: content.indexes.len(),
        rows: content.indexes.values().map(|ix| ix.rows.len()).sum(),
        payloads: content.payloads.len(),
        kv: kv.len(),
        reserved_kv: kv.keys().filter(|k| crate::shard::is_reserved_key(k)).count(),
        routed: content.routed.clone(),
        prefixed: (prefixed, declared),
    }))
}

#[cfg(test)]
#[path = "copy_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "routed_tests.rs"]
mod routed_tests;

#[cfg(test)]
#[path = "tenant_tests.rs"]
mod tenant_tests;

#[cfg(test)]
#[path = "keyspace_tests.rs"]
mod keyspace_tests;
