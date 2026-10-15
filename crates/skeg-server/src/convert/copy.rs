//! The conversion: a 0.7 source's live rows, payloads and KV records, read
//! without the engine, written through the store's own write path, verified
//! after a reopen against the read.
//!
//! Decided as 0.7 serves it, shard by shard:
//!
//! - a row is live if its index's replay leaves it on the shard its id routes
//!   to;
//! - a record keyed like a live row's payload blob, on that row's shard, is
//!   the row's payload; if a GET of that key routes there too, that KV read
//!   is carried as well;
//! - any other record a GET reaches (key routes to its shard) is a KV record,
//!   carried as is, reserved namespace included;
//! - anything else is undecided: a blob-shaped record of a non-live row
//!   (stale blob or user record, the store cannot say), a record no 0.7 read
//!   reaches, a tenant's index (not qualified), a reader defect. Any of these
//!   makes the conversion INCOMPLETE: nothing written, destination stays
//!   marked.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use bytes::Bytes;
use futures_util::stream::{self, StreamExt};

use super::budget::{Budget, Refusal, floor_bytes};
use super::source072::{self, Defect};
use super::{Destination, SourceLocks};
use crate::shard::{ShardError, ShardSet, row_write_bytes, shard_for, tombstone_write_bytes};

/// The 0.7 payload blob key: tenant, marker, name, id.
const BLOB_MARKER: &[u8] = b"\0vp";
const BLOB_MARKER_V2: &[u8] = b"\0vq";
/// The tier an index from the older registry, which records none, is
/// created with: the one this build creates an index with by default.
const DEFAULT_KIND: u8 = 4;
const DISK_BACKEND: u8 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SourceIndex {
    pub dim: u32,
    pub kind: Option<u8>,
    pub rows: BTreeMap<u64, Vec<u32>>,
    /// A current index's generation; zero for a legacy one, which is carried
    /// into a new incarnation.
    pub generation: u128,
    /// A current index's row versions, and its tombstones with theirs: what
    /// the destination must hold so that no later write goes below them.
    pub versions: BTreeMap<u64, u64>,
    pub tombstones: BTreeMap<u64, u64>,
    /// What a current index's log says of a live row's payload: cleared, or
    /// a blob at a version. The value log must agree.
    pub declared: BTreeMap<u64, source072::PayloadRef>,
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

/// Owner of the old layout's long keys. It stored an anonymous key raw and a
/// tenant's as `T ‖ k`, so a key of sixteen bytes or more with a non-zero
/// first sixteen could be either. The operator declares which, store-wide;
/// undeclared, such a key leaves the conversion incomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixedKeys {
    Undeclared,
    /// Each is the key, after its prefix, of the tenant the prefix names.
    Tenant,
    /// Each is the anonymous subject's, whole.
    Anonymous,
}

/// Whether the source key made of `parts` gains the anonymous owner's zeros
/// in the owner-prefixed key space; `None` when only a declaration can say.
/// A key shorter than an owner, or starting with sixteen zeros, is anonymous
/// and kept whole: the zeros are part of the key, not its owner.
pub(crate) fn gains_owner(parts: &[&[u8]], prefixed: PrefixedKeys) -> Option<bool> {
    use skeg_core::keyspace::OWNER_LEN;
    let len: usize = parts.iter().map(|p| p.len()).sum();
    let anonymous = len < OWNER_LEN || parts.iter().flat_map(|p| p.iter()).take(OWNER_LEN).all(|b| *b == 0);
    match (anonymous, prefixed) {
        (true, _) | (false, PrefixedKeys::Anonymous) => Some(true),
        (false, PrefixedKeys::Tenant) => Some(false),
        (false, PrefixedKeys::Undeclared) => None,
    }
}

/// The length of [`destination_key`], without making it.
pub(crate) fn destination_key_len(key: &[u8], prefixed: PrefixedKeys) -> Option<usize> {
    if gains_owner(&[key], prefixed)? { key.len().checked_add(skeg_core::keyspace::OWNER_LEN) } else { Some(key.len()) }
}

/// A source key's destination in the owner-prefixed key space, or `None`
/// when only a declaration can say ([`gains_owner`]).
pub(crate) fn destination_key(key: &[u8], prefixed: PrefixedKeys) -> Option<Vec<u8>> {
    Some(if gains_owner(&[key], prefixed)? { skeg_core::keyspace::stored(0, key) } else { key.to_vec() })
}

/// What was carried, once verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Carried {
    pub indexes: usize,
    pub rows: usize,
    pub payloads: usize,
    pub kv: usize,
    /// Reserved-namespace KV records in `kv`: carried and readable. No user
    /// KV command writes or deletes them.
    pub reserved_kv: usize,
    /// Indexes the source routed, now placed by hash.
    pub routed: Vec<RoutedCarried>,
    /// The declaration the conversion ran under, and how many keys it decided.
    pub prefixed: (PrefixedKeys, usize),
    /// The current indexes, carried as the incarnations they are.
    pub current: Vec<CurrentCarried>,
}

/// A current index of the source, carried with its generation, its rows at
/// their versions and its tombstones at theirs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CurrentCarried {
    pub name: String,
    pub generation: u128,
    pub rows: usize,
    pub tombstones: usize,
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
    /// The budget could not hold what the run needed.
    OutOfBudget(Refusal),
    /// Carried and verified after a reopen.
    Verified(Carried),
    /// Not carried: what could not be decided, each said.
    Incomplete(super::NotDecided),
}

/// The tenant an index belongs to: none for a plain name; for a scoped one,
/// the 16 bytes its 32 hex digits spell, little-endian, as 0.7 wrote them.
pub(crate) fn index_tenant(name: &str) -> Result<u128, String> {
    let Some((hex, rest)) = name.split_once("::") else {
        return Ok(0);
    };
    // Bytes, not str slices: a digit pair cut inside a UTF-8 character is no
    // pair. Lowercase only: the engine writes the prefix lowercase and
    // refuses any other spelling.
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

/// [`defect_line`]'s text, written where it goes: nothing made for it.
struct DefectLine<'a>(&'a Defect);

impl std::fmt::Display for DefectLine<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let d = self.0;
        match d.offset {
            Some(at) => write!(f, "{} at byte {at}: {:?}: {}", d.file.display(), d.kind, d.detail),
            None => write!(f, "{}: {:?}: {}", d.file.display(), d.kind, d.detail),
        }
    }
}

#[cfg(test)]
fn defect_line(d: &Defect) -> String {
    match d.offset {
        Some(at) => format!("{} at byte {at}: {:?}: {}", d.file.display(), d.kind, d.detail),
        None => format!("{}: {:?}: {}", d.file.display(), d.kind, d.detail),
    }
}

/// The parts of the 0.7 key of a payload of row `id` of index `name`,
/// little-endian: what [`blob_of`] reads back.
pub(crate) fn legacy_payload_parts<'a>(tenant: &'a [u8; 16], name: &'a str, id: &'a [u8; 8]) -> [&'a [u8]; 4] {
    [tenant, BLOB_MARKER, name.as_bytes(), id]
}

/// The parts of the key of a payload at a generation and version,
/// little-endian: what [`blob_v2_of`] reads back.
pub(crate) fn payload_parts<'a>(
    tenant: &'a [u8; 16],
    generation: &'a [u8; 16],
    name: &'a str,
    id: &'a [u8; 8],
    version: &'a [u8; 8],
) -> [&'a [u8]; 6] {
    [tenant, BLOB_MARKER_V2, generation, name.as_bytes(), id, version]
}

/// `(tenant, name, id)` of a 0.7 payload blob key naming an index of the
/// source.
pub(super) fn blob_of<'a>(key: &'a [u8], names: &BTreeSet<&str>) -> Option<(u128, &'a str, u64)> {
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

/// Parts of a 0.8 payload blob key, `tenant | \0vq | generation | name | id |
/// version`: the name is what lies between the fixed head and tail.
pub(super) fn blob_v2_of(key: &[u8]) -> Option<(u128, u128, &str, u64, u64)> {
    let head = 16 + BLOB_MARKER_V2.len() + 16;
    if key.len() < head + 1 + 16 || &key[16..16 + BLOB_MARKER_V2.len()] != BLOB_MARKER_V2 {
        return None;
    }
    let u128_at = |at: usize| u128::from_le_bytes(key[at..at + 16].try_into().expect("16 bytes"));
    let u64_at = |at: usize| u64::from_le_bytes(key[at..at + 8].try_into().expect("8 bytes"));
    let name = std::str::from_utf8(&key[head..key.len() - 16]).ok()?;
    Some((u128_at(0), u128_at(16 + BLOB_MARKER_V2.len()), name, u64_at(key.len() - 16), u64_at(key.len() - 8)))
}

/// One index of one shard after replay: rows as bits with their version
/// (zero if legacy), tombstones, and what the log declares of the rows'
/// payloads.
#[derive(Default)]
struct Replay {
    rows: BTreeMap<u64, (Vec<u32>, u64)>,
    tombstones: BTreeMap<u64, u64>,
    refs: BTreeMap<u64, source072::PayloadRef>,
}

/// The verdict and the whole read disagreeing: what the read found that
/// the verdict did not say.
fn disagree(diagnostics: super::diagnostics::Diagnostics) -> io::Error {
    let report = diagnostics.into_report();
    io::Error::other(format!(
        "the streamed verdict and the whole read disagree: {}",
        report.examples().first().map_or("", String::as_str)
    ))
}

fn stream_error(e: super::source072::stream::StreamError) -> io::Error {
    match e {
        super::source072::stream::StreamError::Refused(r) => io::Error::other(r),
        super::source072::stream::StreamError::Io(e) => e,
    }
}

/// A row's buffer and the credit it is made on: the buffer is freed first,
/// the fields' order, on every way out.
struct RowBuffer {
    buf: Vec<u8>,
    _charge: super::budget::Charge,
}

/// Fail the read once a row's buffer is made: an error on the way out of
/// a replay that holds one.
#[cfg(test)]
pub(crate) static FAIL_AFTER_ROW_BUFFER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A row as its replay decides it.
pub(super) enum Replayed<'a> {
    /// Live: its version (zero for a legacy index), what its log declares
    /// of its payload, its vector's bits.
    Live { version: u64, payload: Option<source072::PayloadRef>, bits: &'a [u8] },
    /// A tombstone at its version.
    Tombstone(u64),
}

/// Replay `ix` through the external sort ([`replay_index`]) on `memory`.
/// Each live row's vector is read into one buffer charged on `budget` and
/// handed to `each`; no row is kept.
pub(super) fn replay_vectors(
    locks: &SourceLocks,
    ix: &source072::plan::IndexPlan,
    budget: &Budget,
    scratch: &std::path::Path,
    memory: source072::plan::ReplayMemory,
    defects: &mut Vec<Defect>,
    mut each: impl FnMut(u64, Replayed<'_>) -> io::Result<()>,
) -> io::Result<()> {
    use super::fold::IdState;
    use super::source072::plan::{Decided, VectorFiles, replay_index};
    use super::source072::stream::StreamError;
    let mut files = VectorFiles::new(locks, ix);
    // Row buffer: made and charged at the first live row, once the replay
    // has held the segments to the registry's dim. No live row, or a wrong
    // dim: no buffer.
    let mut row: Option<RowBuffer> = None;
    replay_index(locks, ix, budget, scratch, memory, defects, |id, decided| {
        let (at, version, payload) = match decided {
            Decided::Legacy(Some(at)) => (at, 0, None),
            Decided::Versioned(IdState { live: Some((at, version)), payload, .. }) => (at, version, payload),
            Decided::Versioned(IdState { tombstone: Some(version), .. }) => {
                return each(id, Replayed::Tombstone(version)).map_err(StreamError::Io);
            }
            Decided::Legacy(None) | Decided::Versioned(_) => return Ok(()),
        };
        if row.is_none() {
            let width = usize::try_from(ix.dim).ok().and_then(|d| d.checked_mul(4));
            let width = width.ok_or_else(|| StreamError::Io(io::Error::other("a row too wide")))?;
            let charge = budget.charge("a source row's buffer", width as u64).map_err(StreamError::Refused)?;
            row = Some(RowBuffer { buf: vec![0u8; width], _charge: charge });
            #[cfg(test)]
            if FAIL_AFTER_ROW_BUFFER.load(std::sync::atomic::Ordering::Acquire) {
                // An error of a kind alone: nothing allocated for it.
                return Err(StreamError::Io(io::Error::from(io::ErrorKind::Unsupported)));
            }
        }
        let buf = &mut row.as_mut().expect("made above").buf;
        files.read(at, buf)?;
        each(id, Replayed::Live { version, payload, bits: buf }).map_err(StreamError::Io)
    })
    .map_err(stream_error)
}

/// Index `ix` replayed ([`replay_vectors`]), every row kept.
fn replay_rows(
    locks: &SourceLocks,
    ix: &source072::plan::IndexPlan,
    budget: &Budget,
    scratch: &std::path::Path,
    defects: &mut Vec<Defect>,
) -> io::Result<Replay> {
    let mut out = Replay::default();
    replay_vectors(locks, ix, budget, scratch, super::writer::REPLAY, defects, |id, replayed| {
        match replayed {
            Replayed::Live { version, payload, bits } => {
                out.rows.insert(id, (bits.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), version));
                // A Blob or Cleared: the fold keeps nothing for an unchanged one.
                if let Some(p) = payload {
                    out.refs.insert(id, p);
                }
            }
            Replayed::Tombstone(version) => {
                out.tombstones.insert(id, version);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// A copy of a routed row in the verdict's sort: `(index, id, shard)`.
pub(super) fn copy_key(name: &str, id: u64, shard: usize) -> Vec<u8> {
    let mut k = Vec::with_capacity(2 + name.len() + 8 + 2);
    k.extend_from_slice(&(name.len() as u16).to_be_bytes());
    k.extend_from_slice(name.as_bytes());
    k.extend_from_slice(&id.to_be_bytes());
    k.extend_from_slice(&(shard as u16).to_be_bytes());
    k
}

pub(super) fn split_copy_key(k: &[u8]) -> Option<(&str, u64, usize)> {
    let len = usize::from(u16::from_be_bytes(k.get(..2)?.try_into().ok()?));
    let name = std::str::from_utf8(k.get(2..2 + len)?).ok()?;
    let rest = k.get(2 + len..)?;
    if rest.len() != 10 {
        return None;
    }
    Some((name, u64::from_be_bytes(rest[..8].try_into().ok()?), usize::from(u16::from_be_bytes(rest[8..].try_into().ok()?))))
}

/// A copy's vector, identified by digest. Equal digests do not prove equal
/// bits: the writer compares them before collapsing copies.
#[cfg_attr(not(test), allow(unused_variables))]
fn copy_digest(name: &str, bits: &[u8]) -> [u8; 16] {
    #[cfg(test)]
    if name == COLLIDING {
        return [0; 16];
    }
    xxhash_rust::xxh3::xxh3_128(bits).to_le_bytes()
}

/// An index whose copies' vector digests all collide, in a test build: what
/// reaches the writer's own comparison.
#[cfg(test)]
pub(crate) const COLLIDING: &str = "colliding";

/// A copy's payload told apart by its digest, as its vector is: the writer
/// compares the bytes again.
#[cfg_attr(not(test), allow(unused_variables))]
pub(crate) fn payload_digest(name: &str, value: &[u8]) -> [u8; 16] {
    #[cfg(test)]
    if name == COLLIDING_PAYLOADS {
        return [0; 16];
    }
    xxhash_rust::xxh3::xxh3_128(value).to_le_bytes()
}

/// An index whose copies' payload digests all collide, in a test build.
#[cfg(test)]
pub(crate) const COLLIDING_PAYLOADS: &str = "colliding-payloads";

/// The copies of routed row `id` of `name`, on `shards`: said if their
/// digests differ, and handed to the classifier as routed rows.
fn hand_copies(
    name: &str,
    id: u64,
    shards: &[usize],
    differ: bool,
    classifier: &mut super::classify::Classifier<'_>,
    diagnostics: &mut super::diagnostics::Diagnostics,
) -> io::Result<()> {
    if differ {
        diagnostics
            .record(super::diagnostics::Undecided::RoutedCopiesDiffer, |w| {
                write!(w, "copies of row {id} of {name} differ (")?;
                let mut sep = "";
                for s in shards {
                    write!(w, "{sep}shard-{s}")?;
                    sep = ", ";
                }
                w.write_str(")")
            })
            .map_err(io::Error::other)?;
    }
    for &shard in shards {
        classifier.push_row(name, id, shard, 0, true, None)?;
    }
    Ok(())
}

/// The verdict with no row held: every index replayed, each row's fact
/// pushed to the classifier, every key decided against the facts. A vector
/// is read only for a routed index. Undecided goes to `diagnostics` as the
/// whole read records it; damage in any index is all that is reported. A
/// routed legacy index's copies are compared by vector digest through their
/// own sort: each vector read, none kept.
///
/// # Errors
/// I/O, or a budget refusal (a [`Refusal`] inside).
async fn decide(
    locks: &SourceLocks,
    plan: &source072::plan::VectorPlan,
    budget: &Budget,
    scratch: &std::path::Path,
    prefixed: PrefixedKeys,
    diagnostics: &mut super::diagnostics::Diagnostics,
) -> io::Result<Option<super::classify::FloorCounts>> {
    use super::classify::{Classifier, Meta};
    use super::diagnostics::Undecided;
    use super::fold::IdState;
    use super::source072::plan::{Decided, replay_index};
    use super::source072::stream::StreamError;
    let n = locks.shard_count();
    // Routers first: routed or not decides what a replay pushes. Router
    // damage, or an unreadable router, is reported after the replays, as the
    // whole read does: index damage decides first. After an unreadable
    // router none is read.
    let mut routers = BTreeMap::new();
    let mut router_damage = Vec::new();
    let mut router_error = None;
    for ix in &plan.indexes {
        if routers.contains_key(&ix.name) {
            continue;
        }
        match source072::read_router(locks, &ix.name, ix.dim) {
            Ok(None) => {}
            Ok(Some(Ok(r))) => {
                routers.insert(ix.name.clone(), r);
            }
            Ok(Some(Err(d))) => router_damage.push(d),
            Err(e) => {
                router_error = Some(e);
                break;
            }
        }
    }
    // Each index's generation: its first shard's in the plan's order, as
    // the whole read takes it.
    let mut generations: BTreeMap<&str, u128> = BTreeMap::new();
    for ix in plan.indexes.iter().filter(|ix| index_tenant(&ix.name).is_ok()) {
        generations.entry(ix.name.as_str()).or_insert(ix.generation);
    }
    let routed_names: BTreeSet<String> = routers.keys().cloned().collect();
    let mut classifier = Classifier::new(Meta { generations, routed: &routed_names }, n, prefixed, budget, scratch)?;
    // Replay every index before deciding any: damage anywhere decides the
    // outcome. A version out of order voids that index on that shard only.
    let mut damage = plan.defects.clone();
    let mut orders = Vec::with_capacity(plan.indexes.len());
    // Each routed copy by (index, id, shard) with its vector's digest; no
    // vector held. A shard whose replay is not taken keeps its copies out of
    // every group.
    let mut copies = match routers.keys().map(String::len).max() {
        Some(longest) => Some(super::spill::Sorter::new(budget, scratch, super::classify::sort_charge(), (2 + longest + 8 + 2 + 16) as u64).map_err(super::classify::spill)?),
        None => None,
    };
    let mut excluded: BTreeSet<(&str, usize)> = BTreeSet::new();
    for ix in &plan.indexes {
        let routed = routers.contains_key(&ix.name);
        // An index set aside - no tenant, or routed and current - pushes
        // nothing; its replay still looks for damage.
        let taken = index_tenant(&ix.name).is_ok() && !(routed && ix.generation != 0);
        let mut found = Vec::new();
        if taken && routed {
            let copies = copies.as_mut().expect("made for every routed index");
            replay_vectors(locks, ix, budget, scratch, super::classify::replay_memory(), &mut found, |id, replayed| match replayed {
                Replayed::Live { bits, .. } => copies.push(&copy_key(&ix.name, id, ix.shard), &copy_digest(&ix.name, bits)).map_err(super::classify::spill),
                Replayed::Tombstone(_) => Ok(()),
            })?;
        } else {
            let on = |id: u64| shard_for(&id.to_le_bytes(), n) == ix.shard;
            replay_index(locks, ix, budget, scratch, super::classify::replay_memory(), &mut found, |id, decided| {
                if !taken {
                    return Ok(());
                }
                let (version, payload) = match decided {
                    Decided::Legacy(Some(_)) => (0, None),
                    Decided::Versioned(IdState { live: Some((_, version)), payload, .. }) => (version, payload),
                    Decided::Versioned(IdState { tombstone: Some(_), .. }) => {
                        return if on(id) { Ok(()) } else { classifier.push_off_tombstone(&ix.name, id, ix.shard).map_err(StreamError::Io) };
                    }
                    Decided::Legacy(None) | Decided::Versioned(_) => return Ok(()),
                };
                let pushed = if on(id) {
                    classifier.push_row(&ix.name, id, ix.shard, version, false, payload)
                } else {
                    classifier.push_off_row(&ix.name, id, ix.shard)
                };
                pushed.map_err(StreamError::Io)
            })
            .map_err(stream_error)?;
        }
        let (order, other): (Vec<Defect>, Vec<Defect>) = found.into_iter().partition(|d| d.kind == source072::DefectKind::VersionOrder);
        damage.extend(other);
        let order = order.into_iter().next().map(|d| Defect { file: std::path::PathBuf::from(format!("shard-{}", ix.shard)), ..d });
        if order.is_some() {
            classifier.exclude(&ix.name, ix.shard);
            excluded.insert((ix.name.as_str(), ix.shard));
        }
        orders.push(order);
    }
    if !damage.is_empty() {
        for d in &damage {
            diagnostics.record(Undecided::IndexDamage, |w| write!(w, "{}", DefectLine(d))).map_err(io::Error::other)?;
        }
        return Ok(None);
    }
    if let Some(e) = router_error {
        return Err(e);
    }
    for d in &router_damage {
        diagnostics.record(Undecided::RouterDamage, |w| write!(w, "{}", DefectLine(d))).map_err(io::Error::other)?;
    }
    // Each index as the whole read takes it, shard by shard in the plan's
    // order, against its first shard's dim, kind and generation.
    let mut first: BTreeMap<&str, &source072::plan::IndexPlan> = BTreeMap::new();
    for (ix, order) in plan.indexes.iter().zip(orders) {
        if let Err(why) = index_tenant(&ix.name) {
            diagnostics.record(Undecided::IndexWithoutTenant, |w| w.write_str(&why)).map_err(io::Error::other)?;
            continue;
        }
        let entry = *first.entry(ix.name.as_str()).or_insert(ix);
        if entry.dim != ix.dim {
            diagnostics
                .record(Undecided::IndexOfTwoDims, |w| write!(w, "index {} has dim {} on shard-{} and {} elsewhere", ix.name, ix.dim, ix.shard, entry.dim))
                .map_err(io::Error::other)?;
        }
        if entry.kind != ix.kind {
            diagnostics
                .record(Undecided::IndexOfTwoKinds, |w| write!(w, "index {} has kind {:?} on shard-{} and {:?} elsewhere", ix.name, ix.kind, ix.shard, entry.kind))
                .map_err(io::Error::other)?;
        }
        if entry.generation != ix.generation {
            diagnostics
                .record(Undecided::IndexOfTwoGenerations, |w| {
                    write!(w, "index {} has generation {:#x} on shard-{} and {:#x} elsewhere", ix.name, ix.generation, ix.shard, entry.generation)
                })
                .map_err(io::Error::other)?;
        }
        if ix.generation != 0 && routers.contains_key(&ix.name) {
            diagnostics
                .record(Undecided::RoutedCurrentIndex, |w| {
                    write!(w, "index {} is a routed current index: its version allocator is not carried by this build", ix.name)
                })
                .map_err(io::Error::other)?;
            continue;
        }
        if let Some(d) = order {
            diagnostics.record(Undecided::VersionOrder, |w| write!(w, "{}", DefectLine(&d))).map_err(io::Error::other)?;
        }
    }
    // One logical row per routed id, and only if every copy is the same:
    // each group's shards - at most one per shard - and its first digest.
    if let Some(copies) = copies {
        let mut merge = copies.finish().map_err(super::classify::spill)?;
        let mut group: Option<(String, u64, [u8; 16])> = None;
        let mut shards: Vec<usize> = Vec::new();
        let mut differ = false;
        while let Some(r) = merge.next() {
            let (k, v) = r?;
            let (name, id, shard) = split_copy_key(k).ok_or_else(|| io::Error::other("a copy record that does not read"))?;
            let digest: [u8; 16] = v.try_into().map_err(|_| io::Error::other("a copy record that does not read"))?;
            if excluded.contains(&(name, shard)) {
                continue;
            }
            match &group {
                Some((g, i, first)) if g == name && *i == id => differ |= *first != digest,
                _ => {
                    if let Some((g, i, _)) = group.take() {
                        hand_copies(&g, i, &shards, differ, &mut classifier, diagnostics)?;
                    }
                    group = Some((name.to_owned(), id, digest));
                    shards.clear();
                    differ = false;
                }
            }
            shards.push(shard);
        }
        if let Some((g, i, _)) = group.take() {
            hand_copies(&g, i, &shards, differ, &mut classifier, diagnostics)?;
        }
        merge.close()?;
    }
    #[cfg(test)]
    if HAND_ONLY.load(std::sync::atomic::Ordering::Acquire) {
        return Ok(None);
    }
    classifier.finish(locks, budget, scratch, diagnostics).await.map(Some)
}

/// Stop the verdict once every fact is handed, before the keys are read: a
/// bridge of what the replays hand the classifier needs no value log.
#[cfg(test)]
pub(crate) static HAND_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Read the source. `Ok(Err(..))` lists the undecided; `Err` is I/O or a
/// budget refusal (a [`Refusal`] inside). Indexes are planned and replayed
/// through the external sort under `scratch`, on `budget`.
#[cfg(test)]
pub(crate) async fn read_source(
    locks: &SourceLocks,
    budget: &Budget,
    scratch: &std::path::Path,
) -> io::Result<Result<SourceContent, super::diagnostics::Report>> {
    Ok(read_counted(locks, budget, scratch, PrefixedKeys::Undeclared).await?.map(|(content, _)| content))
}

/// [`read_source`] plus the inputs of the destination's floor as the verdict
/// decided them, each record's destination per `prefixed`. Verdict only,
/// nothing read again: its counts, if made, and what it left undecided.
#[cfg(test)]
pub(crate) async fn verdict(
    locks: &SourceLocks,
    budget: &Budget,
    scratch: &std::path::Path,
    prefixed: PrefixedKeys,
) -> io::Result<(Option<super::classify::FloorCounts>, Option<super::diagnostics::Report>)> {
    let mut diagnostics = super::diagnostics::Diagnostics::new(budget).map_err(io::Error::other)?;
    let plan = source072::plan::plan_vectors(locks, budget).map_err(stream_error)?;
    let counts = decide(locks, &plan, budget, scratch, prefixed, &mut diagnostics).await?;
    Ok((counts, (!diagnostics.is_empty()).then(|| diagnostics.into_report())))
}

pub(crate) async fn read_counted(
    locks: &SourceLocks,
    budget: &Budget,
    scratch: &std::path::Path,
    prefixed: PrefixedKeys,
) -> io::Result<Result<(SourceContent, super::classify::FloorCounts), super::diagnostics::Report>> {
    use super::diagnostics::{Diagnostics, Undecided};
    let n = locks.shard_count();
    // What leaves the source undecided, held on the budget before anything
    // is read.
    let mut diagnostics = Diagnostics::new(budget).map_err(io::Error::other)?;
    let plan = source072::plan::plan_vectors(locks, budget).map_err(stream_error)?;
    // The verdict first, no row held: only a source decided whole is read
    // with its values below.
    let counts = decide(locks, &plan, budget, scratch, prefixed, &mut diagnostics).await?;
    #[cfg(test)]
    super::classified(&locks.named);
    if !diagnostics.is_empty() {
        return Ok(Err(diagnostics.into_report()));
    }
    let counts = counts.ok_or_else(|| io::Error::other("a verdict decided whole with nothing counted"))?;
    // Second read, with every vector: anything undecided here that the
    // verdict did not report means the two disagree, an error.
    // Replay every index before deciding any: damage anywhere decides the
    // outcome and nothing past it is read. A version out of order voids its
    // index only.
    let mut damage = plan.defects.clone();
    let mut replays = Vec::with_capacity(plan.indexes.len());
    for ix in &plan.indexes {
        let mut found = Vec::new();
        let replay = replay_rows(locks, ix, budget, scratch, &mut found)?;
        let (order, other): (Vec<Defect>, Vec<Defect>) = found.into_iter().partition(|d| d.kind == source072::DefectKind::VersionOrder);
        damage.extend(other);
        // Named by its shard, as the index's own undecided line.
        replays.push(match order.into_iter().next() {
            Some(d) => Err(Defect { file: std::path::PathBuf::from(format!("shard-{}", ix.shard)), ..d }),
            None => Ok(replay),
        });
    }
    if !damage.is_empty() {
        for d in &damage {
            diagnostics.record(Undecided::IndexDamage, |w| write!(w, "{}", DefectLine(d))).map_err(io::Error::other)?;
        }
        return Err(disagree(diagnostics));
    }
    let mut content = SourceContent::default();
    // A routed index: a router sidecar at the root says where rows went.
    let mut routers = BTreeMap::new();
    for ix in &plan.indexes {
        if routers.contains_key(&ix.name) {
            continue;
        }
        match source072::read_router(locks, &ix.name, ix.dim)? {
            None => {}
            Some(Ok(r)) => {
                routers.insert(ix.name.clone(), r);
            }
            Some(Err(d)) => diagnostics.record(Undecided::RouterDamage, |w| write!(w, "{}", DefectLine(&d))).map_err(io::Error::other)?,
        }
    }
    // Per routed index, every copy of every id, by shard.
    type Copies = BTreeMap<u64, Vec<(usize, Vec<u32>)>>;
    let mut copies: BTreeMap<String, Copies> = BTreeMap::new();
    for (ix, replay) in plan.indexes.iter().zip(replays) {
        if let Err(why) = index_tenant(&ix.name) {
            diagnostics.record(Undecided::IndexWithoutTenant, |w| w.write_str(&why)).map_err(io::Error::other)?;
            continue;
        }
        let kind = ix.kind;
        let entry = content.indexes.entry(ix.name.clone()).or_insert_with(|| SourceIndex {
            dim: ix.dim,
            kind,
            rows: BTreeMap::new(),
            generation: ix.generation,
            versions: BTreeMap::new(),
            tombstones: BTreeMap::new(),
            declared: BTreeMap::new(),
        });
        // One index on every shard: the same dim, kind and generation, or
        // nothing decided - never the first copy's word.
        if entry.dim != ix.dim {
            diagnostics
                .record(Undecided::IndexOfTwoDims, |w| write!(w, "index {} has dim {} on shard-{} and {} elsewhere", ix.name, ix.dim, ix.shard, entry.dim))
                .map_err(io::Error::other)?;
        }
        if entry.kind != kind {
            diagnostics
                .record(Undecided::IndexOfTwoKinds, |w| write!(w, "index {} has kind {kind:?} on shard-{} and {:?} elsewhere", ix.name, ix.shard, entry.kind))
                .map_err(io::Error::other)?;
        }
        if entry.generation != ix.generation {
            diagnostics
                .record(Undecided::IndexOfTwoGenerations, |w| {
                    write!(w, "index {} has generation {:#x} on shard-{} and {:#x} elsewhere", ix.name, ix.generation, ix.shard, entry.generation)
                })
                .map_err(io::Error::other)?;
        }
        let routed = routers.contains_key(&ix.name);
        if ix.generation != 0 {
            // A current index: its rows and tombstones at their versions.
            if routed {
                diagnostics
                    .record(Undecided::RoutedCurrentIndex, |w| {
                        write!(w, "index {} is a routed current index: its version allocator is not carried by this build", ix.name)
                    })
                    .map_err(io::Error::other)?;
                continue;
            }
            let replayed = match replay {
                Ok(r) => r,
                Err(d) => {
                    diagnostics.record(Undecided::VersionOrder, |w| write!(w, "{}", DefectLine(&d))).map_err(io::Error::other)?;
                    continue;
                }
            };
            // The rows this shard holds and keeps: another shard's copy of an
            // id is that shard's, never this one's.
            let mut kept = BTreeSet::new();
            for (id, (v, version)) in replayed.rows {
                if shard_for(&id.to_le_bytes(), n) != ix.shard {
                    diagnostics
                        .record(Undecided::RowOffShard, |w| write!(w, "row {id} of {} is on shard-{}, where no read of it goes", ix.name, ix.shard))
                        .map_err(io::Error::other)?;
                } else {
                    entry.rows.insert(id, v);
                    entry.versions.insert(id, version);
                    kept.insert(id);
                }
            }
            // Payload declarations of this shard's log, for the rows it
            // keeps. A copy left undecided has no version to hold a blob to
            // and speaks for no other shard's copy.
            entry.declared.extend(replayed.refs.into_iter().filter(|(id, _)| kept.contains(id)));
            for (id, version) in replayed.tombstones {
                if shard_for(&id.to_le_bytes(), n) != ix.shard {
                    diagnostics
                        .record(Undecided::TombstoneOffShard, |w| {
                            write!(w, "a tombstone of {id} of {} is on shard-{}, where no write of it goes", ix.name, ix.shard)
                        })
                        .map_err(io::Error::other)?;
                } else {
                    entry.tombstones.insert(id, version);
                }
            }
            continue;
        }
        let replayed = match replay {
            Ok(r) => r,
            Err(d) => {
                diagnostics.record(Undecided::VersionOrder, |w| write!(w, "{}", DefectLine(&d))).map_err(io::Error::other)?;
                continue;
            }
        };
        for (id, (v, _)) in replayed.rows {
            if routed {
                copies.entry(ix.name.clone()).or_default().entry(id).or_default().push((ix.shard, v));
            } else if shard_for(&id.to_le_bytes(), n) != ix.shard {
                diagnostics
                    .record(Undecided::RowOffShard, |w| write!(w, "row {id} of {} is on shard-{}, where no read of it goes", ix.name, ix.shard))
                    .map_err(io::Error::other)?;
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
                diagnostics
                    .record(Undecided::RoutedCopiesDiffer, |w| write!(w, "copies of row {id} of {name} differ ({})", on.join(", ")))
                    .map_err(io::Error::other)?;
            }
        }
        content.routed.push(RoutedCarried {
            name: name.clone(),
            epoch: routers[name].epoch,
            copies_collapsed: collapsed,
            ids: ids.len(),
        });
    }
    if !diagnostics.is_empty() {
        return Err(disagree(diagnostics));
    }
    // Second read, with the values: a key undecided here but not in the
    // verdict means the two disagree, an error.
    let mut undecided: Vec<String> = Vec::new();
    let names: BTreeSet<&str> = content.indexes.keys().map(String::as_str).collect();
    let mut payloads = BTreeMap::new();
    // The payload record each copy of a routed row has on its own shard.
    let mut copy_payloads: BTreeMap<(String, u64), BTreeMap<usize, Vec<u8>>> = BTreeMap::new();
    let mut kv = BTreeMap::new();
    for shard in locks.shards() {
        // Every shard verified intact by the classification, its lock held
        // since; read beneath the directory held, as it was verified.
        let (dir, lock, path) = locks.shard_dir(shard)?;
        let vlog = skeg_core::vlog::VLog::open_read_only_beneath(dir, &path, lock)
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
            if let Some((tenant, generation, name, id, version)) = blob_v2_of(&key) {
                let index = content.indexes.get(name);
                if generation == 0 {
                    undecided.push(format!(
                        "shard-{shard} holds a payload of row {id} of {name} at generation zero with version \
                         {version}: a 0.8 build wrote into the legacy index"
                    ));
                    continue;
                }
                if let Some(ix) = index.filter(|ix| ix.generation == generation) {
                    let owner = index_tenant(name).expect("an index read above");
                    let current = ix.versions.get(&id) == Some(&version);
                    if tenant != owner {
                        undecided.push(format!(
                            "shard-{shard} holds a payload of row {id} of {name} under tenant {tenant:#x}, and the \
                             index is tenant {owner:#x}'s"
                        ));
                        continue;
                    }
                    if current && shard_for(&id.to_le_bytes(), n) == shard {
                        payloads.insert((name.to_owned(), id), value.clone());
                    } else {
                        undecided.push(format!(
                            "shard-{shard} holds a payload of row {id} of {name} at version {version}, which is not \
                             the row's live version: an orphan blob"
                        ));
                        continue;
                    }
                } else if index.is_some() || !reached {
                    undecided.push(format!(
                        "shard-{shard} holds a payload of row {id} of {name} for generation {generation:#x}, \
                         which no index of the source has"
                    ));
                    continue;
                }
            } else if let Some((tenant, name, id)) = blob_of(&key, &names) {
                if content.indexes[name].generation != 0 {
                    undecided.push(format!(
                        "shard-{shard} holds a 0.7 payload key of row {id} of {name}, a current index whose \
                         payloads no read takes from such a key"
                    ));
                    continue;
                }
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
    // A current index's log and value log must agree: a payload the log
    // declares is there at the row's version; a row the log clears has none.
    for (name, ix) in &content.indexes {
        for (id, declared) in &ix.declared {
            let held = payloads.contains_key(&(name.clone(), *id));
            match declared {
                source072::PayloadRef::Blob(v) if *v != ix.versions[id] || !held => undecided.push(format!(
                    "the log declares the payload of row {id} of {name} at version {v} (the row is at {}) and no \
                     blob there holds it",
                    ix.versions[id]
                )),
                source072::PayloadRef::Cleared if held => undecided.push(format!(
                    "the log clears the payload of row {id} of {name}, and a blob at the row's version holds one"
                )),
                _ => {}
            }
        }
    }
    if let Some(first) = undecided.first() {
        return Err(io::Error::other(format!("the streamed classification and the whole read disagree: {first}")));
    }
    if !diagnostics.is_empty() {
        return Ok(Err(diagnostics.into_report()));
    }
    content.payloads = payloads;
    content.kv = kv;
    Ok(Ok((content, counts)))
}

/// Whole read: the oracle the streamed reader must equal.
#[cfg(test)]
pub(crate) mod reference {
    use super::*;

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
                generation: ix.generation,
                versions: BTreeMap::new(),
                tombstones: BTreeMap::new(),
                declared: BTreeMap::new(),
            });
            // One index on every shard: the same dim, kind and generation, or
            // nothing decided - never the first copy's word.
            if entry.dim != ix.base.dim {
                undecided.push(format!("index {} has dim {} on shard-{} and {} elsewhere", ix.name, ix.base.dim, ix.shard, entry.dim));
            }
            if entry.kind != kind {
                undecided.push(format!("index {} has kind {kind:?} on shard-{} and {:?} elsewhere", ix.name, ix.shard, entry.kind));
            }
            if entry.generation != ix.generation {
                undecided.push(format!(
                    "index {} has generation {:#x} on shard-{} and {:#x} elsewhere",
                    ix.name, ix.generation, ix.shard, entry.generation
                ));
            }
            let routed = routers.contains_key(&ix.name);
            if ix.generation != 0 {
                // A current index: its rows and tombstones at their versions.
                if routed {
                    undecided.push(format!(
                        "index {} is a routed current index: its version allocator is not carried by this build",
                        ix.name
                    ));
                    continue;
                }
                let replayed = match source072::replay_versioned(&std::path::PathBuf::from(format!("shard-{}", ix.shard)), &ix.base, &ix.runs, &ix.wal) {
                    Ok(r) => r,
                    Err(d) => {
                        undecided.push(defect_line(&d));
                        continue;
                    }
                };
                // The rows this shard holds and keeps: another shard's copy of an
                // id is that shard's, never this one's.
                let mut kept = BTreeSet::new();
                for (id, (v, version)) in replayed.rows {
                    if shard_for(&id.to_le_bytes(), n) != ix.shard {
                        undecided.push(format!("row {id} of {} is on shard-{}, where no read of it goes", ix.name, ix.shard));
                    } else {
                        entry.rows.insert(id, v);
                        entry.versions.insert(id, version);
                        kept.insert(id);
                    }
                }
                // Payload declarations of this shard's log, for the rows it
                // keeps. A copy left undecided has no version to hold a blob to
                // and speaks for no other shard's copy.
                entry.declared.extend(replayed.refs.into_iter().filter(|(id, _)| kept.contains(id)));
                for (id, version) in replayed.tombstones {
                    if shard_for(&id.to_le_bytes(), n) != ix.shard {
                        undecided.push(format!("a tombstone of {id} of {} is on shard-{}, where no write of it goes", ix.name, ix.shard));
                    } else {
                        entry.tombstones.insert(id, version);
                    }
                }
                continue;
            }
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
            // Recovery takes the first unreadable record as the end of the log: what
            // follows would be missing from source and verification alike. So every
            // segment is read to a determinate end first.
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
            let vlog = skeg_core::vlog::VLog::open_read_only_held(&path, lock)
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
                if let Some((tenant, generation, name, id, version)) = blob_v2_of(&key) {
                    let index = content.indexes.get(name);
                    if generation == 0 {
                        undecided.push(format!(
                            "shard-{shard} holds a payload of row {id} of {name} at generation zero with version \
                             {version}: a 0.8 build wrote into the legacy index"
                        ));
                        continue;
                    }
                    if let Some(ix) = index.filter(|ix| ix.generation == generation) {
                        let owner = index_tenant(name).expect("an index read above");
                        let current = ix.versions.get(&id) == Some(&version);
                        if tenant != owner {
                            undecided.push(format!(
                                "shard-{shard} holds a payload of row {id} of {name} under tenant {tenant:#x}, and the \
                                 index is tenant {owner:#x}'s"
                            ));
                            continue;
                        }
                        if current && shard_for(&id.to_le_bytes(), n) == shard {
                            payloads.insert((name.to_owned(), id), value.clone());
                        } else {
                            undecided.push(format!(
                                "shard-{shard} holds a payload of row {id} of {name} at version {version}, which is not \
                                 the row's live version: an orphan blob"
                            ));
                            continue;
                        }
                    } else if index.is_some() || !reached {
                        undecided.push(format!(
                            "shard-{shard} holds a payload of row {id} of {name} for generation {generation:#x}, \
                             which no index of the source has"
                        ));
                        continue;
                    }
                } else if let Some((tenant, name, id)) = blob_of(&key, &names) {
                    if content.indexes[name].generation != 0 {
                        undecided.push(format!(
                            "shard-{shard} holds a 0.7 payload key of row {id} of {name}, a current index whose \
                             payloads no read takes from such a key"
                        ));
                        continue;
                    }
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
        // A current index's log and value log must agree: a payload the log
        // declares is there at the row's version; a row the log clears has none.
        for (name, ix) in &content.indexes {
            for (id, declared) in &ix.declared {
                let held = payloads.contains_key(&(name.clone(), *id));
                match declared {
                    source072::PayloadRef::Blob(v) if *v != ix.versions[id] || !held => undecided.push(format!(
                        "the log declares the payload of row {id} of {name} at version {v} (the row is at {}) and no \
                         blob there holds it",
                        ix.versions[id]
                    )),
                    source072::PayloadRef::Cleared if held => undecided.push(format!(
                        "the log clears the payload of row {id} of {name}, and a blob at the row's version holds one"
                    )),
                    _ => {}
                }
            }
        }
        content.payloads = payloads;
        content.kv = kv;
        Ok(if undecided.is_empty() { Ok(content) } else { Err(undecided) })
    }
}

fn bits_to_f32(v: &[u32]) -> Vec<f32> {
    v.iter().map(|b| f32::from_bits(*b)).collect()
}

/// A shard's error reading the destination back: the engine's refusal of
/// memory stays the run's refusal, typed.
fn storage(what: &str, e: ShardError, cap: u64) -> io::Error {
    write_failed(super::writer::shard_error(what, e, cap))
}

/// Writes the destination is sent at once; each shard's inbox is charged
/// for this many before it is opened.
const WRITES_IN_FLIGHT: usize = 256;
// The streamed writers send theirs under the same inbox charge.
const _: () = assert!(super::kv_stream::IN_FLIGHT <= WRITES_IN_FLIGHT && super::writer::IN_FLIGHT <= WRITES_IN_FLIGHT);

/// A writer's error as the run's: a refusal of memory stays one, so the
/// run ends RESOURCES and not FAILED.
/// An index's rows, each on a credit of its own taken before its vector and
/// payload are copied out of the source, `WRITES_IN_FLIGHT` at once. The
/// credit goes to the shard with the row and comes back when the shard is done
/// with it, whatever became of this call meanwhile.
pub(crate) async fn write_rows(
    s: &ShardSet,
    budget: &Budget,
    name: &str,
    rows: &BTreeMap<u64, Vec<u32>>,
    payloads: &BTreeMap<(String, u64), Vec<u8>>,
    tenant: u128,
) -> io::Result<()> {
    use futures_util::TryStreamExt;
    stream::iter(rows)
        .map(|(id, v)| async move {
            let source = payloads.get(&(name.to_owned(), *id)).map(Vec::as_slice);
            let credit = budget
                .charge_size("a converted row in flight", row_write_bytes(name, v.len(), source.map(<[u8]>::len)))
                .map_err(io::Error::other)?;
            let blob = source.map(Bytes::copy_from_slice);
            s.vset_converted(name, *id, bits_to_f32(v), tenant, None, blob, credit.into_reservation())
                .await
                .map_err(|e| write_failed(super::writer::shard_error(&format!("writing rows of {name}"), e, budget.cap())))
        })
        .buffer_unordered(WRITES_IN_FLIGHT)
        .try_for_each(|()| std::future::ready(Ok(())))
        .await
}

fn write_failed(e: super::writer::WriteError) -> io::Error {
    match e {
        super::writer::WriteError::Refused(r) => io::Error::other(r),
        super::writer::WriteError::Io(e) => e,
    }
}

/// Write `content` into the destination, which is marked `CONVERTING`.
pub(crate) async fn write(
    locks: &SourceLocks,
    dest: &Destination,
    n: usize,
    content: &SourceContent,
    kv: &BTreeMap<Vec<u8>, Vec<u8>>,
    budget: &Budget,
    writer: Writer,
    prefixed: PrefixedKeys,
) -> io::Result<()> {
    let governor = budget.governor();
    let (s, open) = open_destination(dest.path(), n, false, budget).await?;
    let cap = budget.cap();
    let routed: BTreeSet<String> = content.routed.iter().map(|r| r.name.clone()).collect();
    // A routed index's rows are joined across shards and streamed whatever
    // the writer; the others are streamed when it streams.
    let streamed = |name: &str| writer == Writer::Streaming || routed.contains(name);
    let result = async {
        let mut records = super::trace::phase("write-kv", Some(&governor));
        if writer == Writer::Streaming {
            let stats = super::kv_stream::KvStats::default();
            let scratch = dest.path().parent().unwrap_or(dest.path());
            let r = super::kv_stream::write_kv(&s, locks, budget, prefixed, scratch, &stats).await;
            use std::sync::atomic::Ordering::Relaxed;
            for (c, v) in [
                ("source_shards", &stats.source_shards),
                ("records", &stats.records),
                ("key_bytes", &stats.key_bytes),
                ("value_bytes", &stats.value_bytes),
            ] {
                records.add(c, v.load(Relaxed));
            }
            r.map_err(write_failed)?;
        } else {
            // Records first: an index created after them certifies its blob
            // namespace only if none of them is in it, so an import is never
            // taken for the engine's own.
            // Concurrent: each write is durable and the group committer folds
            // those in flight into one sync.
            let shards = &s;
            let written: Vec<_> = stream::iter(kv)
                .map(|(key, value)| async move {
                    let credit = budget
                        .charge_size("a converted record in flight", crate::shard::kv_write_bytes(key.len(), value.len()))
                        .map_err(io::Error::other)?;
                    shards
                        .set_converted(Bytes::copy_from_slice(key), Bytes::copy_from_slice(value), credit.into_reservation())
                        .await
                        .map_err(|e| write_failed(super::writer::shard_error("writing a KV record", e, cap)))
                })
                .buffer_unordered(WRITES_IN_FLIGHT)
                .collect()
                .await;
            for r in written {
                r?;
            }
        }
        if writer == Writer::Materialised {
            records.add("records", kv.len() as u64);
        }
        records.ok();
        drop(records);
        let mut indexes = super::trace::phase("write-indexes", Some(&governor));
        for (name, ix) in &content.indexes {
            // A tenant's index keeps its scoped name, and its rows are that
            // tenant's writes: the payload blobs land under its tenant.
            let tenant = index_tenant(name).map_err(io::Error::other)?;
            if ix.generation != 0 {
                // A current index is carried as the same incarnation:
                // generation, each row and tombstone at its version, so
                // no later write goes below what the source held.
                s.vindex_create_converted(name, ix.dim, ix.kind.unwrap_or(DEFAULT_KIND), ix.generation, None)
                    .await
                    .map_err(|e| storage(&format!("creating index {name}"), e, budget.cap()))?;
                if streamed(name) {
                    continue;
                }
                let shards = &s;
                let rows: Vec<_> = stream::iter(&ix.rows)
                    .map(|(id, v)| async move {
                        let source = content.payloads.get(&(name.clone(), *id));
                        let needs = row_write_bytes(name, v.len(), source.map(Vec::len));
                        let credit = budget.charge_size("a converted row in flight", needs).map_err(io::Error::other)?;
                        let payload = source.map(|p| Bytes::copy_from_slice(p));
                        shards.vset_converted(name, *id, bits_to_f32(v), tenant, Some(ix.versions[id]), payload, credit.into_reservation())
                            .await
                            .map_err(|e| write_failed(super::writer::shard_error(&format!("writing rows of {name}"), e, cap)))
                    })
                    .buffer_unordered(WRITES_IN_FLIGHT)
                    .collect()
                    .await;
                for r in rows {
                    r?;
                }
                let tombstones: Vec<_> = stream::iter(&ix.tombstones)
                    .map(|(id, version)| async move {
                        let credit = budget
                            .charge_size("a converted tombstone in flight", tombstone_write_bytes(name))
                            .map_err(io::Error::other)?;
                        shards.vdel_converted(name, *id, tenant, *version, credit.into_reservation())
                            .await
                            .map_err(|e| write_failed(super::writer::shard_error(&format!("writing tombstones of {name}"), e, cap)))
                    })
                    .buffer_unordered(WRITES_IN_FLIGHT)
                    .collect()
                    .await;
                for r in tombstones {
                    r?;
                }
                continue;
            }
            s.vindex_create_scoped(name, ix.dim, ix.kind.unwrap_or(DEFAULT_KIND), DISK_BACKEND)
                .await
                .map_err(|e| storage(&format!("creating index {name}"), e, budget.cap()))?;
            if streamed(name) {
                continue;
            }
            write_rows(&s, budget, name, &ix.rows, &content.payloads, tenant).await?;
        }
        indexes.ok();
        drop(indexes);
        if writer == Writer::Streaming || !routed.is_empty() {
            let mut vectors = super::trace::phase("write-vectors-streamed", Some(&governor));
            let plan = super::source072::plan::plan_vectors(locks, budget).map_err(|e| write_failed(e.into()))?;
            if let Some(d) = plan.defects.first() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("the plan found what the whole read did not: {d:?}")));
            }
            let stats = super::writer::WriterStats::default();
            let scratch = dest.path().parent().unwrap_or(dest.path());
            let r = async {
                if writer == Writer::Streaming {
                    super::writer::write_vectors(&s, locks, &plan, &routed, budget, scratch, &stats).await?;
                }
                for name in &routed {
                    super::writer::write_routed(&s, locks, &plan, name, budget, scratch, &stats).await?;
                }
                Ok(())
            }
            .await;
            use std::sync::atomic::Ordering::Relaxed;
            for (c, v) in [
                ("source_shards", &stats.source_shards),
                ("rows", &stats.rows),
                ("tombstones", &stats.tombstones),
                ("payloads", &stats.payloads),
                ("payload_bytes", &stats.payload_bytes),
                ("vector_bytes", &stats.vector_bytes),
                ("writer_credit_peak", &stats.writer_credit_peak),
                ("writer_credit_left", &stats.writer_credit),
                ("credit_to_shards", &stats.credit_to_shards),
                ("producer_wait_us", &stats.producer_wait_us),
                ("consumer_wait_us", &stats.consumer_wait_us),
            ] {
                vectors.add(c, v.load(Relaxed));
            }
            match r {
                Ok(()) => vectors.ok(),
                Err(super::writer::WriteError::Refused(r)) => {
                    vectors.refused();
                    return Err(io::Error::other(r));
                }
                Err(super::writer::WriteError::Io(e)) => return Err(e),
            }
        }
        Ok::<(), io::Error>(())
    }
    .await;
    s.shutdown().await.map_err(|e| io::Error::other(format!("closing the destination: {e:?}")))?;
    // The set's own heap goes before the credit that covers it.
    drop(s);
    drop(open);
    result
}

/// Refuse the verifying reopen as a budget would: a run's outcome when the
/// last phase runs short.
#[cfg(test)]
pub(crate) static REFUSE_VERIFYING_REOPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Open the destination's `n` shards. Beside the floor (charged first), the
/// open is charged from the files: each shard's recovery while it opens
/// (scan window and winners' cache when no snapshot starts it) and what the
/// open store keeps beside its index. Once open the charge shrinks to the
/// resident part, dropped after the set closes. Each shard's disk indexes
/// are admitted the same way, from their files, before they load: the
/// shards hold those promises as their indexes' own.
async fn open_destination(dest: &std::path::Path, n: usize, read_only: bool, budget: &Budget) -> io::Result<(ShardSet, super::budget::Charge)> {
    use super::source_kv::MEASURING_FIXED;
    // Named by the open's purpose: a refusal says which one ran short.
    let (measured_for, opened_for, indexes_for) = if read_only {
        ("measuring the destination to verify it", "reopening the destination to verify it (recovery, resident)", "reopening the destination's indexes to verify it")
    } else {
        ("measuring the destination to write it", "opening the destination to write it (recovery, resident)", "opening the destination's indexes to write it")
    };
    let mut measuring = budget.charge(measured_for, MEASURING_FIXED).map_err(io::Error::other)?;
    let (mut scratch, mut resident) = (0u64, 0u64);
    let mut indexes = Vec::with_capacity(n);
    for shard in 0..n {
        let dir = dest.join(format!("shard-{shard}"));
        // A shard the open is to make opens as an empty store; one there is
        // measured.
        if !read_only && !dir.exists() {
            let bound = skeg_core::vlog::empty_open_bound();
            scratch = scratch.saturating_add(bound.scratch);
            resident = resident.saturating_add(bound.resident);
            indexes.push(0);
            continue;
        }
        let mut refused = None;
        let measured = skeg_core::vlog::open_bound_within(skeg_core::vlog::Root::Path(&dir), &mut |total| {
            match measuring.resize(total.saturating_add(MEASURING_FIXED)) {
                Ok(()) => std::ops::ControlFlow::Continue(()),
                Err(r) => {
                    refused = Some(r);
                    std::ops::ControlFlow::Break(())
                }
            }
        });
        let bound = match (measured, refused) {
            (Ok(b), _) => b,
            (Err(_), Some(r)) => return Err(io::Error::other(r)),
            (Err(e), None) => return Err(io::Error::other(format!("{}: {e}", dir.display()))),
        };
        scratch = scratch.saturating_add(bound.scratch);
        resident = resident.saturating_add(bound.resident);
        // Reopened to verify, the key index is the files', whatever the
        // source said it would be: a destination holding more keys is
        // admitted for them, or refused.
        if read_only {
            let keys = super::budget::key_index_bytes(bound.keys, bound.key_bytes).unwrap_or(u64::MAX);
            resident = resident.saturating_add(keys);
        }
        indexes.push(indexes_bound(&dir)?);
    }
    #[cfg(test)]
    if read_only && REFUSE_VERIFYING_REOPEN.load(std::sync::atomic::Ordering::Acquire) {
        let requested = scratch.saturating_add(resident);
        return Err(io::Error::other(Refusal::Exceeds { what: opened_for.to_owned().into(), requested, reserved: budget.reserved(), cap: budget.cap() }));
    }
    // The shards open at once: every one's recovery together.
    let mut open = budget
        .charge_size(opened_for, scratch.checked_add(resident))
        .map_err(io::Error::other)?;
    drop(measuring);
    let total = indexes.iter().try_fold(0u64, |a, &b| a.checked_add(b));
    let mut admitted = budget
        .charge_size(indexes_for, total)
        .map_err(io::Error::other)?
        .into_reservation();
    let admitted = indexes
        .iter()
        .map(|&b| admitted.split(b).ok_or_else(|| io::Error::other("the indexes' promise splits short of their sum")))
        .collect::<io::Result<Vec<_>>>()?;
    let s = ShardSet::open_for_conversion_admitted(dest, n, read_only, budget.governor(), admitted)?;
    open.resize(resident).map_err(io::Error::other)?;
    Ok((s, open))
}

/// What a shard's disk indexes are admitted for before they load: each
/// index directory under it at its files' bound.
fn indexes_bound(shard: &std::path::Path) -> io::Result<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(shard)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(index) = name.to_str().and_then(|n| n.strip_prefix("vindex-")) else { continue };
        if entry.file_type()?.is_dir() {
            let bound = crate::shard::admitted_index_bytes(index, &entry.path()).map_err(|e| io::Error::other(format!("{}: {e}", entry.path().display())))?;
            total = total.saturating_add(bound);
        }
    }
    Ok(total)
}

/// Records in one answer of the destination's enumeration when the run
/// sets none: a test sets a few, to cross the windows' edges.
#[cfg(test)]
pub(crate) static WINDOW_RECORDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The most records one answer of the destination's enumeration carried,
/// and how many answers there were, since a test last reset them.
#[cfg(test)]
pub(crate) static LARGEST_ANSWER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static ANSWERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn answered(records: usize) {
    LARGEST_ANSWER.fetch_max(records, std::sync::atomic::Ordering::AcqRel);
    ANSWERS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// Read the destination back after a reopen and compare with the source:
/// every row by bits, every payload, every KV record, and nothing else. Each
/// destination key must be a carried record or a carried row's payload blob.
pub(crate) async fn verify(
    dest: &Destination,
    n: usize,
    content: &SourceContent,
    kv: &BTreeMap<Vec<u8>, Vec<u8>>,
    budget: &Budget,
) -> io::Result<super::diagnostics::Diagnostics> {
    // What does not read back, within its own charge, taken first: every
    // finding counted, the first ones kept.
    let mut wrong = super::diagnostics::Diagnostics::new(budget).map_err(io::Error::other)?;
    let (s, open) = open_destination(dest.path(), n, true, budget).await?;
    let result = verify_open(&s, n, content, kv, budget, &mut wrong).await;
    s.shutdown().await.map_err(|e| io::Error::other(format!("closing the destination: {e:?}")))?;
    // The set's own heap goes before the credit that covers it.
    drop(s);
    drop(open);
    result?;
    verify_files(dest, content, budget, &mut wrong)?;
    Ok(wrong)
}

/// Current indexes read back from the destination's files by the independent
/// reader, not the engine: generation on every shard, every row and
/// tombstone at its version, each on the shard its id routes to.
///
/// One index of one shard at a time, compared as it is read and let go:
/// what is held at once is that index-shard's files and replay, which grows
/// with its rows. The bound that remains materialised here, uncharged.
fn verify_files(dest: &Destination, content: &SourceContent, budget: &Budget, wrong: &mut super::diagnostics::Diagnostics) -> io::Result<()> {
    if content.indexes.values().all(|ix| ix.generation == 0) {
        return Ok(());
    }
    // The reader's own structures for the whole pass, taken first: every
    // shard's registry (an entry per index), the per-index counts, its
    // listings and paths.
    let structures = content
        .indexes
        .keys()
        .map(|name| (name.len() as u64).saturating_add(REGISTRY_ENTRY))
        .fold(0u64, u64::saturating_add)
        .saturating_mul(dest_shards(dest)? as u64 + 1)
        .saturating_add(REPLAY_FIXED);
    let _structures = budget.charge("the destination's files listed", structures).map_err(io::Error::other)?;
    let locks = crate::convert::lock_source(dest.path())?;
    let n = locks.shards().len();
    // Per current index: its generations, and its rows and tombstones counted.
    let mut held: BTreeMap<&str, (BTreeSet<u128>, usize, usize)> = BTreeMap::new();
    // The rows' findings and the files' damage, in the order they are met.
    let found = std::cell::RefCell::new(&mut *wrong);
    let overflow = std::cell::Cell::new(None);
    source072::visit_vectors(
        &locks,
        |ix| {
            let Some((name, source)) = content.indexes.get_key_value(&ix.name).filter(|(_, s)| s.generation != 0) else {
                return Ok(());
            };
            let entry = held.entry(name.as_str()).or_default();
            entry.0.insert(ix.generation);
            match source072::replay_versioned(std::path::Path::new(&ix.name), &ix.base, &ix.runs, &ix.wal) {
                Ok(r) => {
                    let elsewhere = |id: &u64| shard_for(&id.to_le_bytes(), n) != ix.shard;
                    for (id, (_, version)) in &r.rows {
                        entry.1 += 1;
                        if source.versions.get(id) != Some(version) || elsewhere(id) {
                            found.borrow_mut().record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name}: row {id} reads back at version {version} on shard-{}", ix.shard)).map_err(io::Error::other)?;
                        }
                    }
                    for (id, version) in &r.tombstones {
                        entry.2 += 1;
                        if source.tombstones.get(id) != Some(version) || elsewhere(id) {
                            found.borrow_mut().record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name}: tombstone {id} reads back at version {version} on shard-{}", ix.shard)).map_err(io::Error::other)?;
                        }
                    }
                }
                Err(d) => found.borrow_mut().record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "the destination reads back damaged: {}", DefectLine(&d))).map_err(io::Error::other)?,
            }
            Ok(())
        },
        // One index of one shard read and replayed at a time, admitted
        // before it is read for what its files can make in memory.
        |idir| {
            let bytes = files_bytes(&dest.path().join(idir))?;
            let replay = bytes.checked_mul(REPLAY_PER_FILE_BYTE).and_then(|b| b.checked_add(REPLAY_FIXED));
            budget.charge_size("an index of the destination read and replayed", replay).map_err(io::Error::other)
        },
        |d| {
            if let Err(r) = found.borrow_mut().record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "the destination reads back damaged: {}", DefectLine(&d))) {
                overflow.set(Some(r));
            }
        },
    )?;
    if let Some(r) = overflow.take() {
        return Err(io::Error::other(r));
    }
    for (name, ix) in content.indexes.iter().filter(|(_, ix)| ix.generation != 0) {
        let Some((generations, rows, tombstones)) = held.get(name.as_str()) else {
            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name} is not in the destination's files")).map_err(io::Error::other)?;
            continue;
        };
        if generations.iter().ne([ix.generation].iter()) {
            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name} reads back with generations {generations:x?}, the source's {:#x}", ix.generation)).map_err(io::Error::other)?;
        }
        if *rows != ix.versions.len() {
            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name}: its rows read back at other versions than the source's")).map_err(io::Error::other)?;
        }
        if *tombstones != ix.tombstones.len() {
            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name}: tombstones {tombstones} read back, the source held {}", ix.tombstones.len())).map_err(io::Error::other)?;
        }
    }
    Ok(())
}

/// What reading and replaying one index of one shard holds per byte of its
/// files: the files read whole, their rows decoded, the replay's map of the
/// newest row per id with its own copy of each vector, the versions known.
/// A row is at least its id, version and vector on disk, and its decoded
/// forms are a few times that; the gate over a destination's replay holds
/// it to account.
const REPLAY_PER_FILE_BYTE: u64 = 8;
/// Beside it: the reader's own buffers and lists.
const REPLAY_FIXED: u64 = 64 << 10;
/// One index in one shard's registry as the reader holds it, beside its
/// name, and in the pass's counts.
const REGISTRY_ENTRY: u64 = 512;

/// The shards under the destination: its `shard-N` directories.
fn dest_shards(dest: &Destination) -> io::Result<usize> {
    let mut n = 0;
    for entry in std::fs::read_dir(dest.path())? {
        n += usize::from(entry?.file_name().to_str().is_some_and(|name| name.starts_with("shard-")));
    }
    Ok(n)
}

/// The bytes of every file under `dir`.
fn files_bytes(dir: &std::path::Path) -> io::Result<u64> {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        for entry in std::fs::read_dir(&at)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                stack.push(entry.path());
            } else if kind.is_file() {
                total = total.saturating_add(entry.metadata()?.len());
            }
        }
    }
    Ok(total)
}

/// Records and held bytes of one window of the destination's enumeration.
const WINDOW_RECORDS_DEFAULT: usize = 256;
const WINDOW_BYTES: usize = 256 << 10;
/// One node of a count by name, its edges included: a map allocates whole
/// nodes, holding at least five entries each but the root.
const COUNT_NODE: usize = 640;

fn window_records() -> usize {
    #[cfg(test)]
    if let w @ 1.. = WINDOW_RECORDS.load(std::sync::atomic::Ordering::Acquire) {
        return w;
    }
    WINDOW_RECORDS_DEFAULT
}

/// Per index of the source: its rows on each shard, by the routing.
fn rows_by_shard(content: &SourceContent, n: usize) -> BTreeMap<&str, Vec<usize>> {
    let mut out: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (name, ix) in &content.indexes {
        let on = out.entry(name.as_str()).or_insert_with(|| vec![0; n]);
        for id in ix.rows.keys() {
            on[shard_for(&id.to_le_bytes(), n)] += 1;
        }
    }
    out
}

/// Per shard: the keys the source puts there, KV records and the payload
/// blobs of its rows.
fn keys_by_shard(content: &SourceContent, kv: &BTreeMap<Vec<u8>, Vec<u8>>, n: usize) -> Vec<usize> {
    let mut on = vec![0usize; n];
    for k in kv.keys() {
        on[shard_for(k, n)] += 1;
    }
    for (name, id) in content.payloads.keys() {
        if content.indexes.get(name).is_some_and(|ix| ix.rows.contains_key(id)) {
            on[shard_for(&id.to_le_bytes(), n)] += 1;
        }
    }
    on
}

/// Four maps by name (declarations, the source's rows per shard, a shard's
/// generations and rows), each in whole nodes; the names two of them own,
/// the source's rows per shard, the keys per shard.
fn counts_bytes(content: &SourceContent, n: usize) -> usize {
    (content.indexes.len().div_ceil(5) + 1)
        .saturating_mul(COUNT_NODE)
        .saturating_mul(4)
        .saturating_add(content.indexes.keys().map(|name| 2 * name.len() + n * std::mem::size_of::<usize>()).sum::<usize>())
        .saturating_add(n * std::mem::size_of::<usize>())
}

async fn verify_open(s: &ShardSet, n: usize, content: &SourceContent, kv: &BTreeMap<Vec<u8>, Vec<u8>>, budget: &Budget, wrong: &mut super::diagnostics::Diagnostics) -> io::Result<()> {
    let cap = budget.cap();
    // The per-index and per-shard counts, taken first and held to the end;
    // each window's own credit goes with its request, wide enough for the
    // largest record read back alone.
    let records = window_records();
    let largest = kv
        .iter()
        .map(|(k, v)| k.len() + v.len())
        .chain(content.indexes.values().map(|ix| ix.dim as usize * std::mem::size_of::<f32>()))
        .max()
        .unwrap_or(0);
    let mut bytes = WINDOW_BYTES.max(largest.saturating_mul(2));
    let credit = budget.charge("the destination's counts", counts_bytes(content, n) as u64).map_err(io::Error::other)?;
    // One record read back at a time: its request in flight, the record as
    // read and its copy compared.
    let read_back = (largest as u64).checked_mul(2).and_then(|b| b.checked_add(crate::shard::request_bytes()));
    let reading = budget.charge_size("a record read back", read_back).map_err(io::Error::other)?;
    for (name, ix) in &content.indexes {
        for (id, v) in &ix.rows {
            let back = s.vget(name, *id).await.map_err(|e| storage("reading a row back", e, cap))?;
            if back.map(|b| b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).as_ref() != Some(v) {
                wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "row {id} of {name} reads back different")).map_err(io::Error::other)?;
            }
        }
    }
    for (key, value) in kv {
        let back = s.get(key).await.map_err(|e| storage("reading a KV record back", e, cap))?;
        if back.as_deref() != Some(value.as_slice()) {
            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| w.write_str("a KV record reads back different")).map_err(io::Error::other)?;
        }
    }
    drop(reading);
    // What the source puts on each shard, counted: what a shard holds is
    // each checked against the source as it is read, nothing of it kept, and
    // a shard that holds only what the source accounts for, as many of it
    // as the source puts there, holds exactly that.
    let rows_on = rows_by_shard(content, n);
    let keys_on = keys_by_shard(content, kv, n);
    // Every shard declares every index, whether or not a row routes to it.
    let mut declared: BTreeMap<&str, usize> = BTreeMap::new();
    for at in 0..n {
        let mut generations: BTreeMap<String, u128> = BTreeMap::new();
        let mut rows: BTreeMap<String, usize> = BTreeMap::new();
        let mut keys = 0usize;
        let mut cursor = crate::shard::Cursor::start();
        loop {
            let asked = crate::shard::window_bytes(records, bytes).and_then(|w| w.checked_add(crate::shard::request_bytes()));
            let held = budget.charge_size("a window of the destination's enumeration", asked).map_err(io::Error::other)?;
            let mut window = s
                .contents_window(at, cursor.clone(), records, bytes, held.into_reservation())
                .await
                .map_err(|e| storage("listing the destination", e, cap))?;
            #[cfg(test)]
            answered(window.records.len());
            // Each record let go once checked; the window's credit with the
            // window, after its records.
            for record in std::mem::take(&mut window.records) {
                match record {
                    crate::shard::Record::Index { name, generation } => {
                        match content.indexes.get_key_value(&name) {
                            Some((source_name, source)) => {
                                *declared.entry(source_name.as_str()).or_insert(0) += 1;
                                if source.generation != 0 && generation != source.generation {
                                    wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name} has generation {generation:#x} on shard-{at}, the source's {:#x}", source.generation)).map_err(io::Error::other)?;
                                }
                            }
                            None => wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name} on shard-{at}, the source has none")).map_err(io::Error::other)?,
                        }
                        generations.insert(name, generation);
                    }
                    crate::shard::Record::Row { index, id, version, payload } => {
                        let Some(source) = content.indexes.get(&index) else { continue };
                        // Placed by hash, a routed source's rows included.
                        if shard_for(&id.to_le_bytes(), n) != at {
                            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "row {id} of {index} is on shard-{at}, not on the shard its id routes to")).map_err(io::Error::other)?;
                        }
                        if !source.rows.contains_key(&id) {
                            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "row {id} of {index} on shard-{at}, the source has none")).map_err(io::Error::other)?;
                        }
                        if source.generation != 0 && source.versions.get(&id) != Some(&version) {
                            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "row {id} of {index} has version {version}, the source's {:?}", source.versions.get(&id))).map_err(io::Error::other)?;
                        }
                        if payload.as_deref() != content.payloads.get(&(index.clone(), id)).map(Vec::as_slice) {
                            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "the payload of row {id} of {index} reads back different")).map_err(io::Error::other)?;
                        }
                        if payload.is_some() {
                            let g = generations.get(&index).copied().unwrap_or(0);
                            let key = crate::shard::payload_blob_key(index_tenant(&index).unwrap_or(0), crate::shard::IndexGeneration::new(g), &index, id, version);
                            // One key, two writes: whichever came last is what
                            // the destination holds. Refused by name, never settled.
                            if kv.contains_key(&key) {
                                wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "a KV record and the payload of row {id} of {index} have one destination key")).map_err(io::Error::other)?;
                            }
                        }
                        *rows.entry(index).or_insert(0) += 1;
                    }
                    crate::shard::Record::Key(key) => {
                        // A record on its key's shard, or the payload blob of
                        // one of this shard's rows in its index's incarnation
                        // here. A copy anywhere else is a key too many.
                        let record = kv.contains_key(key.as_ref()) && shard_for(&key, n) == at;
                        let blob = !record
                            && crate::shard::payload_blob_of(&key).is_some_and(|(tenant, generation, name, id, version)| {
                                content.indexes.get(name).is_some_and(|ix| ix.rows.contains_key(&id))
                                    && content.payloads.contains_key(&(name.to_owned(), id))
                                    && index_tenant(name).unwrap_or(0) == tenant
                                    && generations.get(name) == Some(&generation)
                                    && shard_for(&id.to_le_bytes(), n) == at
                                    && crate::shard::payload_blob_key(tenant, crate::shard::IndexGeneration::new(generation), name, id, version)[..] == key[..]
                            });
                        if record || blob {
                            keys += 1;
                        } else {
                            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "a key held on shard-{at} the source does not account for")).map_err(io::Error::other)?;
                        }
                    }
                }
            }
            match window.next {
                crate::shard::Next::More(next) => cursor = next,
                crate::shard::Next::End => break,
                // One record larger than the window: the next window holds
                // it, if the budget does.
                crate::shard::Next::Oversize(need) => {
                    bytes = usize::try_from(need).map_err(|_| io::Error::other("a record of the destination larger than memory"))?;
                }
            }
        }
        for (name, on) in &rows_on {
            let held = rows.get(*name).copied().unwrap_or(0);
            if held != on[at] {
                wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "{name}: {held} live rows on shard-{at}, the source {}", on[at])).map_err(io::Error::other)?;
            }
        }
        if keys != keys_on[at] {
            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "{} keys on shard-{at} the source accounts for, of its {}", keys, keys_on[at])).map_err(io::Error::other)?;
        }
    }
    for name in content.indexes.keys() {
        let on = declared.get(name.as_str()).copied().unwrap_or(0);
        if on != n {
            wrong.record(super::diagnostics::Undecided::DestinationDiffers, |w| write!(w, "index {name} is declared on {on} of {n} shards")).map_err(io::Error::other)?;
        }
    }
    // The counts go before the credit that covers them.
    drop((declared, rows_on, keys_on));
    drop(credit);
    Ok(())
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

/// Publish a verified conversion: report, then manifest (temporary beside
/// `CONVERTING`, synced, renamed without replacing, directory synced), then
/// `CONVERTING` removed and the directory synced again. Until that last step
/// every open refuses the store. After it the manifest declares neither
/// authentication nor quotas: activation waits for
/// `skeg convert --declare-auth … --declare-quotas …`.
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
        + &current_lines(c)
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

/// What a current index carried keeps, and what it cannot.
fn current_lines(c: &Carried) -> String {
    c.current
        .iter()
        .map(|i| {
            format!(
                "index {} was a current index (generation {:#034x}): carried as that incarnation, {} rows at \
                 their versions and {} tombstones at theirs - every version the source still represented, so \
                 that no later write goes below one; a version the source's own maintenance had already \
                 dropped is not represented and is not carried\n",
                i.name, i.generation, i.rows, i.tombstones
            )
        })
        .collect()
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

/// Engine memory outside its promises for this run's destination: each
/// shard's value cache and key index (records and payload blobs), plus a row
/// cache per segment the flushes can make. Opening is charged at each open
/// ([`open_destination`]). `None` on overflow. Computed from the whole read:
/// the oracle for the floor the verdict counts.
#[cfg(test)]
fn floor_of(content: &SourceContent, kv: &BTreeMap<Vec<u8>, Vec<u8>>, n: usize) -> Option<(super::budget::Floor, Vec<super::budget::KeyTable>)> {
    use super::budget::{Floor, KeyTable};
    let flush = crate::shard::FLUSH_ROWS as u64;
    let mut tables = vec![KeyTable::default(); n];
    let mut add = |shard: usize, len: u64| -> Option<()> {
        let t = &mut tables[shard];
        t.keys = t.keys.checked_add(1)?;
        t.key_bytes = t.key_bytes.checked_add(len)?;
        Some(())
    };
    for k in kv.keys() {
        add(shard_for(k, n), k.len() as u64)?;
    }
    // A blob key: tenant, marker, generation, name, id, version; on the
    // shard its row is on.
    for (name, id) in content.payloads.keys() {
        add(shard_for(&id.to_le_bytes(), n), (16 + 3 + 16 + 8 + 8 + name.len()) as u64)?;
    }
    let n = n as u64;
    // Per index and shard: the base, and a run per full flush; a shard's
    // runs are at most its rows over the flush size, rounded up.
    let mut segments = 0u64;
    for ix in content.indexes.values() {
        segments = segments.checked_add(n.checked_mul(2)?.checked_add(ix.rows.len() as u64 / flush)?)?;
    }
    let floor = Floor {
        shards: n,
        value_cache_per_shard: crate::shard::CONVERSION_VALUE_CACHE as u64,
        segments,
        row_cache_per_segment: skeg_vector::configured_rerank_cache_budget_bytes(),
    };
    Some((floor, tables))
}

/// How the destination's vector rows are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Writer {
    /// From the whole read. A routed index is streamed regardless.
    Materialised,
    /// Replayed from the source's files, a row at a time ([`super::writer`]).
    Streaming,
}

/// Read, write, verify. Damage, ambiguity or a destination that does not read
/// back as the source is INCOMPLETE; I/O failure is an error.
pub(crate) async fn convert(
    locks: &SourceLocks,
    dest: &Destination,
    prefixed: PrefixedKeys,
    budget: &Budget,
    writer: Writer,
) -> io::Result<Converted> {
    let n = locks.shards().len();
    let governor = budget.governor();
    let mut read = super::trace::phase("read-source", Some(&governor));
    // The sort the replays spill to lives beside the destination.
    let scratch = dest.path().parent().unwrap_or(dest.path());
    let (content, counts) = match read_counted(locks, budget, scratch, prefixed).await {
        Ok(Ok(c)) => c,
        // The run ends here: its outcome leaves the budget with it.
        Ok(Err(report)) => return Ok(Converted::Incomplete(report.into_not_decided())),
        Err(e) => {
            return match e.get_ref().and_then(|inner| inner.downcast_ref::<Refusal>()) {
                Some(refused) => {
                    read.refused();
                    super::trace::refused(refused);
                    Ok(Converted::OutOfBudget(refused.clone()))
                }
                None => Err(e),
            };
        }
    };
    read.add("indexes", content.indexes.len() as u64);
    read.add("rows", content.indexes.values().map(|ix| ix.rows.len() as u64).sum());
    read.add("payloads", content.payloads.len() as u64);
    read.add("kv", content.kv.len() as u64);
    read.ok();
    drop(read);
    let (kv, declared) = match destination_kv(&content, prefixed) {
        Ok(d) => d,
        Err(why) => return Ok(Converted::Incomplete(super::NotDecided::listed(why))),
    };
    // Engine floor: charged before the destination opens, held until
    // verification closes it. Tests check the counted floor against the
    // whole read's.
    #[cfg(test)]
    {
        let counted = counts.floor().map(|(f, t)| (f, t.to_vec()));
        assert_eq!(counted, floor_of(&content, &kv, n), "the floor counted and the floor of the whole read differ");
    }
    let floor = match budget.charge_size("the engine's floor (caches, key index, recovery)", counts.floor().and_then(|(f, t)| floor_bytes(&f, t))) {
        Ok(c) => c,
        Err(refused) => {
            super::trace::refused(&refused);
            return Ok(Converted::OutOfBudget(refused));
        }
    };
    let inboxes = crate::shard::inbox_bytes(WRITES_IN_FLIGHT).and_then(|b| b.checked_mul(n as u64));
    let inboxes = match budget.charge_size("the destination's inboxes", inboxes) {
        Ok(c) => c,
        Err(refused) => {
            super::trace::refused(&refused);
            return Ok(Converted::OutOfBudget(refused));
        }
    };
    let mut written = super::trace::phase("write", Some(&governor));
    if let Err(e) = write(locks, dest, n, &content, &kv, budget, writer, prefixed).await {
        return match e.get_ref().and_then(|inner| inner.downcast_ref::<Refusal>()) {
            Some(refused) => {
                written.refused();
                super::trace::refused(refused);
                Ok(Converted::OutOfBudget(refused.clone()))
            }
            None => Err(e),
        };
    }
    written.ok();
    drop(written);
    // The verification admits the destination's key index from its files:
    // the floor keeps what is not that.
    let mut floor = floor;
    if let Some(rest) = counts.floor().and_then(|(f, _)| floor_bytes(&f, &[])) {
        let _shrink_cannot_refuse = floor.resize(rest.min(floor.bytes()));
    }
    let mut verified = super::trace::phase("verify", Some(&governor));
    let wrong = match verify(dest, n, &content, &kv, budget).await {
        Ok(wrong) => wrong,
        Err(e) => {
            return match e.get_ref().and_then(|inner| inner.downcast_ref::<Refusal>()) {
                Some(refused) => {
                    verified.refused();
                    super::trace::refused(refused);
                    Ok(Converted::OutOfBudget(refused.clone()))
                }
                None => Err(e),
            };
        }
    };
    verified.add("wrong", wrong.total());
    verified.ok();
    drop(verified);
    drop((floor, inboxes));
    if !wrong.is_empty() {
        return Ok(Converted::Incomplete(wrong.into_report().into_not_decided()));
    }
    Ok(Converted::Verified(Carried {
        indexes: content.indexes.len(),
        rows: content.indexes.values().map(|ix| ix.rows.len()).sum(),
        payloads: content.payloads.len(),
        kv: kv.len(),
        reserved_kv: kv.keys().filter(|k| crate::shard::is_reserved_key(k)).count(),
        routed: content.routed.clone(),
        prefixed: (prefixed, declared),
        current: content
            .indexes
            .iter()
            .filter(|(_, ix)| ix.generation != 0)
            .map(|(name, ix)| CurrentCarried {
                name: name.clone(),
                generation: ix.generation,
                rows: ix.rows.len(),
                tombstones: ix.tombstones.len(),
            })
            .collect(),
    }))
}

#[cfg(test)]
#[path = "copy_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "routed_tests.rs"]
mod routed_tests;

#[cfg(test)]
#[path = "batch_tests.rs"]
mod batch_tests;

#[cfg(test)]
#[path = "tenant_tests.rs"]
mod tenant_tests;

#[cfg(test)]
#[path = "keyspace_tests.rs"]
mod keyspace_tests;

#[cfg(test)]
#[path = "classify_tests.rs"]
mod classify_tests;

#[cfg(test)]
#[path = "mixed_tests.rs"]
mod mixed_tests;

#[cfg(test)]
#[path = "floor_tests.rs"]
mod floor_tests;

#[cfg(test)]
#[path = "verify_source_tests.rs"]
mod verify_source_tests;

#[cfg(test)]
#[path = "link_bridge_tests.rs"]
mod link_bridge_tests;

#[cfg(test)]
#[path = "cc2_bridge_tests.rs"]
mod cc2_bridge_tests;

#[cfg(test)]
#[path = "cc2_routed_bridge_tests.rs"]
mod cc2_routed_bridge_tests;

#[cfg(test)]
#[path = "verifier_bridge_tests.rs"]
mod verifier_bridge_tests;

#[cfg(test)]
#[path = "verify_fault_tests.rs"]
mod verify_fault_tests;
