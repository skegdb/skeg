// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Offline inspection of a COPY of a store, with the server stopped: per
//! shard and index the layer counts, the residues on disk, a digest of the
//! logical content (id, version, vector, payload blob and the fields the
//! filters see) and the match sets of given filters.
//!
//! Test-only. It opens through the read-only paths and must leave every file
//! and directory exactly as it found them, a failed inspection included; any
//! unreadable payload, incoherent version or corrupt file fails the whole
//! inspection instead of turning into an absence. The read-only open does not
//! make a live store a snapshot: the caller hands it a copy.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use skeg_vector::{DiskVamanaIndex, QuantKind};

use super::inspect_kernels::{FieldValue, encode_row};
use super::registry::RegistryEntry;
use super::{
    BlobScope, SCRATCH, VectorBackend, Vindex, ensure_payload_loaded, read_registry,
    tenant_of_scoped_index,
};
use crate::payload::{PayloadIndex, Value, parse_fields, parse_filter};

/// Version of the digest's encoding: bumped by any change to what
/// [`encode_record`] writes or to the header.
pub(crate) const DIGEST_FORMAT: u32 = 1;
const DIGEST_HEADER: &[u8] = b"SKEG-INSPECT-DIGEST\0";
const STAGING_KINDS: [&str; 4] = ["consolidating", "flushing", "merging", "patching"];

/// One current row of an index, as a reader of the store sees it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Record {
    pub id: u64,
    pub version: u64,
    pub vector: Vec<f32>,
    /// The stored blob, `None` when the row has none. The grammar has no null:
    /// a field is present with a value, or missing.
    pub blob: Option<Vec<u8>>,
    /// The fields the filters see: the blob's parse as a set. Empty for no
    /// blob and for a blob no filter can read, which the filters (and `NOT`)
    /// treat alike; `blob` keeps them apart.
    pub fields: BTreeSet<(String, Value)>,
}

#[derive(Debug)]
pub(crate) struct IndexReport {
    pub name: String,
    pub base_rows: usize,
    /// Rows in the delta after the WAL replay. A flush in flight is not
    /// persisted: its rows reopen in the delta, so there is no flushing count.
    pub delta_rows: usize,
    pub run_count: usize,
    pub run_rows: usize,
    pub tombstones: usize,
    pub live: usize,
    pub ivf: String,
    /// Staging directories and runs without their marker: left by a job that
    /// did not finish. On disk only; not evidence of a job running.
    pub residues: Vec<String>,
}

#[derive(Debug)]
pub(crate) struct ShardReport {
    pub shard: usize,
    pub indexes: Vec<IndexReport>,
    pub residues: Vec<String>,
    /// The shard's value log, every segment read from its first byte. Only
    /// `Intact` gets this far; it says the bytes read cleanly, not that no
    /// confirmed record was lost.
    pub store: skeg_core::verify::Structure,
    pub snapshot: String,
}

#[derive(Debug)]
pub(crate) struct MatchSet {
    pub count: usize,
    pub ids_sha256: String,
    pub ids: Option<Vec<u64>>,
}

/// How the served payload path was opened: with its on-disk cache allowed
/// (the warm-up), or rebuilt from the value log (a filtered search).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Served {
    Cache,
    NoCache,
}

#[derive(Debug)]
pub(crate) struct ServedRun {
    /// Per shard: did the load take `payload.idx` (false: rebuilt).
    pub cache_used: Vec<bool>,
    /// Per filter, the ids the served payload index answers, sorted.
    pub matches: BTreeMap<String, Vec<u64>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Outcome {
    Passed,
    Failed(String),
    NotRun(String),
}

#[derive(Debug)]
pub(crate) struct Check {
    pub name: String,
    pub outcome: Outcome,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct IdDiff {
    pub only_reference: Vec<u64>,
    pub only_served: Vec<u64>,
}

/// Two sorted id sets, compared id by id: equal counts are not equal sets.
pub(crate) fn compare_ids(reference: &[u64], served: &[u64]) -> Result<(), IdDiff> {
    let (r, s): (BTreeSet<u64>, BTreeSet<u64>) = (
        reference.iter().copied().collect(),
        served.iter().copied().collect(),
    );
    let d = IdDiff {
        only_reference: r.difference(&s).copied().collect(),
        only_served: s.difference(&r).copied().collect(),
    };
    if d.only_reference.is_empty() && d.only_served.is_empty() {
        Ok(())
    } else {
        Err(d)
    }
}

/// The served sets against the reference, filter by filter, id by id; a
/// filter the served run did not answer is a failure too.
pub(crate) fn served_check(
    cond: Served,
    reference: &BTreeMap<String, Vec<u64>>,
    run: &ServedRun,
) -> Check {
    let failed: Vec<String> = reference
        .iter()
        .filter_map(|(f, ids)| match run.matches.get(f) {
            None => Some(format!("{f}: not served")),
            Some(got) => compare_ids(ids, got).err().map(|d| format!("{f}: {d:?}")),
        })
        .collect();
    Check {
        name: format!("served matches: {cond:?}"),
        outcome: if failed.is_empty() {
            Outcome::Passed
        } else {
            Outcome::Failed(failed.join("; "))
        },
    }
}

#[derive(Debug)]
pub(crate) struct Report {
    pub format: u32,
    pub shards: Vec<ShardReport>,
    /// Over every index by name, every row by id: [`DIGEST_HEADER`],
    /// [`DIGEST_FORMAT`], then per index its name and rows.
    pub digest: String,
    /// Reference matches: evaluated on a payload index built here from the
    /// blobs, independent of the server's payload path.
    pub matches: BTreeMap<String, MatchSet>,
    /// The same filters through the server's own payload path.
    pub served: BTreeMap<Served, ServedRun>,
    pub checks: Vec<Check>,
    pub records: Option<Vec<Record>>,
}

#[derive(Debug)]
#[allow(dead_code)] // the fields are read through `Debug`: the failed check's detail in the JSON report
pub(crate) enum InspectError {
    Io {
        path: PathBuf,
        error: String,
    },
    Layout(String),
    /// The shards' catalogues do not describe one store.
    Catalog(String),
    /// A value log that does not read cleanly to its end.
    Store {
        shard: usize,
        structure: skeg_core::verify::Structure,
        detail: String,
    },
    Engine {
        shard: usize,
        index: String,
        error: String,
    },
    Payload {
        shard: usize,
        id: Option<u64>,
        error: String,
    },
    Duplicate {
        id: u64,
        shards: (usize, usize),
    },
    Version {
        shard: usize,
        id: u64,
        error: String,
    },
    Filter {
        filter: String,
        error: String,
    },
}

fn io_err(path: &Path) -> impl FnOnce(io::Error) -> InspectError + '_ {
    move |e| InspectError::Io {
        path: path.to_path_buf(),
        error: e.to_string(),
    }
}

/// A row's bytes in the digest, through the one encoding
/// (`inspect_kernels::encode_row`) its proof is about.
pub(crate) fn encode_record(r: &Record) -> Vec<u8> {
    let fields: Vec<(&str, FieldValue<'_>)> = r
        .fields
        .iter()
        .map(|(k, v)| {
            let v = match v {
                Value::Int(n) => FieldValue::Int(*n),
                Value::Keyword(s) => FieldValue::Keyword(s),
            };
            (k.as_str(), v)
        })
        .collect();
    let mut out = Vec::with_capacity(24 + r.vector.len() * 4);
    encode_row(
        &mut out,
        r.id,
        r.version,
        &r.vector,
        r.blob.as_deref(),
        &fields,
    );
    out
}

/// One entry of a manifest: type, size, permissions, modification time and,
/// for a file, the SHA-256 of its bytes. Access times are left out: reading
/// is allowed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Node {
    Dir {
        mode: u32,
        mtime_ns: i128,
    },
    File {
        len: u64,
        mode: u32,
        mtime_ns: i128,
        sha256: [u8; 32],
    },
    Symlink {
        target: PathBuf,
    },
    Other {
        mode: u32,
    },
}

/// Every entry under `root` and `root` itself (the empty path): files hashed
/// through a bounded buffer, never read whole.
pub(crate) fn tree_manifest(root: &Path) -> io::Result<BTreeMap<PathBuf, Node>> {
    use std::io::Read;
    use std::os::unix::fs::MetadataExt;
    fn sha256_of(p: &Path) -> io::Result<[u8; 32]> {
        let mut f = std::fs::File::open(p)?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                return Ok(h.finalize().into());
            }
            h.update(&buf[..n]);
        }
    }
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Node>) -> io::Result<()> {
        for e in std::fs::read_dir(dir)? {
            let p = e?.path();
            let m = std::fs::symlink_metadata(&p)?;
            let mtime_ns = i128::from(m.mtime()) * 1_000_000_000 + i128::from(m.mtime_nsec());
            let rel = p.strip_prefix(root).expect("under root").to_path_buf();
            let node = if m.file_type().is_symlink() {
                Node::Symlink {
                    target: std::fs::read_link(&p)?,
                }
            } else if m.is_dir() {
                walk(root, &p, out)?;
                Node::Dir {
                    mode: m.mode(),
                    mtime_ns,
                }
            } else if m.is_file() {
                Node::File {
                    len: m.len(),
                    mode: m.mode(),
                    mtime_ns,
                    sha256: sha256_of(&p)?,
                }
            } else {
                Node::Other { mode: m.mode() }
            };
            out.insert(rel, node);
        }
        Ok(())
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out)?;
    let m = std::fs::symlink_metadata(root)?;
    let mtime_ns = i128::from(m.mtime()) * 1_000_000_000 + i128::from(m.mtime_nsec());
    out.insert(
        PathBuf::new(),
        Node::Dir {
            mode: m.mode(),
            mtime_ns,
        },
    );
    Ok(out)
}

/// The rows of one index across shards, by id: `(id, version, shard)`,
/// through the one merge (`inspect_kernels::merge_ids`) its proof is about.
pub(crate) fn merge_ids(
    per_shard: Vec<Vec<(u64, u64)>>,
) -> Result<Vec<(u64, u64, usize)>, InspectError> {
    super::inspect_kernels::merge_ids(per_shard)
        .map_err(|(id, a, b)| InspectError::Duplicate { id, shards: (a, b) })
}

fn residues_of_index(vdir: &Path) -> Result<Vec<String>, InspectError> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(vdir).map_err(io_err(vdir))? {
        let e = e.map_err(io_err(vdir))?;
        let name = e.file_name().to_string_lossy().into_owned();
        if !e.path().is_dir() {
            continue;
        }
        if let Some((kind, hex)) = name.split_once('-')
            && STAGING_KINDS.contains(&kind)
            && hex.len() == 16
            && hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            out.push(name);
        } else if name
            .strip_prefix("run-")
            .is_some_and(|n| n.parse::<u64>().is_ok())
            && !e.path().join("run.ok").exists()
        {
            out.push(format!("{name} (no run.ok)"));
        }
    }
    out.sort();
    Ok(out)
}

/// The shards' catalogues, checked against each other and against the index
/// directories before anything is opened: every shard has one where it holds
/// an index directory, lists every such directory, and every index is on
/// every shard with one generation, one tier and one dimension.
fn check_catalogues(base: &Path, n_shards: usize) -> Result<Vec<Vec<RegistryEntry>>, InspectError> {
    let mut per_shard = Vec::with_capacity(n_shards);
    for shard in 0..n_shards {
        let dir = base.join(format!("shard-{shard}"));
        let mut dirs = BTreeSet::new();
        for e in std::fs::read_dir(&dir).map_err(io_err(&dir))? {
            let e = e.map_err(io_err(&dir))?;
            if let Some(name) = e.file_name().to_string_lossy().strip_prefix("vindex-") {
                dirs.insert(name.to_owned());
            }
        }
        // A missing catalogue reads as an empty one, which leaves every index
        // directory of the shard unlisted: refused just below.
        let entries = read_registry(&dir).map_err(io_err(&dir))?;
        let listed: BTreeSet<String> = entries.iter().map(|e| e.name.clone()).collect();
        if let Some(name) = dirs.difference(&listed).next() {
            return Err(InspectError::Catalog(format!(
                "shard {shard}: vindex-{name} is not in its catalogue"
            )));
        }
        per_shard.push(entries);
    }
    let names: BTreeSet<&str> = per_shard
        .iter()
        .flatten()
        .map(|e| e.name.as_str())
        .collect();
    for name in names {
        let mut first: Option<&RegistryEntry> = None;
        for (shard, entries) in per_shard.iter().enumerate() {
            let Some(e) = entries.iter().find(|e| e.name == name) else {
                return Err(InspectError::Catalog(format!(
                    "index '{name}' is missing from shard {shard}"
                )));
            };
            match first {
                None => first = Some(e),
                Some(f) if f.generation != e.generation => {
                    return Err(InspectError::Catalog(format!(
                        "index '{name}': shard {shard} holds another generation"
                    )));
                }
                Some(f) if (f.kind, f.dim) != (e.kind, e.dim) => {
                    return Err(InspectError::Catalog(format!(
                        "index '{name}': shard {shard} holds another tier or dimension"
                    )));
                }
                Some(_) => {}
            }
        }
    }
    Ok(per_shard)
}

struct OpenIndex {
    shard: usize,
    tenant: u128,
    generation: crate::shard::IndexGeneration,
    kind: u8,
    tier: QuantKind,
    contract: Option<skeg_vector::contract::IndexContract>,
    vdir: PathBuf,
    idx: DiskVamanaIndex,
}

/// The filters through the server's payload path: each shard's index
/// reopened read-only, loaded by `ensure_payload_loaded` as a warm-up
/// (`allow_cache`) or a filtered search would, and asked.
async fn served_matches(
    by_name: &BTreeMap<String, Vec<OpenIndex>>,
    vlogs: &[skeg_core::VLog],
    filters: &[&str],
    parsed: &[crate::payload::Filter],
    allow_cache: bool,
) -> Result<ServedRun, InspectError> {
    let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
    let mut run = ServedRun {
        cache_used: vec![false; vlogs.len()],
        matches: BTreeMap::new(),
    };
    for (name, opened) in by_name {
        for o in opened {
            let idx = super::recovery::open_disk(
                &o.vdir,
                o.contract.as_ref(),
                o.tier,
                false,
                false,
                true,
            )
            .map_err(|e| InspectError::Engine {
                shard: o.shard,
                index: name.clone(),
                error: e.to_string(),
            })?;
            let entry = std::sync::Arc::new(super::index_lock::IndexLock::new(
                name,
                Vindex::recovered(
                    name,
                    VectorBackend::Disk(Box::new(idx)),
                    o.kind,
                    o.generation,
                    std::sync::Arc::clone(&governor),
                ),
            ));
            let rebuilt = ensure_payload_loaded(
                &vlogs[o.shard],
                &o.vdir,
                &entry,
                o.tenant,
                name,
                allow_cache,
                &governor,
            )
            .await
            .map_err(|error| InspectError::Payload {
                shard: o.shard,
                id: None,
                error,
            })?;
            run.cache_used[o.shard] = !rebuilt;
            let guard = entry.read();
            for (f, p) in filters.iter().zip(parsed) {
                run.matches
                    .entry((*f).to_owned())
                    .or_default()
                    .extend(p.evaluate(&guard.payload));
            }
        }
    }
    for ids in run.matches.values_mut() {
        ids.sort_unstable();
        ids.dedup();
    }
    Ok(run)
}

/// Inspect the copy at `base`. `filters` are evaluated against the one index
/// the store holds; `keep_records` returns every row (tests; a corpus would
/// not fit).
pub(crate) async fn inspect_copy(
    base: &Path,
    filters: &[&str],
    keep_records: bool,
) -> Result<Report, InspectError> {
    let layout = crate::layout_manifest::LayoutManifest::open_or_migrate(
        base,
        crate::layout_manifest::OpenMode::ReadOnly,
    )
    .map_err(|e| InspectError::Layout(e.to_string()))?;
    let n_shards = layout.shard_count().get();
    let pending = crate::catalog_intent::pending(base).map_err(io_err(base))?;
    if !pending.is_empty() {
        return Err(InspectError::Layout(format!(
            "unfinished catalogue operations: {pending:?}"
        )));
    }
    let parsed = filters
        .iter()
        .map(|f| {
            parse_filter(f).map_err(|error| InspectError::Filter {
                filter: (*f).to_owned(),
                error,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let catalogues = check_catalogues(base, n_shards)?;
    let mut shards = Vec::with_capacity(n_shards);
    let mut vlogs = Vec::with_capacity(n_shards);
    let mut by_name: BTreeMap<String, Vec<OpenIndex>> = BTreeMap::new();
    for (shard, catalogue) in catalogues.into_iter().enumerate() {
        let dir = base.join(format!("shard-{shard}"));
        let verified = skeg_core::verify::verify_store(&dir).map_err(io_err(&dir))?;
        if verified.structure != skeg_core::verify::Structure::Intact {
            let findings: Vec<_> = verified
                .segments
                .iter()
                .filter_map(|s| s.finding.clone().map(|f| (s.id, f)))
                .collect();
            return Err(InspectError::Store {
                shard,
                structure: verified.structure,
                detail: format!("{findings:?} snapshot {:?}", verified.snapshot),
            });
        }
        let vlog =
            skeg_core::VLog::open_read_only_with_shared_disk(&dir, skeg_core::new_shared_disk())
                .await
                .map_err(|e| InspectError::Payload {
                    shard,
                    id: None,
                    error: e.to_string(),
                })?;
        vlogs.push(vlog);
        let mut report = ShardReport {
            shard,
            indexes: Vec::new(),
            residues: Vec::new(),
            store: verified.structure,
            snapshot: format!("{:?}", verified.snapshot),
        };
        if dir.join(SCRATCH).exists() {
            report.residues.push(SCRATCH.to_owned());
        }
        for entry in catalogue {
            let Some(tier) = entry.kind.and_then(QuantKind::from_wire) else {
                return Err(InspectError::Layout(format!(
                    "shard {shard}: '{}' has no readable tier",
                    entry.name
                )));
            };
            let vdir = dir.join(format!("vindex-{}", entry.name));
            let idx = super::recovery::open_disk(
                &vdir,
                entry.contract.as_ref(),
                tier,
                false,
                false,
                true,
            )
            .map_err(|e| InspectError::Engine {
                shard,
                index: entry.name.clone(),
                error: e.to_string(),
            })?;
            if idx.dim() != entry.dim {
                return Err(InspectError::Catalog(format!(
                    "shard {shard}: '{}' is catalogued at dimension {} and stored at {}",
                    entry.name,
                    entry.dim,
                    idx.dim()
                )));
            }
            report.indexes.push(IndexReport {
                name: entry.name.clone(),
                base_rows: idx.main_len(),
                delta_rows: idx.delta_len(),
                run_count: idx.run_count(),
                run_rows: idx.run_rows(),
                tombstones: idx.tombstone_count(),
                live: idx.len(),
                ivf: format!("{:?}", idx.ivf_sidecar_verdict()),
                residues: residues_of_index(&vdir)?,
            });
            by_name
                .entry(entry.name.clone())
                .or_default()
                .push(OpenIndex {
                    shard,
                    tenant: tenant_of_scoped_index(&entry.name),
                    generation: entry.generation,
                    kind: entry.kind.expect("a readable tier was required above"),
                    tier,
                    contract: entry.contract,
                    vdir: vdir.clone(),
                    idx,
                });
        }
        shards.push(report);
    }
    if !parsed.is_empty() && by_name.len() != 1 {
        return Err(InspectError::Layout(format!(
            "filters need exactly one index, the store has {}",
            by_name.len()
        )));
    }

    let mut hasher = Sha256::new();
    hasher.update(DIGEST_HEADER);
    hasher.update(DIGEST_FORMAT.to_le_bytes());
    let mut records = keep_records.then(Vec::new);
    let mut payload = PayloadIndex::default();
    for (name, opened) in &by_name {
        let mut per_shard = vec![Vec::new(); n_shards];
        for o in opened {
            per_shard[o.shard] = o
                .idx
                .live_ids_with_versions()
                .into_iter()
                .map(|(id, v)| (id, v.get()))
                .collect();
        }
        let rows = merge_ids(per_shard)?;
        hasher.update((name.len() as u32).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update((rows.len() as u64).to_le_bytes());
        let of_shard: BTreeMap<usize, &OpenIndex> = opened.iter().map(|o| (o.shard, o)).collect();
        for (id, version, shard) in rows {
            let o = of_shard[&shard];
            let reported = o.idx.version_of(id).get();
            if reported != version {
                return Err(InspectError::Version {
                    shard,
                    id,
                    error: format!("listed at {version}, reported at {reported}"),
                });
            }
            let vector = o
                .idx
                .get(id)
                .map_err(|e| InspectError::Engine {
                    shard,
                    index: name.clone(),
                    error: format!("row {id}: {e}"),
                })?
                .ok_or_else(|| InspectError::Version {
                    shard,
                    id,
                    error: "listed live, no current copy".to_owned(),
                })?;
            let scope = BlobScope {
                tenant: o.tenant,
                generation: o.generation,
                name,
            };
            let mut blob = None;
            for key in std::iter::once(scope.key(id, version)).chain(scope.legacy_key(id)) {
                match vlogs[shard].get_uncached(&key).await {
                    Ok(Some(b)) => {
                        blob = Some(b.to_vec());
                        break;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        return Err(InspectError::Payload {
                            shard,
                            id: Some(id),
                            error: e.to_string(),
                        });
                    }
                }
            }
            let fields: BTreeSet<(String, Value)> = blob
                .as_deref()
                .map(parse_fields)
                .unwrap_or_default()
                .into_iter()
                .collect();
            let record = Record {
                id,
                version,
                vector,
                blob,
                fields,
            };
            hasher.update(encode_record(&record));
            if !parsed.is_empty() {
                payload.upsert(id, record.fields.iter().cloned().collect());
            }
            if let Some(r) = records.as_mut() {
                r.push(record);
            }
        }
    }
    let reference: BTreeMap<String, Vec<u64>> = filters
        .iter()
        .zip(&parsed)
        .map(|(f, p)| ((*f).to_owned(), p.evaluate(&payload)))
        .collect();
    let mut served = BTreeMap::new();
    let mut checks = Vec::new();
    if parsed.is_empty() {
        checks.push(Check {
            name: "served matches".to_owned(),
            outcome: Outcome::NotRun("no filters given".to_owned()),
        });
    } else {
        for (cond, allow_cache) in [(Served::Cache, true), (Served::NoCache, false)] {
            let run = served_matches(&by_name, &vlogs, filters, &parsed, allow_cache).await?;
            checks.push(served_check(cond, &reference, &run));
            served.insert(cond, run);
        }
    }
    let matches = reference
        .into_iter()
        .map(|(f, ids)| {
            let mut h = Sha256::new();
            for id in &ids {
                h.update(id.to_le_bytes());
            }
            (
                f,
                MatchSet {
                    count: ids.len(),
                    ids_sha256: hex(&h.finalize()),
                    ids: keep_records.then_some(ids),
                },
            )
        })
        .collect();
    Ok(Report {
        format: DIGEST_FORMAT,
        shards,
        digest: hex(&hasher.finalize()),
        matches,
        served,
        checks,
        records,
    })
}

type Manifest = BTreeMap<PathBuf, Node>;

/// The copy before and after: passed only when both manifests were taken and
/// are equal; the paths that differ otherwise.
pub(crate) fn files_check(before: &io::Result<Manifest>, after: &io::Result<Manifest>) -> Outcome {
    match (before, after) {
        (Ok(b), Ok(a)) if b == a => Outcome::Passed,
        (Ok(b), Ok(a)) => {
            let changed: Vec<String> = b
                .keys()
                .chain(a.keys())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .filter(|k| b.get(*k) != a.get(*k))
                .take(20)
                .map(|k| k.display().to_string())
                .collect();
            Outcome::Failed(format!("changed: {changed:?}"))
        }
        (Err(e), _) | (_, Err(e)) => Outcome::Failed(format!("manifest not taken: {e}")),
    }
}

fn outcome_json(o: &Outcome) -> (&'static str, String) {
    match o {
        Outcome::Passed => ("passed", String::new()),
        Outcome::Failed(d) => ("failed", d.clone()),
        Outcome::NotRun(d) => ("not_run", d.clone()),
    }
}

/// The whole inspection of the copy at `base` as one JSON document: the
/// manifest taken before and after, the report, and every check with its
/// outcome - passed, failed, or not run and why. A refused inspection is a
/// failed check here, not a missing report.
pub(crate) async fn inspect_to_json(base: &Path, filters: &[&str]) -> serde_json::Value {
    use serde_json::json;
    let before = tree_manifest(base);
    let result = inspect_copy(base, filters, false).await;
    let after = tree_manifest(base);
    let files = files_check(&before, &after);
    let mut checks = vec![Check {
        name: "files unchanged".to_owned(),
        outcome: files,
    }];
    let body = match result {
        Ok(r) => {
            checks.push(Check {
                name: "inspection".to_owned(),
                outcome: Outcome::Passed,
            });
            checks.extend(r.checks);
            let set = |count: usize, ids: &[u64]| {
                let mut h = Sha256::new();
                for id in ids {
                    h.update(id.to_le_bytes());
                }
                json!({ "count": count, "ids_sha256": hex(&h.finalize()) })
            };
            json!({
                "digest": r.digest,
                "shards": r.shards.iter().map(|s| json!({
                    "shard": s.shard,
                    "store": format!("{:?}", s.store),
                    "snapshot": s.snapshot,
                    "residues": s.residues,
                    "indexes": s.indexes.iter().map(|i| json!({
                        "name": i.name, "base_rows": i.base_rows, "delta_rows": i.delta_rows,
                        "run_count": i.run_count, "run_rows": i.run_rows, "tombstones": i.tombstones,
                        "live": i.live, "ivf": i.ivf, "residues": i.residues,
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
                "matches": r.matches.iter().map(|(f, m)| (f.clone(), json!({ "count": m.count, "ids_sha256": m.ids_sha256 }))).collect::<serde_json::Map<_, _>>(),
                "served": r.served.iter().map(|(c, run)| (format!("{c:?}"), json!({
                    "cache_used": run.cache_used,
                    "matches": run.matches.iter().map(|(f, ids)| (f.clone(), set(ids.len(), ids))).collect::<serde_json::Map<_, _>>(),
                }))).collect::<serde_json::Map<_, _>>(),
            })
        }
        Err(e) => {
            checks.push(Check {
                name: "inspection".to_owned(),
                outcome: Outcome::Failed(format!("{e:?}")),
            });
            checks.push(Check {
                name: "served matches".to_owned(),
                outcome: Outcome::NotRun("the inspection failed".to_owned()),
            });
            json!({})
        }
    };
    let mut doc = json!({
        "format": DIGEST_FORMAT,
        "completeness": {
            "certified": false,
            "reason": "no boundary was declared: nothing on disk bounds the log, only a boundary given from outside the store can",
        },
        "checks": checks.iter().map(|c| {
            let (outcome, detail) = outcome_json(&c.outcome);
            json!({ "name": c.name, "outcome": outcome, "detail": detail })
        }).collect::<Vec<_>>(),
    });
    if let (Some(d), serde_json::Value::Object(b)) = (doc.as_object_mut(), body) {
        d.extend(b);
    }
    doc
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;

    use bytes::Bytes;
    use tempfile::TempDir;

    use super::{
        DIGEST_FORMAT, InspectError, Outcome, Record, Served, encode_record, inspect_copy,
        tree_manifest,
    };
    use crate::payload::Value;
    use crate::shard::ShardSet;

    const DIM: usize = 4;
    const SHARDS: usize = 2;

    /// What the test wrote, spelled out here and nowhere else: the expected
    /// side of every comparison, independent of the read path under test.
    #[derive(Clone, Debug, PartialEq)]
    struct Want {
        version: Option<u64>,
        vector: Vec<f32>,
        blob: Option<&'static [u8]>,
    }

    fn vector(id: u64, salt: f32) -> Vec<f32> {
        vec![id as f32 + salt, 1.0, 0.5, -(id as f32)]
    }

    fn blob_a(id: u64, variant: bool) -> Option<&'static [u8]> {
        if variant && id == 1 {
            return Some(b"g=9 tag=a");
        }
        match id % 4 {
            0 => None,
            1 => Some(b"g=1 tag=a"),
            2 => Some(b"g=2 tag=b n=5"),
            _ => Some(b"free text without fields"),
        }
    }

    async fn put(
        s: &ShardSet,
        id: u64,
        v: Vec<f32>,
        blob: Option<&'static [u8]>,
        want: &mut BTreeMap<u64, Want>,
    ) {
        s.vset("idx", id, v.clone(), 0, None, blob.map(Bytes::from_static))
            .await
            .unwrap();
        want.insert(
            id,
            Want {
                version: None,
                vector: v,
                blob,
            },
        );
    }

    /// Phase A folded into the base; phase B flushed into runs; phase C in
    /// the delta, with overwrites of a base row and of a run row and deletes
    /// of one of each. `fold_all` consolidates at the end.
    async fn build(dir: &Path, fold_all: bool) -> BTreeMap<u64, Want> {
        build_variant(dir, fold_all, false).await
    }

    /// `variant`: row 1 carries `g=9` instead of `g=1`, same history.
    async fn build_variant(dir: &Path, fold_all: bool, variant: bool) -> BTreeMap<u64, Want> {
        let mut want = BTreeMap::new();
        let s = ShardSet::open(dir, SHARDS).unwrap();
        s.vindex_create("idx", DIM as u32, 1, 1).await.unwrap();
        for id in 1..=12 {
            put(&s, id, vector(id, 0.0), blob_a(id, variant), &mut want).await;
        }
        s.vindex_consolidate("idx").await.unwrap();
        for id in 20..=25 {
            let blob: &'static [u8] = Box::leak(format!("g=3 n={id}").into_boxed_str()).as_bytes();
            put(&s, id, vector(id, 0.0), Some(blob), &mut want).await;
        }
        s.vindex_flush_scoped("idx").await.unwrap();
        for id in 30..=33 {
            put(&s, id, vector(id, 0.0), Some(b"g=1 n=7"), &mut want).await;
        }
        put(&s, 5, vector(5, 0.25), Some(b"g=2 tag=a tag=c"), &mut want).await;
        put(&s, 21, vector(21, 0.25), Some(b"g=4"), &mut want).await;
        for id in [2, 22] {
            assert!(s.vdel("idx", id, 0).await.unwrap());
            want.remove(&id);
        }
        if fold_all {
            s.vindex_consolidate("idx").await.unwrap();
        }
        // What the periodic tick leaves: the log snapshot and each index's
        // payload cache, which the warm-up then reads.
        s.write_snapshot_and_payload_indexes().await;
        s.shutdown().await.unwrap();
        want
    }

    fn copy(src: &Path) -> TempDir {
        let dst = TempDir::new().unwrap();
        let ok = std::process::Command::new("cp")
            .arg("-R")
            .arg(format!("{}/.", src.display()))
            .arg(dst.path())
            .status()
            .unwrap();
        assert!(ok.success());
        dst
    }

    fn fields(blob: Option<&[u8]>) -> BTreeSet<(String, Value)> {
        blob.map(crate::payload::parse_fields)
            .unwrap_or_default()
            .into_iter()
            .collect()
    }

    const FILTERS: [&str; 5] = [
        "g = 1",
        "tag EXISTS",
        "NOT g = 1",
        "n >= 7",
        "tag = a AND g = 2",
    ];

    /// The match sets, written out by hand from the payloads above.
    fn want_matches() -> BTreeMap<&'static str, Vec<u64>> {
        BTreeMap::from([
            ("g = 1", vec![1, 9, 30, 31, 32, 33]),
            ("tag EXISTS", vec![1, 5, 6, 9, 10]),
            // `NOT` complements against the ids that have a field: rows
            // without a payload, or with one no filter can read, never match.
            ("NOT g = 1", vec![5, 6, 10, 20, 21, 23, 24, 25]),
            // 21 was overwritten with a payload that has no `n`.
            ("n >= 7", vec![20, 23, 24, 25, 30, 31, 32, 33]),
            ("tag = a AND g = 2", vec![5]),
        ])
    }

    #[tokio::test]
    async fn the_content_and_the_matches_are_what_was_written() {
        let src = TempDir::new().unwrap();
        let want = build(src.path(), false).await;
        let c = copy(src.path());
        let report = inspect_copy(c.path(), &FILTERS, true).await.unwrap();
        let got: BTreeMap<u64, &Record> = report
            .records
            .as_ref()
            .unwrap()
            .iter()
            .map(|r| (r.id, r))
            .collect();
        assert_eq!(
            got.keys().copied().collect::<Vec<_>>(),
            want.keys().copied().collect::<Vec<_>>()
        );
        for (id, w) in &want {
            let r = got[id];
            assert_eq!(r.vector, w.vector, "id {id}");
            assert_eq!(r.blob.as_deref(), w.blob, "id {id}");
            assert_eq!(r.fields, fields(w.blob), "id {id}");
            assert!(r.version > 0, "id {id} has no version");
        }
        // Overwritten ids carry a newer version than an id written once.
        assert!(got[&5].version > got[&1].version && got[&21].version > got[&20].version);
        for (filter, ids) in want_matches() {
            assert_eq!(
                report.matches[filter].ids.as_deref(),
                Some(&ids[..]),
                "{filter}"
            );
            assert_eq!(report.matches[filter].count, ids.len(), "{filter}");
        }
    }

    fn payload_caches(dir: &Path) -> Vec<std::path::PathBuf> {
        (0..SHARDS)
            .map(|i| {
                dir.join(format!("shard-{i}"))
                    .join("vindex-idx")
                    .join("payload.idx")
            })
            .filter(|p| p.exists())
            .collect()
    }

    #[tokio::test]
    async fn the_served_payload_path_matches_the_reference_with_and_without_its_cache() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let c = copy(src.path());
        assert!(
            !payload_caches(c.path()).is_empty(),
            "fixture: a payload cache on disk"
        );
        let r = inspect_copy(c.path(), &FILTERS, true).await.unwrap();
        for served in [Served::Cache, Served::NoCache] {
            let run = &r.served[&served];
            for f in FILTERS {
                assert_eq!(
                    Some(&run.matches[f]),
                    r.matches[f].ids.as_ref(),
                    "{served:?} {f}"
                );
            }
        }
        assert!(
            r.served[&Served::Cache].cache_used.iter().any(|&u| u),
            "the warm path never took the cache"
        );
        assert!(r.served[&Served::NoCache].cache_used.iter().all(|&u| !u));
        assert!(
            r.checks.iter().all(|c| c.outcome == Outcome::Passed),
            "{:?}",
            r.checks
        );
    }

    #[tokio::test]
    async fn a_refused_payload_cache_falls_back_and_still_serves_the_reference() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let c = copy(src.path());
        let caches = payload_caches(c.path());
        assert!(!caches.is_empty(), "fixture: a payload cache to refuse");
        for p in caches {
            let len = std::fs::metadata(&p).unwrap().len() as usize;
            std::fs::write(&p, vec![0x5Au8; len]).unwrap();
        }
        let r = inspect_copy(c.path(), &FILTERS, true).await.unwrap();
        assert!(
            r.served[&Served::Cache].cache_used.iter().all(|&u| !u),
            "a corrupt cache was taken"
        );
        for f in FILTERS {
            assert_eq!(
                Some(&r.served[&Served::Cache].matches[f]),
                r.matches[f].ids.as_ref(),
                "{f}"
            );
        }
    }

    #[tokio::test]
    async fn an_absent_payload_cache_with_the_cache_allowed_is_rebuilt_and_serves_the_reference() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let c = copy(src.path());
        let caches = payload_caches(c.path());
        assert!(!caches.is_empty(), "fixture: a payload cache to remove");
        for p in caches {
            std::fs::remove_file(p).unwrap();
        }
        let before = tree_manifest(c.path()).unwrap();
        let r = inspect_copy(c.path(), &FILTERS, true).await.unwrap();
        assert_eq!(
            tree_manifest(c.path()).unwrap(),
            before,
            "the rebuild wrote into the copy"
        );
        assert!(
            r.served[&Served::Cache].cache_used.iter().all(|&u| !u),
            "a cache that is not there was taken"
        );
        for f in FILTERS {
            assert_eq!(
                Some(&r.served[&Served::Cache].matches[f]),
                r.matches[f].ids.as_ref(),
                "{f}"
            );
        }
        assert!(
            r.checks.iter().all(|c| c.outcome == Outcome::Passed),
            "{:?}",
            r.checks
        );
    }

    #[test]
    fn a_served_set_is_compared_id_by_id_in_both_directions() {
        assert_eq!(super::compare_ids(&[1, 2, 3], &[1, 2, 3]), Ok(()));
        let d = super::compare_ids(&[1, 2, 3], &[2, 3, 4]).unwrap_err();
        assert_eq!((d.only_reference, d.only_served), (vec![1], vec![4]));
        // Same count, other ids.
        assert!(super::compare_ids(&[1, 2], &[1, 3]).is_err());
    }

    #[test]
    fn a_served_run_that_differs_from_the_reference_fails_its_check() {
        let reference = BTreeMap::from([
            ("g = 1".to_owned(), vec![1, 2]),
            ("n >= 7".to_owned(), vec![3]),
        ]);
        let run = |m: Vec<(&str, Vec<u64>)>| super::ServedRun {
            cache_used: vec![true],
            matches: m.into_iter().map(|(f, ids)| (f.to_owned(), ids)).collect(),
        };
        let same = run(vec![("g = 1", vec![1, 2]), ("n >= 7", vec![3])]);
        assert_eq!(
            super::served_check(Served::Cache, &reference, &same).outcome,
            Outcome::Passed
        );
        let other = run(vec![("g = 1", vec![1, 4]), ("n >= 7", vec![3])]);
        assert!(
            matches!(super::served_check(Served::Cache, &reference, &other).outcome, Outcome::Failed(m) if m.contains("g = 1"))
        );
        let missing = run(vec![("g = 1", vec![1, 2])]);
        assert!(
            matches!(super::served_check(Served::NoCache, &reference, &missing).outcome, Outcome::Failed(m) if m.contains("not served"))
        );
    }

    #[tokio::test]
    async fn the_json_report_says_which_checks_passed_failed_or_were_not_run() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let c = copy(src.path());
        let j = super::inspect_to_json(c.path(), &FILTERS).await;
        let checks = j["checks"].as_array().unwrap();
        let outcome = |name: &str| {
            checks
                .iter()
                .find(|c| c["name"] == name)
                .map(|c| c["outcome"].as_str().unwrap().to_owned())
        };
        assert_eq!(outcome("files unchanged").as_deref(), Some("passed"), "{j}");
        assert_eq!(
            outcome("served matches: Cache").as_deref(),
            Some("passed"),
            "{j}"
        );
        assert_eq!(
            outcome("served matches: NoCache").as_deref(),
            Some("passed"),
            "{j}"
        );
        assert_eq!(outcome("inspection").as_deref(), Some("passed"), "{j}");
        assert_eq!(
            j["completeness"]["certified"], false,
            "no boundary was declared: {j}"
        );
        assert_eq!(j["format"], DIGEST_FORMAT);
        assert_eq!(j["matches"]["g = 1"]["count"], 6);
        assert!(
            j["shards"][0]["store"].as_str().unwrap().contains("Intact"),
            "{j}"
        );

        let j = super::inspect_to_json(c.path(), &[]).await;
        let served = j["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "served matches")
            .unwrap()
            .clone();
        assert_eq!(served["outcome"], "not_run");
        assert!(served["detail"].as_str().unwrap().contains("no filters"));
    }

    #[test]
    fn a_copy_that_changed_or_could_not_be_listed_fails_the_files_check() {
        let d = TempDir::new().unwrap();
        std::fs::write(d.path().join("f"), b"one").unwrap();
        let before = tree_manifest(d.path());
        assert_eq!(
            super::files_check(&before, &tree_manifest(d.path())),
            Outcome::Passed
        );
        std::fs::write(d.path().join("g"), b"new").unwrap();
        assert!(
            matches!(super::files_check(&before, &tree_manifest(d.path())), Outcome::Failed(m) if m.contains('g'))
        );
        let missing = tree_manifest(&d.path().join("absent"));
        assert!(
            matches!(super::files_check(&before, &missing), Outcome::Failed(m) if m.contains("not taken"))
        );
    }

    #[tokio::test]
    async fn a_refused_inspection_is_a_failed_check_in_the_json_not_a_missing_report() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let c = copy(src.path());
        std::fs::remove_file(c.path().join("shard-0").join("vindexes.registry")).unwrap();
        let j = super::inspect_to_json(c.path(), &FILTERS).await;
        let checks = j["checks"].as_array().unwrap();
        let inspection = checks.iter().find(|c| c["name"] == "inspection").unwrap();
        assert_eq!(inspection["outcome"], "failed", "{j}");
        assert!(
            inspection["detail"].as_str().unwrap().contains("Catalog"),
            "{j}"
        );
        let served = checks
            .iter()
            .find(|c| c["name"] == "served matches")
            .unwrap();
        assert_eq!(served["outcome"], "not_run", "{j}");
        assert_eq!(
            checks
                .iter()
                .find(|c| c["name"] == "files unchanged")
                .unwrap()["outcome"],
            "passed"
        );
    }

    #[tokio::test]
    async fn checks_without_filters_are_reported_not_run() {
        let src = TempDir::new().unwrap();
        build(src.path(), true).await;
        let r = inspect_copy(copy(src.path()).path(), &[], false)
            .await
            .unwrap();
        assert!(
            r.checks
                .iter()
                .any(|c| c.name == "served matches" && matches!(c.outcome, Outcome::NotRun(_))),
            "{:?}",
            r.checks
        );
    }

    #[tokio::test]
    async fn the_layer_counts_are_the_ones_the_history_left() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let c = copy(src.path());
        let r = inspect_copy(c.path(), &[], false).await.unwrap();
        assert_eq!(r.shards.len(), SHARDS);
        let sum = |f: fn(&super::IndexReport) -> usize| {
            r.shards
                .iter()
                .flat_map(|s| &s.indexes)
                .map(f)
                .sum::<usize>()
        };
        assert_eq!(sum(|i| i.base_rows), 12, "phase A folded");
        assert_eq!(sum(|i| i.run_rows), 6, "phase B flushed");
        assert_eq!(
            sum(|i| i.run_count),
            r.shards
                .iter()
                .flat_map(|s| &s.indexes)
                .filter(|i| i.run_rows > 0)
                .count()
        );
        assert_eq!(
            sum(|i| i.delta_rows),
            6,
            "phase C: four new ids and two overwrites"
        );
        assert_eq!(sum(|i| i.tombstones), 2, "phase C: two deletes");
        assert_eq!(sum(|i| i.live), 20);
        assert!(
            r.shards
                .iter()
                .flat_map(|s| &s.indexes)
                .all(|i| i.residues.is_empty())
        );

        let src = TempDir::new().unwrap();
        build(src.path(), true).await;
        let c = copy(src.path());
        let r = inspect_copy(c.path(), &[], false).await.unwrap();
        let sum = |f: fn(&super::IndexReport) -> usize| {
            r.shards
                .iter()
                .flat_map(|s| &s.indexes)
                .map(f)
                .sum::<usize>()
        };
        assert_eq!(
            (
                sum(|i| i.base_rows),
                sum(|i| i.run_rows),
                sum(|i| i.delta_rows),
                sum(|i| i.tombstones)
            ),
            (20, 0, 0, 0)
        );
        assert_eq!(sum(|i| i.live), 20);
    }

    #[tokio::test]
    async fn two_layouts_of_one_content_share_a_digest_and_a_filter_field_changes_it() {
        let mixed = TempDir::new().unwrap();
        build(mixed.path(), false).await;
        let folded = TempDir::new().unwrap();
        build(folded.path(), true).await;
        let (m, f) = (copy(mixed.path()), copy(folded.path()));
        let rm = inspect_copy(m.path(), &FILTERS, false).await.unwrap();
        let rf = inspect_copy(f.path(), &FILTERS, false).await.unwrap();
        assert_eq!(rm.format, DIGEST_FORMAT);
        assert_eq!(rm.digest, rf.digest, "same content, other layers");
        for filter in FILTERS {
            assert_eq!(
                rm.matches[filter].ids_sha256, rf.matches[filter].ids_sha256,
                "{filter}"
            );
        }
        // One filter field of one row differs, same history: another digest.
        let changed = TempDir::new().unwrap();
        build_variant(changed.path(), true, true).await;
        let rc = inspect_copy(copy(changed.path()).path(), &FILTERS, false)
            .await
            .unwrap();
        assert_ne!(rc.digest, rf.digest);
        assert_ne!(
            rc.matches["g = 1"].ids_sha256,
            rf.matches["g = 1"].ids_sha256
        );
    }

    #[tokio::test]
    async fn the_inspection_leaves_every_file_and_directory_untouched() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let c = copy(src.path());
        // Residues of a run that died: an orphan staging, a run without its
        // marker, a shard's scratch. Reported, never removed.
        let vdir = c.path().join("shard-0").join("vindex-idx");
        std::fs::create_dir(vdir.join("consolidating-00000000deadbeef")).unwrap();
        std::fs::write(
            vdir.join("consolidating-00000000deadbeef").join("partial"),
            b"x",
        )
        .unwrap();
        std::fs::create_dir(vdir.join("run-99")).unwrap();
        std::fs::create_dir_all(
            c.path()
                .join("shard-1")
                .join(crate::shard::SCRATCH)
                .join("tmp"),
        )
        .unwrap();
        let before = tree_manifest(c.path()).unwrap();
        let r = inspect_copy(c.path(), &FILTERS, true).await.unwrap();
        assert_eq!(
            tree_manifest(c.path()).unwrap(),
            before,
            "the inspection wrote or removed something"
        );
        let residues: BTreeSet<String> = r
            .shards
            .iter()
            .flat_map(|s| {
                s.indexes
                    .iter()
                    .flat_map(|i| i.residues.clone())
                    .chain(s.residues.clone())
            })
            .collect();
        assert_eq!(
            residues,
            BTreeSet::from([
                "consolidating-00000000deadbeef".to_owned(),
                "run-99 (no run.ok)".to_owned(),
                "scratch".to_owned()
            ])
        );
    }

    #[tokio::test]
    async fn a_failed_inspection_leaves_every_file_untouched_and_says_why() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        // A torn graph file: the open of that shard's index fails.
        let c = copy(src.path());
        let graph = find(&c.path().join("shard-1").join("vindex-idx"), "graph.vmn");
        let len = std::fs::metadata(&graph).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&graph)
            .unwrap()
            .set_len(len / 2)
            .unwrap();
        let before = tree_manifest(c.path()).unwrap();
        let err = inspect_copy(c.path(), &FILTERS, false).await.unwrap_err();
        assert!(
            matches!(err, InspectError::Engine { shard: 1, .. }),
            "{err:?}"
        );
        assert_eq!(
            tree_manifest(c.path()).unwrap(),
            before,
            "a failed inspection changed the copy"
        );
    }

    #[tokio::test]
    async fn an_unreadable_payload_store_fails_the_inspection_instead_of_emptying_it() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let c = copy(src.path());
        // Every byte of the shard's value log overwritten: nothing in it can be
        // read, and nothing may be reported as a row without a payload.
        let shard = c.path().join("shard-0");
        let mut hit = 0;
        for e in std::fs::read_dir(&shard).unwrap().flatten() {
            let p = e.path();
            if p.is_file() && p.extension().is_some_and(|x| x == "seg") {
                let len = std::fs::metadata(&p).unwrap().len() as usize;
                std::fs::write(&p, vec![0xA5u8; len]).unwrap();
                hit += 1;
            }
        }
        assert!(hit > 0, "no value log file found under {}", shard.display());
        let before = tree_manifest(c.path()).unwrap();
        let err = inspect_copy(c.path(), &FILTERS, false).await.unwrap_err();
        assert!(
            matches!(err, InspectError::Store { shard: 0, .. }),
            "{err:?}"
        );
        assert_eq!(tree_manifest(c.path()).unwrap(), before);
    }

    /// Replace the named file of `shard` in `dst` with `src`'s.
    fn swap(dst: &Path, src: &Path, rel: &str) {
        let (from, to) = (src.join(rel), dst.join(rel));
        if from.is_dir() {
            std::fs::remove_dir_all(&to).unwrap();
            let ok = std::process::Command::new("cp")
                .arg("-R")
                .arg(&from)
                .arg(&to)
                .status()
                .unwrap();
            assert!(ok.success());
        } else {
            std::fs::copy(&from, &to).unwrap();
        }
    }

    #[tokio::test]
    async fn a_shard_whose_catalog_is_missing_is_refused_not_skipped() {
        let src = TempDir::new().unwrap();
        build(src.path(), true).await;
        let c = copy(src.path());
        std::fs::remove_file(c.path().join("shard-0").join("vindexes.registry")).unwrap();
        assert!(
            c.path().join("shard-0").join("vindex-idx").is_dir(),
            "the index directory stays"
        );
        let err = inspect_copy(c.path(), &FILTERS, false).await.unwrap_err();
        assert!(
            matches!(&err, InspectError::Catalog(m) if m.contains("shard 0")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn shards_holding_different_generations_of_an_index_are_refused() {
        // Two stores of the same content, each created on its own: the same
        // name, another incarnation. Shard 1 of one put into the other.
        let (a, b) = (TempDir::new().unwrap(), TempDir::new().unwrap());
        build(a.path(), true).await;
        build(b.path(), true).await;
        let c = copy(a.path());
        swap(c.path(), b.path(), "shard-1");
        let err = inspect_copy(c.path(), &FILTERS, false).await.unwrap_err();
        assert!(
            matches!(&err, InspectError::Catalog(m) if m.contains("generation")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn an_index_one_shard_does_not_list_is_refused() {
        let a = TempDir::new().unwrap();
        build(a.path(), true).await;
        // Shard 1's catalogue as it was before "other" existed: the same
        // store, the same generation of "idx".
        let before = std::fs::read(a.path().join("shard-1").join("vindexes.registry")).unwrap();
        {
            let s = ShardSet::open(a.path(), SHARDS).unwrap();
            s.vindex_create("other", DIM as u32, 1, 1).await.unwrap();
            s.shutdown().await.unwrap();
        }
        // With its directory left, and with it gone too.
        for drop_dir in [false, true] {
            let c = copy(a.path());
            std::fs::write(c.path().join("shard-1").join("vindexes.registry"), &before).unwrap();
            if drop_dir {
                std::fs::remove_dir_all(c.path().join("shard-1").join("vindex-other")).unwrap();
            }
            let err = inspect_copy(c.path(), &[], false).await.unwrap_err();
            let want = if drop_dir {
                "missing from shard 1"
            } else {
                "vindex-other is not in its catalogue"
            };
            assert!(
                matches!(&err, InspectError::Catalog(m) if m.contains(want)),
                "{drop_dir}: {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn catalogues_of_one_generation_that_disagree_on_the_dimension_are_refused() {
        let src = TempDir::new().unwrap();
        build(src.path(), true).await;
        let c = copy(src.path());
        // Shard 1's catalogue, one entry: magic, count, name length, "idx",
        // then the dimension.
        let p = c.path().join("shard-1").join("vindexes.registry");
        let mut bytes = std::fs::read(&p).unwrap();
        assert_eq!(
            (&bytes[..4], &bytes[10..13]),
            (&b"SVI4"[..], &b"idx"[..]),
            "fixture: the catalogue layout"
        );
        assert_eq!(
            u32::from_le_bytes(bytes[13..17].try_into().unwrap()),
            DIM as u32
        );
        bytes[13..17].copy_from_slice(&8u32.to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();
        let err = inspect_copy(c.path(), &[], false).await.unwrap_err();
        assert!(
            matches!(&err, InspectError::Catalog(m) if m.contains("another tier or dimension")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn an_index_directory_no_catalogue_lists_is_refused() {
        let src = TempDir::new().unwrap();
        build(src.path(), true).await;
        let c = copy(src.path());
        std::fs::create_dir(c.path().join("shard-0").join("vindex-ghost")).unwrap();
        let err = inspect_copy(c.path(), &FILTERS, false).await.unwrap_err();
        assert!(
            matches!(&err, InspectError::Catalog(m) if m.contains("vindex-ghost")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn an_index_stored_at_another_dimension_than_catalogued_is_refused() {
        let (a, wide) = (TempDir::new().unwrap(), TempDir::new().unwrap());
        build(a.path(), true).await;
        {
            let s = ShardSet::open(wide.path(), SHARDS).unwrap();
            s.vindex_create("idx", 8, 1, 1).await.unwrap();
            for id in 1..=12u64 {
                s.vset("idx", id, vec![id as f32; 8], 0, None, None)
                    .await
                    .unwrap();
            }
            s.vindex_consolidate("idx").await.unwrap();
            s.shutdown().await.unwrap();
        }
        let c = copy(a.path());
        swap(c.path(), wide.path(), "shard-0/vindex-idx");
        let err = inspect_copy(c.path(), &[], false).await.unwrap_err();
        assert!(
            matches!(&err, InspectError::Catalog(m) if m.contains("dimension 4 and stored at 8")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn every_shard_value_log_is_read_to_its_end_and_reported() {
        let src = TempDir::new().unwrap();
        build(src.path(), false).await;
        let r = inspect_copy(copy(src.path()).path(), &[], false)
            .await
            .unwrap();
        assert!(
            r.shards
                .iter()
                .all(|s| s.store == skeg_core::verify::Structure::Intact),
            "{:?}",
            r.shards
        );
    }

    #[test]
    fn the_record_encoding_is_versioned_typed_and_length_prefixed() {
        let r = Record {
            id: 7,
            version: 3,
            vector: vec![1.0],
            blob: Some(b"a=1".to_vec()),
            fields: BTreeSet::from([("a".to_owned(), Value::Int(1))]),
        };
        let mut want = Vec::new();
        want.extend_from_slice(&7u64.to_le_bytes());
        want.extend_from_slice(&3u64.to_le_bytes());
        want.extend_from_slice(&1u32.to_le_bytes());
        want.extend_from_slice(&1.0f32.to_le_bytes());
        want.push(1);
        want.extend_from_slice(&3u32.to_le_bytes());
        want.extend_from_slice(b"a=1");
        want.extend_from_slice(&1u32.to_le_bytes());
        want.extend_from_slice(&1u32.to_le_bytes());
        want.extend_from_slice(b"a");
        want.push(1);
        want.extend_from_slice(&1i64.to_le_bytes());
        assert_eq!(encode_record(&r), want);
        assert_eq!(DIGEST_FORMAT, 1);

        let with = |blob: Option<&[u8]>, f: Vec<(&str, Value)>| {
            encode_record(&Record {
                blob: blob.map(<[u8]>::to_vec),
                fields: f.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(),
                ..r.clone()
            })
        };
        // A split in another place is another encoding.
        assert_ne!(
            with(None, vec![("a", Value::Keyword("bc".into()))]),
            with(None, vec![("ab", Value::Keyword("c".into()))])
        );
        // An integer and the keyword spelling it are different values.
        assert_ne!(
            with(None, vec![("a", Value::Int(1))]),
            with(None, vec![("a", Value::Keyword("1".into()))])
        );
        // No blob, and a blob no filter can read: the same for the filters,
        // not the same content.
        assert_ne!(with(None, vec![]), with(Some(b"free text"), vec![]));
        assert_ne!(with(None, vec![]), with(Some(b""), vec![]));
    }

    #[test]
    fn a_manifest_includes_its_root() {
        let d = TempDir::new().unwrap();
        let m = tree_manifest(d.path()).unwrap();
        assert!(
            matches!(m.get(Path::new("")), Some(super::Node::Dir { .. })),
            "{m:?}"
        );
    }

    #[test]
    fn a_manifest_sees_contents_types_and_directories() {
        let d = TempDir::new().unwrap();
        std::fs::write(d.path().join("f"), b"one").unwrap();
        std::fs::create_dir(d.path().join("sub")).unwrap();
        let m0 = tree_manifest(d.path()).unwrap();
        std::fs::write(d.path().join("f"), b"two").unwrap();
        assert_ne!(
            tree_manifest(d.path()).unwrap(),
            m0,
            "same size, other bytes"
        );
        let d2 = TempDir::new().unwrap();
        std::fs::write(d2.path().join("f"), b"one").unwrap();
        std::fs::write(d2.path().join("sub"), b"").unwrap();
        assert_ne!(
            tree_manifest(d2.path()).unwrap().get(Path::new("sub")),
            m0.get(Path::new("sub")),
            "a directory became a file"
        );
        std::fs::create_dir(d.path().join("sub").join("new")).unwrap();
        assert!(
            tree_manifest(d.path())
                .unwrap()
                .contains_key(Path::new("sub/new")),
            "an empty directory is an entry"
        );
    }

    #[test]
    fn records_of_one_id_on_two_shards_are_refused() {
        let err = super::merge_ids(vec![vec![(1, 2), (3, 1)], vec![(3, 1)]]).unwrap_err();
        assert!(
            matches!(err, InspectError::Duplicate { id: 3, .. }),
            "{err:?}"
        );
        assert_eq!(
            super::merge_ids(vec![vec![(3, 1)], vec![(1, 2)]]).unwrap(),
            vec![(1, 2, 1), (3, 1, 0)]
        );
    }

    /// The inspection of a store copy: writes the JSON report.
    ///
    /// ```text
    /// SKEG_INSPECT_DIR=<copy of a stopped store> SKEG_INSPECT_OUT=<file.json> \
    /// [SKEG_INSPECT_FILTERS=<file, one filter per line>] \
    ///   cargo test -p skeg-server --lib shard::inspect::tests::inspect_a_store_copy -- --ignored --nocapture
    /// ```
    #[tokio::test]
    #[ignore = "needs SKEG_INSPECT_DIR and SKEG_INSPECT_OUT"]
    async fn inspect_a_store_copy() {
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
        let filters_text = std::env::var("SKEG_INSPECT_FILTERS")
            .map(|p| std::fs::read_to_string(p).unwrap())
            .unwrap_or_default();
        let filters: Vec<&str> = filters_text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let j = super::inspect_to_json(Path::new(&env("SKEG_INSPECT_DIR")), &filters).await;
        std::fs::write(
            env("SKEG_INSPECT_OUT"),
            serde_json::to_vec_pretty(&j).unwrap(),
        )
        .unwrap();
        println!("{}", j["checks"]);
    }

    fn find(dir: &Path, name: &str) -> std::path::PathBuf {
        fn walk(dir: &Path, name: &str) -> Option<std::path::PathBuf> {
            for e in std::fs::read_dir(dir).ok()?.flatten() {
                let p = e.path();
                if p.file_name()? == name {
                    return Some(p);
                }
                if p.is_dir()
                    && let Some(f) = walk(&p, name)
                {
                    return Some(f);
                }
            }
            None
        }
        walk(dir, name).unwrap_or_else(|| panic!("{name} not under {}", dir.display()))
    }
}
