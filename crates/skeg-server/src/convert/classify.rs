//! The source's keys decided against the rows its indexes keep, streamed:
//! every key of every shard read from the store's index - no value, no list
//! of them - and each one shaped like a payload of an index joined with that
//! row's copies through one external sort by (index, id). What is left
//! undecided goes into the run's diagnostics; the decisions are those of the
//! whole read, word for word.
//!
//! A row fact is a copy the indexes keep, with its shard: a copy off its
//! shard is undecided already, and speaks for no other.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io;

use super::SourceLocks;
use super::budget::Budget;
use super::copy::{SourceIndex, blob_of, blob_v2_of, index_tenant};
use super::diagnostics::{Diagnostics, Undecided};
use super::source_kv::SourceKv;
use super::source072::PayloadRef;
use super::spill::{SpillError, Sorter};
use crate::shard::shard_for;

/// The sort's charge.
const SORT: u64 = 16 << 20;

/// What the join needs of the indexes: each index's rows as kept, routed
/// or not, and where each routed row's copies are.
pub(crate) struct Kept<'a> {
    pub indexes: &'a BTreeMap<String, SourceIndex>,
    pub routed: &'a BTreeSet<String>,
    pub copies: &'a BTreeMap<(String, u64), Vec<usize>>,
}

fn spill(e: SpillError) -> io::Error {
    match e {
        SpillError::Io(e) => e,
        SpillError::Refused(r) => io::Error::other(r),
    }
}

fn refused(r: super::budget::Refusal) -> io::Error {
    io::Error::other(r)
}

/// `(index, id)` then the fact's species and shard: a group's rows before
/// its keys.
fn sort_key(name: &str, id: u64, species: u8, shard: usize) -> Vec<u8> {
    let mut k = Vec::with_capacity(2 + name.len() + 8 + 1 + 2);
    k.extend_from_slice(&(name.len() as u16).to_be_bytes());
    k.extend_from_slice(name.as_bytes());
    k.extend_from_slice(&id.to_be_bytes());
    k.push(species);
    k.extend_from_slice(&(shard as u16).to_be_bytes());
    k
}

fn split_key(k: &[u8]) -> Option<(&str, u64, u8, usize)> {
    let len = usize::from(u16::from_be_bytes(k.get(..2)?.try_into().ok()?));
    let name = std::str::from_utf8(k.get(2..2 + len)?).ok()?;
    let rest = k.get(2 + len..)?;
    if rest.len() != 11 {
        return None;
    }
    let id = u64::from_be_bytes(rest[..8].try_into().ok()?);
    let shard = usize::from(u16::from_be_bytes(rest[9..11].try_into().ok()?));
    Some((name, id, rest[8], shard))
}

const ROW: u8 = 0;
const KEY: u8 = 1;

/// A row fact's value: the copy's version, routed or not, and what the log
/// declares of its payload.
fn row_value(version: u64, routed: bool, declared: Option<PayloadRef>) -> Vec<u8> {
    let mut v = Vec::with_capacity(8 + 1 + 9);
    v.extend_from_slice(&version.to_le_bytes());
    v.push(u8::from(routed));
    match declared {
        None | Some(PayloadRef::Unchanged) => v.push(0),
        Some(PayloadRef::Cleared) => v.push(1),
        Some(PayloadRef::Blob(b)) => {
            v.push(2);
            v.extend_from_slice(&b.to_le_bytes());
        }
    }
    v
}

struct RowFact {
    shard: usize,
    version: u64,
    routed: bool,
    declared: Option<PayloadRef>,
}

fn read_row(shard: usize, v: &[u8]) -> Option<RowFact> {
    let version = u64::from_le_bytes(v.get(..8)?.try_into().ok()?);
    let routed = *v.get(8)? != 0;
    let declared = match (v.get(9)?, v.len()) {
        (0, 10) => None,
        (1, 10) => Some(PayloadRef::Cleared),
        (2, 18) => Some(PayloadRef::Blob(u64::from_le_bytes(v[10..18].try_into().ok()?))),
        _ => return None,
    };
    Some(RowFact { shard, version, routed, declared })
}

/// A key fact's value: its shape - a 0.8 blob of a generation and version,
/// or a 0.7 one - its tenant, and whether its shard reaches it.
fn key_value(tenant: u128, current: Option<(u128, u64)>, reached: bool) -> Vec<u8> {
    let mut v = Vec::with_capacity(1 + 16 + 24 + 1);
    v.push(u8::from(reached));
    v.extend_from_slice(&tenant.to_le_bytes());
    if let Some((generation, version)) = current {
        v.extend_from_slice(&generation.to_le_bytes());
        v.extend_from_slice(&version.to_le_bytes());
    }
    v
}

struct KeyFact {
    shard: usize,
    reached: bool,
    tenant: u128,
    current: Option<(u128, u64)>,
}

fn read_key(shard: usize, v: &[u8]) -> Option<KeyFact> {
    let reached = *v.first()? != 0;
    let tenant = u128::from_le_bytes(v.get(1..17)?.try_into().ok()?);
    let current = match v.len() {
        17 => None,
        41 => Some((u128::from_le_bytes(v[17..33].try_into().ok()?), u64::from_le_bytes(v[33..41].try_into().ok()?))),
        _ => return None,
    };
    Some(KeyFact { shard, reached, tenant, current })
}

/// Every key of every shard of the source decided: what is left undecided
/// recorded into `diagnostics`. The value logs are checked whole first; one
/// that is not intact is said and its keys not read.
///
/// # Errors
/// An I/O error; the budget refusing the sort, a shard's open or a count (a
/// [`super::budget::Refusal`] inside).
pub(crate) async fn classify(
    locks: &SourceLocks,
    kept: &Kept<'_>,
    budget: &Budget,
    scratch: &std::path::Path,
    diagnostics: &mut Diagnostics,
) -> io::Result<()> {
    let n = locks.shard_count();
    let names: BTreeSet<&str> = kept.indexes.keys().map(String::as_str).collect();
    let longest = names.iter().map(|n| n.len()).max().unwrap_or(0) as u64;
    // A fact's key and its longest value.
    let max = 2 + longest + 8 + 1 + 2 + 41;
    let mut sorter = Sorter::new(budget, scratch, SORT, max).map_err(spill)?;
    // The rows, as the indexes keep them.
    for (name, ix) in kept.indexes {
        let routed = kept.routed.contains(name);
        if routed {
            continue;
        }
        for &id in ix.rows.keys() {
            let version = ix.versions.get(&id).copied().unwrap_or(0);
            let shard = shard_for(&id.to_le_bytes(), n);
            sorter.push(&sort_key(name, id, ROW, shard), &row_value(version, false, ix.declared.get(&id).copied())).map_err(spill)?;
        }
    }
    for ((name, id), shards) in kept.copies {
        for &shard in shards {
            sorter.push(&sort_key(name, *id, ROW, shard), &row_value(0, true, None)).map_err(spill)?;
        }
    }
    // The keys, shard by shard: what needs no row decided here.
    for shard in locks.shards() {
        let (path, _) = locks.shard_held(shard)?;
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
                .chain((report.snapshot != skeg_core::verify::SnapshotCheck::Absent).then(|| format!("snapshot: {:?}", report.snapshot)))
                .collect();
            let structure = format!("{:?}", report.structure).to_lowercase();
            diagnostics
                .record(Undecided::ValueLogNotIntact, |w| {
                    write!(w, "shard-{shard}: the value log is {structure} and its records are not read: {}", found.join("; "))
                })
                .map_err(refused)?;
            continue;
        }
        let kv = SourceKv::open(locks, shard, budget).await.map_err(|e| match e {
            super::source072::stream::StreamError::Refused(r) => io::Error::other(r),
            super::source072::stream::StreamError::Io(e) => e,
        })?;
        let mut failed: Option<io::Error> = None;
        kv.for_each_key(|key| {
            if failed.is_some() {
                return;
            }
            let reached = shard_for(key, n) == shard;
            let r: io::Result<()> = (|| {
                if let Some((tenant, generation, name, id, version)) = blob_v2_of(key) {
                    if generation == 0 {
                        return diagnostics
                            .record(Undecided::BlobAtGenerationZero, |w| {
                                write!(
                                    w,
                                    "shard-{shard} holds a payload of row {id} of {name} at generation zero with version \
                                     {version}: a 0.8 build wrote into the legacy index"
                                )
                            })
                            .map_err(refused);
                    }
                    if names.contains(name) {
                        return sorter
                            .push(&sort_key(name, id, KEY, shard), &key_value(tenant, Some((generation, version)), reached))
                            .map_err(spill);
                    }
                    if !reached {
                        return diagnostics
                            .record(Undecided::BlobOfNoIndexGeneration, |w| {
                                write!(
                                    w,
                                    "shard-{shard} holds a payload of row {id} of {name} for generation {generation:#x}, \
                                     which no index of the source has"
                                )
                            })
                            .map_err(refused);
                    }
                    return Ok(());
                }
                if let Some((tenant, name, id)) = blob_of(key, &names) {
                    return sorter.push(&sort_key(name, id, KEY, shard), &key_value(tenant, None, reached)).map_err(spill);
                }
                if !reached {
                    return diagnostics
                        .record(Undecided::RecordUnreached, |w| {
                            write!(w, "shard-{shard} holds a record no GET reaches (its key routes elsewhere)")
                        })
                        .map_err(refused);
                }
                Ok(())
            })();
            if let Err(e) = r {
                failed = Some(e);
            }
        });
        drop(kv);
        if let Some(e) = failed {
            return Err(e);
        }
    }
    // Each (index, id): its copies, then its keys, then what its log
    // declares against what its keys hold.
    let mut merge = sorter.finish().map_err(spill)?;
    let mut group: Option<(String, u64)> = None;
    let mut rows: Vec<RowFact> = Vec::new();
    let mut held = false;
    while let Some(r) = merge.next() {
        let (k, v) = r?;
        let (name, id, species, shard) = split_key(k).ok_or_else(|| io::Error::other("a sort record that is no fact"))?;
        if group.as_ref().is_none_or(|(g, i)| g != name || *i != id) {
            if let Some((g, i)) = group.take() {
                declared(&g, i, &rows, held, kept, diagnostics)?;
            }
            group = Some((name.to_owned(), id));
            rows.clear();
            held = false;
        }
        match species {
            ROW => rows.push(read_row(shard, v).ok_or_else(|| io::Error::other("a row fact that does not read"))?),
            KEY => {
                let key = read_key(shard, v).ok_or_else(|| io::Error::other("a key fact that does not read"))?;
                held |= decide_key(name, id, &key, &rows, kept, n, diagnostics)?;
            }
            _ => return Err(io::Error::other("a fact of no species")),
        }
    }
    if let Some((g, i)) = group.take() {
        declared(&g, i, &rows, held, kept, diagnostics)?;
    }
    merge.close()?;
    Ok(())
}

/// One key shaped like a payload of index `name`'s row `id`, against that
/// row's copies: whether it is the row's payload.
fn decide_key(
    name: &str,
    id: u64,
    key: &KeyFact,
    rows: &[RowFact],
    kept: &Kept<'_>,
    n: usize,
    diagnostics: &mut Diagnostics,
) -> io::Result<bool> {
    let shard = key.shard;
    let ix = &kept.indexes[name];
    let owner = index_tenant(name).map_err(io::Error::other)?;
    let tenant = key.tenant;
    let on_its_shard = shard_for(&id.to_le_bytes(), n) == shard;
    if let Some((generation, version)) = key.current {
        if ix.generation != generation {
            diagnostics
                .record(Undecided::BlobOfNoIndexGeneration, |w| {
                    write!(
                        w,
                        "shard-{shard} holds a payload of row {id} of {name} for generation {generation:#x}, \
                         which no index of the source has"
                    )
                })
                .map_err(refused)?;
            return Ok(false);
        }
        if tenant != owner {
            diagnostics
                .record(Undecided::BlobOfAnotherTenant, |w| {
                    write!(
                        w,
                        "shard-{shard} holds a payload of row {id} of {name} under tenant {tenant:#x}, and the \
                         index is tenant {owner:#x}'s"
                    )
                })
                .map_err(refused)?;
            return Ok(false);
        }
        let current = rows.iter().any(|r| !r.routed && r.version == version);
        if current && on_its_shard {
            return Ok(true);
        }
        diagnostics
            .record(Undecided::OrphanBlob, |w| {
                write!(
                    w,
                    "shard-{shard} holds a payload of row {id} of {name} at version {version}, which is not \
                     the row's live version: an orphan blob"
                )
            })
            .map_err(refused)?;
        return Ok(false);
    }
    if ix.generation != 0 {
        diagnostics
            .record(Undecided::LegacyKeyOfCurrentIndex, |w| {
                write!(
                    w,
                    "shard-{shard} holds a 0.7 payload key of row {id} of {name}, a current index whose \
                     payloads no read takes from such a key"
                )
            })
            .map_err(refused)?;
        return Ok(false);
    }
    if tenant != owner {
        diagnostics
            .record(Undecided::LegacyBlobOfAnotherTenant, |w| {
                write!(
                    w,
                    "shard-{shard} holds a record keyed like the payload of row {id} of {name} under tenant \
                     {tenant:#x}, and the index is tenant {owner:#x}'s"
                )
            })
            .map_err(refused)?;
        return Ok(false);
    }
    if kept.routed.contains(name) {
        if rows.iter().any(|r| r.routed && r.shard == shard) {
            return Ok(true);
        }
        diagnostics
            .record(Undecided::LegacyBlobWithoutCopy, |w| {
                write!(
                    w,
                    "shard-{shard} holds no copy of row {id} of {name}, and a record keyed like its \
                     payload: a stale blob or a user's record"
                )
            })
            .map_err(refused)?;
        return Ok(false);
    }
    let live = rows.iter().any(|r| !r.routed);
    if on_its_shard && live {
        return Ok(true);
    }
    if on_its_shard {
        diagnostics
            .record(Undecided::LegacyBlobOfNoLiveRow, |w| {
                write!(
                    w,
                    "shard-{shard} holds a record keyed like the payload of row {id} of {name}, which is \
                     not live: a stale blob or a user's record"
                )
            })
            .map_err(refused)?;
        return Ok(false);
    }
    if !key.reached {
        diagnostics
            .record(Undecided::PayloadShapedUnreached, |w| {
                write!(w, "shard-{shard} holds a payload-shaped record of {name} {id} no read reaches")
            })
            .map_err(refused)?;
    }
    Ok(false)
}

/// What a current index's log declares of row `id`'s payload against
/// whether a key holds one.
fn declared(name: &str, id: u64, rows: &[RowFact], held: bool, kept: &Kept<'_>, diagnostics: &mut Diagnostics) -> io::Result<()> {
    if kept.indexes.get(name).is_none_or(|ix| ix.generation == 0) {
        return Ok(());
    }
    for r in rows.iter().filter(|r| !r.routed) {
        match r.declared {
            Some(PayloadRef::Blob(v)) if v != r.version || !held => {
                let version = r.version;
                diagnostics
                    .record(Undecided::DeclaredBlobMissing, |w| {
                        write!(
                            w,
                            "the log declares the payload of row {id} of {name} at version {v} (the row is at {version}) and no \
                             blob there holds it"
                        )
                    })
                    .map_err(refused)?;
            }
            Some(PayloadRef::Cleared) if held => {
                diagnostics
                    .record(Undecided::ClearedBlobHeld, |w| {
                        write!(w, "the log clears the payload of row {id} of {name}, and a blob at the row's version holds one")
                    })
                    .map_err(refused)?;
            }
            _ => {}
        }
    }
    Ok(())
}
