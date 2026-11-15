// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The destination verified against the source as it stands, streamed: no
//! copy of the source held, whatever its rows and records.
//!
//! From the source to the destination, one record at a time, each read back
//! by a point read on the shard it routes to:
//!
//! - every row the source decides: one per id of a routed index, its copies
//!   compared byte for byte first; its vector by bits, its payload exactly
//!   (absent is not empty), its version if the index is current;
//! - every tombstone of a current index: not live, at its version;
//! - every record a GET of the source reaches, at its destination key, with
//!   its value; refused by name if that key is a destination row's payload.
//!
//! Then the destination, enumerated in windows: every index declared on
//! every shard, under the source's generation if current, under one if
//! legacy; every row and key on the shard it routes to; per shard, as many
//! rows of each index as the source puts there, as many keys as its records
//! and payloads. Each source identity is distinct and read back where it
//! routes, no record's key is a payload's, and the counts are equal: the
//! destination holds exactly the source.
//!
//! The source is held to its verdict as well: on each of its shards, every
//! key the verdict could take only as a row's payload is one the rows'
//! payloads found. A source that reads otherwise than its verdict decided is
//! an error, never a verified destination.

use std::collections::BTreeMap;
use std::io;

use super::super::budget::Budget;
use super::super::diagnostics::{Diagnostics, Undecided};
use super::super::source_kv::{SourceKv, SourceParts, SourceValue};
use super::super::source072::PayloadRef;
use super::super::source072::plan::{IndexPlan, VectorPlan, plan_vectors};
use super::super::spill::{Sorter, sort_quota};
use super::super::{Destination, SourceLocks};
use super::{
    Carried, CurrentCarried, Opened, PrefixedKeys, Replayed, RoutedCarried, blob_v2_of, copy_key,
    destination_key, index_tenant, legacy_blob_parts, open_destination, replay_vectors,
    split_copy_key, storage, stream_error,
};
use crate::shard::{
    IndexGeneration, Record, ShardSet, payload_blob_key, payload_blob_of, payload_key,
    request_bytes, shard_for,
};

/// One index as the source decides it, and what it puts on each shard of
/// the destination.
struct Expected {
    /// A current index's generation; zero for a legacy one.
    generation: u128,
    dim: u32,
    /// A routed index's router epoch.
    routed: Option<u64>,
    /// Rows per destination shard, by the id's routing.
    rows: Vec<u64>,
    tombstones: u64,
    /// Rows carried with a payload; a routed index's copies replayed.
    payloads: u64,
    copies: u64,
    /// Shards of the destination that declare it, and the generation a
    /// legacy one is declared under there: one, the conversion's to choose.
    declared: usize,
    incarnation: Option<u128>,
    /// Rows of it on the destination shard being enumerated.
    held: u64,
    /// What the destination's files hold of it: one generation, rows and
    /// tombstones.
    back: (Option<u128>, u64, u64),
}

impl Expected {
    fn new(generation: u128, dim: u32, routed: Option<u64>, n: usize) -> Self {
        Self {
            generation,
            dim,
            routed,
            rows: vec![0; n],
            tombstones: 0,
            payloads: 0,
            copies: 0,
            declared: 0,
            incarnation: None,
            held: 0,
            back: (None, 0, 0),
        }
    }
}

/// The source's records a GET reaches, as the destination holds them: those
/// in the reserved namespace, those whose owner the declaration decided.
#[derive(Default)]
struct Records {
    carried: u64,
    reserved: u64,
    declared: u64,
}

/// Entries a node of a map holds at most.
const NODE_ENTRIES: usize = 11;

/// What the counts hold, for an index of each of `names` (one per index of
/// each shard: at least the distinct ones): per index its entry, in nodes at
/// least half full but the root, so at most twice the entries plus one
/// node; its name; its rows per shard. Per shard, the destination keys and
/// the source's payload keys.
/// `None` when it overflows: refused before anything is held.
fn counts_bytes<'a>(mut names: impl Iterator<Item = &'a str>, n: usize) -> Option<u64> {
    let entry = std::mem::size_of::<(String, Expected)>() as u64;
    let (indexes, name_bytes) = names.try_fold((0u64, 0u64), |(i, b), name| {
        Some((i.checked_add(1)?, b.checked_add(name.len() as u64)?))
    })?;
    let n = n as u64;
    let nodes = indexes
        .checked_mul(2)?
        .checked_add(NODE_ENTRIES as u64)?
        .checked_mul(entry)?;
    let per_index = indexes.checked_mul(n)?.checked_mul(8)?;
    nodes
        .checked_add(name_bytes)?
        .checked_add(per_index)?
        .checked_add(n.checked_mul(2 * 8)?)
}

/// The source read otherwise than its verdict decided.
fn disagree(what: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("the source reads otherwise than its verdict decided: {what}"),
    )
}

fn differs(
    wrong: &mut Diagnostics,
    what: impl FnOnce(&mut dyn std::fmt::Write) -> std::fmt::Result,
) -> io::Result<()> {
    wrong
        .record(Undecided::DestinationDiffers, what)
        .map_err(io::Error::other)
}

/// The credit of one point read: the request in flight, the record as read.
fn read_credit(budget: &Budget, record: usize) -> io::Result<crate::memory::MemoryReservation> {
    let bytes = (record as u64)
        .checked_mul(2)
        .and_then(|b| b.checked_add(request_bytes()));
    Ok(budget
        .charge_size("a record read back", bytes)
        .map_err(io::Error::other)?
        .into_reservation())
}

/// [`verify_carried`]'s findings alone.
#[cfg(test)]
pub(crate) async fn verify_streamed(
    locks: &SourceLocks,
    dest: &Destination,
    n: usize,
    prefixed: PrefixedKeys,
    budget: &Budget,
) -> io::Result<Diagnostics> {
    verify_carried(locks, dest, n, prefixed, budget)
        .await
        .map(|(wrong, _)| wrong)
}

/// The destination checked against the source as it stands, streamed: the
/// source's rows and records each read back from the destination, both
/// sides counted per shard and per index, no copy of the source held. With
/// the findings, what was carried, as the source's side counted it.
///
/// # Errors
/// I/O, a budget refusal (a [`super::Refusal`] inside), or a source that
/// reads otherwise than its verdict decided.
pub(crate) async fn verify_carried(
    locks: &SourceLocks,
    dest: &Destination,
    n: usize,
    prefixed: PrefixedKeys,
    budget: &Budget,
) -> io::Result<(Diagnostics, Carried)> {
    let mut wrong = Diagnostics::new(budget).map_err(io::Error::other)?;
    let plan = plan_vectors(locks, budget).map_err(stream_error)?;
    if let Some(d) = plan.defects.first() {
        return Err(disagree(super::DefectLine(d)));
    }
    let _counts = budget
        .charge_size(
            "the verification's counts",
            counts_bytes(plan.indexes.iter().map(|ix| ix.name.as_str()), n),
        )
        .map_err(io::Error::other)?;
    let mut expected = expect(locks, &plan, n)?;
    let (set, credit) = open_destination(dest.path(), n, true, budget).await?;
    let opened = Opened {
        set,
        _credit: credit,
    };
    let scratch = dest.path().parent().unwrap_or(dest.path());
    let result = against(
        &opened.set,
        locks,
        &plan,
        &mut expected,
        n,
        prefixed,
        budget,
        scratch,
        &mut wrong,
    )
    .await;
    opened
        .set
        .shutdown()
        .await
        .map_err(|e| io::Error::other(format!("closing the destination: {e:?}")))?;
    drop(opened);
    let records = result?;
    drop(plan);
    files(dest, &mut expected, budget, &mut wrong)?;
    let carried = carried(&expected, &records, prefixed);
    Ok((wrong, carried))
}

/// What was carried: every index, its rows and payloads (a routed row once),
/// the records a GET reaches, a current index's incarnation, a routed one's
/// copies collapsed.
fn carried(
    expected: &BTreeMap<String, Expected>,
    records: &Records,
    prefixed: PrefixedKeys,
) -> Carried {
    let count = |c: u64| usize::try_from(c).unwrap_or(usize::MAX);
    let rows = |e: &Expected| count(e.rows.iter().sum());
    Carried {
        indexes: expected.len(),
        rows: expected.values().map(rows).sum(),
        payloads: expected.values().map(|e| count(e.payloads)).sum(),
        kv: count(records.carried),
        reserved_kv: count(records.reserved),
        routed: expected
            .iter()
            .filter_map(|(name, e)| {
                let epoch = e.routed?;
                Some(RoutedCarried {
                    name: name.clone(),
                    epoch,
                    copies_collapsed: count(e.copies).saturating_sub(rows(e)),
                    ids: rows(e),
                })
            })
            .collect(),
        prefixed: (prefixed, count(records.declared)),
        current: expected
            .iter()
            .filter(|(_, e)| e.generation != 0)
            .map(|(name, e)| CurrentCarried {
                name: name.clone(),
                generation: e.generation,
                rows: rows(e),
                tombstones: count(e.tombstones),
            })
            .collect(),
    }
}

/// Each index of the plan as its verdict took it: one dim and generation on
/// every shard, a tenant named, not both routed and current.
fn expect(
    locks: &SourceLocks,
    plan: &VectorPlan,
    n: usize,
) -> io::Result<BTreeMap<String, Expected>> {
    let mut expected: BTreeMap<String, Expected> = BTreeMap::new();
    for ix in &plan.indexes {
        index_tenant(&ix.name).map_err(disagree)?;
        if let Some(e) = expected.get(&ix.name) {
            if e.dim != ix.dim || e.generation != ix.generation {
                return Err(disagree(format_args!(
                    "index {} has another dim or generation on shard-{}",
                    ix.name, ix.shard
                )));
            }
            continue;
        }
        let routed = match super::source072::read_router(locks, &ix.name, ix.dim)? {
            None => None,
            Some(Ok(router)) => Some(router.epoch),
            Some(Err(d)) => return Err(disagree(super::DefectLine(&d))),
        };
        if routed.is_some() && ix.generation != 0 {
            return Err(disagree(format_args!(
                "index {} is routed and current",
                ix.name
            )));
        }
        expected.insert(
            ix.name.clone(),
            Expected::new(ix.generation, ix.dim, routed, n),
        );
    }
    Ok(expected)
}

/// The passes over a destination a test opened itself, as
/// [`verify_streamed`] runs them, its counts made here; the files' pass is
/// not one of them.
#[cfg(test)]
pub(crate) async fn verify_open_streamed(
    s: &ShardSet,
    locks: &SourceLocks,
    scratch: &std::path::Path,
    n: usize,
    prefixed: PrefixedKeys,
    budget: &Budget,
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    let plan = plan_vectors(locks, budget).map_err(stream_error)?;
    let _counts = budget
        .charge_size(
            "the verification's counts",
            counts_bytes(plan.indexes.iter().map(|ix| ix.name.as_str()), n),
        )
        .map_err(io::Error::other)?;
    let mut expected = expect(locks, &plan, n)?;
    against(
        s,
        locks,
        &plan,
        &mut expected,
        n,
        prefixed,
        budget,
        scratch,
        wrong,
    )
    .await
    .map(drop)
}

/// The files' pass alone over `dest`, against the source's indexes with
/// nothing counted of them: every index with a row or a tombstone a
/// finding. What a test measures the pass with.
#[cfg(test)]
pub(crate) fn files_alone(
    locks: &SourceLocks,
    dest: &Destination,
    budget: &Budget,
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    let n = locks.shards().len();
    let plan = plan_vectors(locks, budget).map_err(stream_error)?;
    let _counts = budget
        .charge_size(
            "the verification's counts",
            counts_bytes(plan.indexes.iter().map(|ix| ix.name.as_str()), n),
        )
        .map_err(io::Error::other)?;
    let mut expected = expect(locks, &plan, n)?;
    drop(plan);
    files(dest, &mut expected, budget, wrong)
}

/// The passes over the open destination: routed rows, each source shard's
/// rows and records, then its enumeration.
#[allow(clippy::too_many_arguments)]
async fn against(
    s: &ShardSet,
    locks: &SourceLocks,
    plan: &VectorPlan,
    expected: &mut BTreeMap<String, Expected>,
    n: usize,
    prefixed: PrefixedKeys,
    budget: &Budget,
    scratch: &std::path::Path,
    wrong: &mut Diagnostics,
) -> io::Result<Records> {
    // Per source shard, the payload keys its rows found; per destination
    // shard, the keys the source puts there.
    let mut found = vec![0u64; n];
    let mut keys_on = vec![0u64; n];
    let tally = &mut Records::default();
    let routed: Vec<String> = expected
        .iter()
        .filter(|(_, e)| e.routed.is_some())
        .map(|(name, _)| name.clone())
        .collect();
    for name in &routed {
        let e = expected.get_mut(name).expect("expected above");
        routed_rows(
            s,
            locks,
            plan,
            name,
            e,
            budget,
            scratch,
            &mut found,
            &mut keys_on,
            wrong,
        )
        .await?;
    }
    // Each source shard's store opened a partition at a time, for the rows
    // whose payload key it holds and for its records.
    for shard in locks.shards() {
        let parts = SourceParts::measure(locks, shard, budget)
            .await
            .map_err(stream_error)?;
        let on: Vec<&IndexPlan> = plan
            .indexes
            .iter()
            .filter(|ix| ix.shard == shard && expected[&ix.name].routed.is_none())
            .collect();
        let mut payloads = 0u64;
        for part in 0..parts.count().map_err(stream_error)? {
            let kv = parts
                .open(locks, shard, part, budget)
                .await
                .map_err(stream_error)?;
            for ix in &on {
                let e = expected.get_mut(&ix.name).expect("expected above");
                rows(
                    s,
                    locks,
                    ix,
                    &kv,
                    e,
                    n,
                    budget,
                    scratch,
                    &mut found,
                    &mut keys_on,
                    wrong,
                )?;
            }
            payloads += records(
                s,
                &kv,
                shard,
                expected,
                n,
                prefixed,
                budget,
                scratch,
                &mut keys_on,
                tally,
                wrong,
            )?;
        }
        if payloads != found[shard] {
            return Err(disagree(format_args!(
                "shard-{shard} holds {payloads} keys only a row's payload can be, its rows' payloads {}",
                found[shard]
            )));
        }
    }
    enumerate(s, expected, n, &keys_on, budget, wrong).await?;
    Ok(std::mem::take(tally))
}

/// One row the source decides, read back from the destination.
#[allow(clippy::too_many_arguments)]
async fn row_back(
    s: &ShardSet,
    name: &str,
    id: u64,
    bits: &[u8],
    version: Option<u64>,
    payload: Option<&[u8]>,
    budget: &Budget,
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    let credit = read_credit(budget, bits.len() + payload.map_or(0, <[u8]>::len))?;
    let back = s
        .row_answered(name, id, credit)
        .await
        .map_err(|e| storage("reading a row back", e, budget.cap()))?;
    let Some(r) = back.value.as_deref() else {
        return differs(wrong, |w| {
            write!(w, "row {id} of {name}: its shard declares no such index")
        });
    };
    let same = r.vector.as_ref().is_some_and(|v| {
        v.len() * 4 == bits.len()
            && v.iter()
                .zip(bits.chunks_exact(4))
                .all(|(x, b)| x.to_bits().to_le_bytes() == b)
    });
    if !same {
        differs(wrong, |w| {
            write!(w, "row {id} of {name} reads back different")
        })?;
    }
    if let Some(v) = version.filter(|v| *v != r.version) {
        differs(wrong, |w| {
            write!(
                w,
                "row {id} of {name} has version {}, the source's {v}",
                r.version
            )
        })?;
    }
    if r.payload.as_deref() != payload {
        differs(wrong, |w| {
            write!(w, "the payload of row {id} of {name} reads back different")
        })?;
    }
    Ok(())
}

/// One tombstone of a current index, read back: no live row, its version.
async fn tombstone_back(
    s: &ShardSet,
    name: &str,
    id: u64,
    version: u64,
    budget: &Budget,
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    let back = s
        .row_answered(name, id, read_credit(budget, 0)?)
        .await
        .map_err(|e| storage("reading a tombstone back", e, budget.cap()))?;
    match back.value.as_deref() {
        None => differs(wrong, |w| {
            write!(
                w,
                "a tombstone of {id} of {name}: its shard declares no such index"
            )
        }),
        Some(r) if r.vector.is_some() => differs(wrong, |w| {
            write!(w, "{id} of {name} is live, the source's a tombstone")
        }),
        Some(r) if r.version != version => differs(wrong, |w| {
            write!(
                w,
                "the tombstone of {id} of {name} has version {}, the source's {version}",
                r.version
            )
        }),
        Some(_) => Ok(()),
    }
}

/// A row's payload on its source shard: at the 0.7 key for a legacy index,
/// at its version's blob for a current one unless its log cleared it. A
/// blob its log declares is there, at the row's version.
fn payload_of(
    kv: &SourceKv,
    ix: &IndexPlan,
    id: u64,
    version: u64,
    declared: Option<PayloadRef>,
    budget: &Budget,
) -> io::Result<Option<SourceValue>> {
    if ix.generation != 0 && declared == Some(PayloadRef::Cleared) {
        return Ok(None);
    }
    let key = row_payload_key(ix, id, version)?;
    let value = kv.value(&key, budget).map_err(stream_error)?;
    if let Some(PayloadRef::Blob(v)) = declared
        && (v != version || value.is_none())
    {
        return Err(disagree(format_args!(
            "row {id} of {}: its log declares a payload at version {v}, none there",
            ix.name
        )));
    }
    Ok(value)
}

/// Where row `id` of `ix` at `version` keeps its payload on its source
/// shard, whether or not it has one: the partition holding this key reads
/// the row.
fn row_payload_key(ix: &IndexPlan, id: u64, version: u64) -> io::Result<Vec<u8>> {
    let tenant = index_tenant(&ix.name).map_err(disagree)?;
    Ok(match ix.generation {
        0 => payload_key(tenant, &ix.name, id),
        g => payload_blob_key(tenant, IndexGeneration::new(g), &ix.name, id, version),
    })
}

/// The longest payload record of index `name`'s rows on `kv`, legacy or
/// current.
fn largest_payload(kv: &SourceKv, name: &str) -> u64 {
    let mut largest = 0u64;
    kv.for_each_key(|key| {
        if legacy_blob_parts(key).is_some_and(|(_, of, _)| of == name)
            || blob_v2_of(key).is_some_and(|(_, _, of, _, _)| of == name)
        {
            largest = largest.max(kv.record_size(key).map_or(0, u64::from));
        }
    });
    largest
}

/// One index of one source shard, hash-placed: each row on the shard its id
/// routes to, read back; each tombstone read back.
#[allow(clippy::too_many_arguments)]
fn rows(
    s: &ShardSet,
    locks: &SourceLocks,
    ix: &IndexPlan,
    kv: &SourceKv,
    e: &mut Expected,
    n: usize,
    budget: &Budget,
    scratch: &std::path::Path,
    found: &mut [u64],
    keys_on: &mut [u64],
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    let handle = tokio::runtime::Handle::current();
    let mut defects = super::super::source072::stream::Defects::default();
    // A row's payload key, one at a time, at most a current blob key.
    let _key = budget
        .charge_size("a payload's key", crate::shard::blob_key_bytes(&ix.name))
        .map_err(io::Error::other)?;
    // Beside the replay's sort: what reads it full, then, while its merge
    // hands rows on, a row's buffer, its payload as read and its read back.
    let width = (ix.dim as u64).checked_mul(4);
    let payload = largest_payload(kv, &ix.name);
    let row = width.and_then(|w| {
        let back = w
            .checked_add(payload)?
            .checked_mul(2)?
            .checked_add(request_bytes())?
            .checked_add(crate::shard::request_tasks_bytes(1)?)?;
        w.checked_add(payload.checked_mul(2)?)?.checked_add(back)
    });
    let memory = super::super::classify::replay_memory();
    let others = super::super::writer::replay_reading_bytes(memory.window, ix.dim as usize)
        .zip(row)
        .map(|(reading, row)| reading.max(row))
        .ok_or_else(|| {
            io::Error::other(super::super::budget::Refusal::Overflow {
                what: "the verification's replay".into(),
            })
        })?;
    let sort = sort_quota(
        budget,
        "the verification's replay sort",
        memory.sort,
        1,
        others,
        super::super::source072::plan::FACT_MAX,
    )
    .map_err(io::Error::other)?;
    let memory = super::super::source072::plan::ReplayMemory { sort, ..memory };
    tokio::task::block_in_place(|| {
        replay_vectors(
            locks,
            ix,
            budget,
            scratch,
            memory,
            &mut defects,
            |id, replayed| {
                if shard_for(&id.to_le_bytes(), n) != ix.shard {
                    return Err(disagree(format_args!(
                        "{id} of {} is on shard-{}, where no read of it goes",
                        ix.name, ix.shard
                    )));
                }
                let version = match &replayed {
                    Replayed::Live { version, .. } => *version,
                    Replayed::Tombstone(version) => *version,
                };
                if !kv.holds(&row_payload_key(ix, id, version)?) {
                    return Ok(());
                }
                match replayed {
                    Replayed::Live {
                        version,
                        payload,
                        bits,
                    } => {
                        let value = payload_of(kv, ix, id, version, payload, budget)?;
                        if value.is_some() {
                            found[ix.shard] += 1;
                            keys_on[ix.shard] += 1;
                            e.payloads += 1;
                        }
                        e.rows[ix.shard] += 1;
                        let current = (ix.generation != 0).then_some(version);
                        handle.block_on(row_back(
                            s,
                            &ix.name,
                            id,
                            bits,
                            current,
                            value.as_ref().map(SourceValue::bytes),
                            budget,
                            wrong,
                        ))
                    }
                    Replayed::Tombstone(version) => {
                        e.tombstones += 1;
                        handle.block_on(tombstone_back(s, &ix.name, id, version, budget, wrong))
                    }
                }
            },
        )
    })?;
    match defects.first() {
        Some(d) => Err(disagree(super::DefectLine(d))),
        None => Ok(()),
    }
}

/// A routed index: every copy, its bits and payload as its own shard holds
/// them, through an external sort by id; each id's copies the same byte for
/// byte, its one row read back from the shard its id routes to.
#[allow(clippy::too_many_arguments)]
async fn routed_rows(
    s: &ShardSet,
    locks: &SourceLocks,
    plan: &VectorPlan,
    name: &str,
    e: &mut Expected,
    budget: &Budget,
    scratch: &std::path::Path,
    found: &mut [u64],
    keys_on: &mut [u64],
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    let indexes: Vec<&IndexPlan> = plan.indexes.iter().filter(|ix| ix.name == name).collect();
    let tenant = index_tenant(name).map_err(disagree)?;
    let dim = usize::try_from(e.dim).map_err(io::Error::other)?;
    let (mut largest, mut opening) = (0u64, 0u64);
    for ix in &indexes {
        let parts = SourceParts::measure(locks, ix.shard, budget)
            .await
            .map_err(stream_error)?;
        for part in 0..parts.count().map_err(stream_error)? {
            let kv = parts
                .open(locks, ix.shard, part, budget)
                .await
                .map_err(stream_error)?;
            opening = opening.max(kv.admitted());
            kv.for_each_key(|key| {
                if legacy_blob_parts(key).is_some_and(|(_, of, _)| of == name) {
                    largest = largest.max(kv.record_size(key).map_or(0, u64::from));
                }
            });
        }
    }
    let bounds =
        super::super::writer::routed_bounds(name.len(), dim, largest).ok_or_else(|| {
            io::Error::other(format!("a copy's record of routed index {name} overflows"))
        })?;
    // The copies' sort and each replay's, alive together, share the phase's
    // quota. Beside them: the copy's record and keys, each source shard as
    // it opens, then what reads a replay full, or a row's buffer and its
    // payload as read, or, once the replays are done, the first copy and
    // its read back.
    let memory = super::super::classify::replay_memory();
    let others = super::super::writer::replay_reading_bytes(memory.window, dim)
        .and_then(|reading| {
            let width = bounds.width as u64;
            let record = bounds.record as u64;
            let row = width.checked_add(largest.checked_mul(2)?)?;
            let back = record
                .checked_add(
                    width
                        .checked_add(largest)?
                        .checked_mul(2)?
                        .checked_add(request_bytes())?,
                )?
                .checked_add(crate::shard::request_tasks_bytes(1)?)?;
            record
                .checked_add(2 * name.len() as u64 + 64)?
                .checked_add(opening)?
                .checked_add(reading.max(row).max(back))
        })
        .ok_or_else(|| {
            io::Error::other(super::super::budget::Refusal::Overflow {
                what: "the verification's routed copies".into(),
            })
        })?;
    let max = bounds.sorted.max(super::super::source072::plan::FACT_MAX);
    let share = sort_quota(
        budget,
        "the verification's routed sorts",
        super::super::classify::sort_charge(),
        2,
        others,
        max,
    )
    .map_err(io::Error::other)?;
    let replay = super::super::source072::plan::ReplayMemory {
        sort: share,
        ..memory
    };
    let mut sorter = Sorter::new(budget, scratch, share, bounds.sorted)
        .map_err(super::super::classify::spill)?;
    let record_charge = budget
        .charge("a routed copy's record", bounds.record as u64)
        .map_err(io::Error::other)?;
    // A copy's key and its payload's, one at a time.
    let _keys = budget
        .charge("a routed copy's keys", (2 * name.len() + 64) as u64)
        .map_err(io::Error::other)?;
    let mut record: Vec<u8> = Vec::with_capacity(bounds.record);
    for ix in &indexes {
        // A partition at a time, each copy read in the one holding its
        // payload key.
        let parts = SourceParts::measure(locks, ix.shard, budget)
            .await
            .map_err(stream_error)?;
        for part in 0..parts.count().map_err(stream_error)? {
            let kv = parts
                .open(locks, ix.shard, part, budget)
                .await
                .map_err(stream_error)?;
            let mut defects = super::super::source072::stream::Defects::default();
            tokio::task::block_in_place(|| {
                replay_vectors(
                    locks,
                    ix,
                    budget,
                    scratch,
                    replay,
                    &mut defects,
                    |id, replayed| {
                        if !kv.holds(&payload_key(tenant, name, id)) {
                            return Ok(());
                        }
                        let Replayed::Live { bits, .. } = replayed else {
                            return Err(disagree(format_args!(
                                "a tombstone of {id} of routed index {name}"
                            )));
                        };
                        if !bounds.fits(bits.len(), None) {
                            return Err(disagree(format_args!(
                                "row {id} of {name} on shard-{} is {} bytes wide",
                                ix.shard,
                                bits.len()
                            )));
                        }
                        record.clear();
                        record.extend_from_slice(bits);
                        match kv
                            .value(&payload_key(tenant, name, id), budget)
                            .map_err(stream_error)?
                        {
                            None => record.push(0),
                            Some(held) if !bounds.fits(bits.len(), Some(held.bytes().len())) => {
                                return Err(disagree(format_args!(
                                    "a payload of routed index {name} past the largest its shards held"
                                )));
                            }
                            Some(held) => {
                                found[ix.shard] += 1;
                                record.push(1);
                                record.extend_from_slice(held.bytes());
                            }
                        }
                        e.copies += 1;
                        sorter
                            .push(&copy_key(name, id, ix.shard), &record)
                            .map_err(super::super::classify::spill)
                    },
                )
            })?;
            if let Some(d) = defects.first() {
                return Err(disagree(super::DefectLine(d)));
            }
        }
    }
    drop((record, record_charge));
    let first_charge = budget
        .charge("a routed row's first copy", bounds.record as u64)
        .map_err(io::Error::other)?;
    let mut first: Vec<u8> = Vec::with_capacity(bounds.record);
    let mut group: Option<u64> = None;
    let mut merge = sorter.finish().map_err(super::super::classify::spill)?;
    while let Some(r) = merge.next() {
        let (k, v) = r?;
        let (_, id, _) = split_copy_key(k)
            .ok_or_else(|| io::Error::other("a copy record that does not read"))?;
        if group == Some(id) {
            if v != first.as_slice() {
                return Err(disagree(format_args!(
                    "copies of row {id} of {name} differ"
                )));
            }
            continue;
        }
        if let Some(done) = group {
            routed_back(
                s,
                name,
                done,
                &first,
                bounds.width,
                e,
                keys_on,
                budget,
                wrong,
            )
            .await?;
        }
        first.clear();
        first.extend_from_slice(v);
        group = Some(id);
    }
    if let Some(done) = group {
        routed_back(
            s,
            name,
            done,
            &first,
            bounds.width,
            e,
            keys_on,
            budget,
            wrong,
        )
        .await?;
    }
    merge.close()?;
    drop((first, first_charge));
    Ok(())
}

/// A routed row's one record, its first copy's (bits, payload mark,
/// payload), counted where its id routes and read back from there.
#[allow(clippy::too_many_arguments)]
async fn routed_back(
    s: &ShardSet,
    name: &str,
    id: u64,
    record: &[u8],
    width: usize,
    e: &mut Expected,
    keys_on: &mut [u64],
    budget: &Budget,
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    let on = shard_for(&id.to_le_bytes(), keys_on.len());
    let payload = (record.get(width) == Some(&1)).then(|| &record[width + 1..]);
    e.rows[on] += 1;
    e.payloads += u64::from(payload.is_some());
    keys_on[on] += u64::from(payload.is_some());
    row_back(s, name, id, &record[..width], None, payload, budget, wrong).await
}

/// Whether the verdict can take `key`, on source shard `shard`, only as a
/// row's payload: a key no GET reaches, a 0.8 payload key of an index of the
/// source, or a 0.7 one of a current or routed index, of another tenant, or
/// on the shard of the row it names.
fn payload_only(key: &[u8], shard: usize, n: usize, expected: &BTreeMap<String, Expected>) -> bool {
    if shard_for(key, n) != shard {
        return true;
    }
    if let Some((_, _, name, _, _)) = blob_v2_of(key) {
        return expected.contains_key(name);
    }
    legacy_blob_parts(key).is_some_and(|(tenant, name, id)| {
        expected.get(name).is_some_and(|e| {
            e.generation != 0
                || e.routed.is_some()
                || index_tenant(name).is_ok_and(|t| t != tenant)
                || shard_for(&id.to_le_bytes(), n) == shard
        })
    })
}

/// Whether `key`, kept whole at `to`, is a 0.8 payload key of an index of
/// the source: one record of the destination, a row's payload there, read
/// back and counted by the rows' pass - or, no row's, a key only a payload
/// can be, which [`payload_only`] counts.
fn own_payload(key: &[u8], to: &[u8], expected: &BTreeMap<String, Expected>) -> bool {
    to == key && blob_v2_of(key).is_some_and(|(_, _, name, _, _)| expected.contains_key(name))
}

/// Source shard `shard`'s records `kv` holds, in key order through an
/// external sort: each a GET reaches read back at its destination key,
/// refused if that key is a destination row's payload. The keys only a
/// payload could be are counted, for the shard's rows' payloads to match.
#[allow(clippy::too_many_arguments)]
fn records(
    s: &ShardSet,
    kv: &SourceKv,
    shard: usize,
    expected: &BTreeMap<String, Expected>,
    n: usize,
    prefixed: PrefixedKeys,
    budget: &Budget,
    scratch: &std::path::Path,
    keys_on: &mut [u64],
    tally: &mut Records,
    wrong: &mut Diagnostics,
) -> io::Result<u64> {
    let cap = budget.cap();
    let (mut longest, mut value) = (0usize, 0u64);
    kv.for_each_key(|k| {
        longest = longest.max(k.len());
        value = value.max(kv.record_size(k).map_or(0, u64::from));
    });
    // Beside the sort while its merge reads each record back: its
    // destination key, its value as read, and the larger read back, the
    // record's or a payload's row's.
    let to = (longest as u64).checked_add(skeg_core::keyspace::OWNER_LEN as u64);
    let width = expected
        .values()
        .map(|e| e.dim as u64 * 4)
        .max()
        .unwrap_or(0);
    let others = to
        .and_then(|to| {
            let record = to.checked_add(value)?.checked_mul(2)?;
            let row = width.checked_add(value)?.checked_mul(2)?;
            to.checked_add(value.checked_mul(2)?)?
                .checked_add(record.max(row))?
                .checked_add(request_bytes())?
                .checked_add(crate::shard::request_tasks_bytes(1)?)
        })
        .ok_or_else(|| {
            io::Error::other(super::super::budget::Refusal::Overflow {
                what: "the verification's records".into(),
            })
        })?;
    let sort = sort_quota(
        budget,
        "the verification's sort of records",
        super::super::classify::sort_charge(),
        1,
        others,
        longest as u64,
    )
    .map_err(io::Error::other)?;
    let mut sorter = Sorter::new(budget, scratch, sort, longest as u64)
        .map_err(super::super::classify::spill)?;
    let mut failed = None;
    kv.for_each_key(|k| {
        if failed.is_none()
            && let Err(e) = sorter.push(k, &[])
        {
            failed = Some(e);
        }
    });
    if let Some(e) = failed {
        return Err(super::super::classify::spill(e));
    }
    let mut merge = sorter.finish().map_err(super::super::classify::spill)?;
    // A record's destination key, one at a time.
    let _to = budget
        .charge(
            "a record's destination key",
            (longest + skeg_core::keyspace::OWNER_LEN) as u64,
        )
        .map_err(io::Error::other)?;
    let mut payloads = 0u64;
    let handle = tokio::runtime::Handle::current();
    tokio::task::block_in_place(|| -> io::Result<()> {
        while let Some(r) = merge.next() {
            let (key, _) = r?;
            payloads += u64::from(payload_only(key, shard, n, expected));
            if shard_for(key, n) != shard {
                continue;
            }
            let to = destination_key(key, prefixed)
                .ok_or_else(|| disagree("a key whose owner is undeclared"))?;
            tally.carried += 1;
            tally.reserved += u64::from(crate::shard::is_reserved_key(&to));
            tally.declared += u64::from(destination_key(key, PrefixedKeys::Undeclared).is_none());
            if own_payload(key, &to, expected) {
                continue;
            }
            let held = kv
                .value(key, budget)
                .map_err(stream_error)?
                .ok_or_else(|| io::Error::other("a listed key has no value"))?;
            let value = held.bytes();
            keys_on[shard_for(&to, n)] += 1;
            let back = handle
                .block_on(s.get_answered(&to, read_credit(budget, to.len() + value.len())?))
                .map_err(|e| storage("reading a KV record back", e, cap))?;
            if back.value.as_deref() != Some(value) {
                differs(wrong, |w| w.write_str("a KV record reads back different"))?;
            }
            drop(back);
            // One key, two writes: refused by name, never settled by whichever
            // came last.
            if let Some((tenant, generation, name, id, version)) = payload_blob_of(&to)
                && expected.contains_key(name)
                && index_tenant(name).is_ok_and(|t| t == tenant)
            {
                let back = handle
                    .block_on(s.row_answered(
                        name,
                        id,
                        read_credit(budget, expected[name].dim as usize * 4 + value.len())?,
                    ))
                    .map_err(|e| storage("reading a row back", e, cap))?;
                let held = back.value.as_deref().is_some_and(|r| {
                    r.vector.is_some() && r.generation == generation && r.version == version
                });
                if held {
                    differs(wrong, |w| {
                        write!(
                            w,
                            "a KV record and the payload of row {id} of {name} have one destination key"
                        )
                    })?;
                }
            }
        }
        Ok(())
    })?;
    merge.close()?;
    Ok(payloads)
}

/// The destination enumerated shard by shard, in windows: declarations,
/// rows and keys each where they belong, and as many as the source puts
/// there.
async fn enumerate(
    s: &ShardSet,
    expected: &mut BTreeMap<String, Expected>,
    n: usize,
    keys_on: &[u64],
    budget: &Budget,
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    let cap = budget.cap();
    let records = super::window_records();
    let largest = expected
        .values()
        .map(|e| e.dim as usize * 4)
        .max()
        .unwrap_or(0);
    let mut bytes = super::WINDOW_BYTES.max(largest.saturating_mul(2));
    #[allow(clippy::needless_range_loop)] // `at` is the shard asked, not only an index
    for at in 0..n {
        let mut keys = 0u64;
        let mut cursor = crate::shard::Cursor::start();
        loop {
            let asked = crate::shard::window_bytes(records, bytes)
                .and_then(|w| w.checked_add(request_bytes()));
            let held = budget
                .charge_size("a window of the destination's enumeration", asked)
                .map_err(io::Error::other)?;
            let mut window = s
                .contents_window(at, cursor.clone(), records, bytes, held.into_reservation())
                .await
                .map_err(|e| storage("listing the destination", e, cap))?;
            #[cfg(test)]
            super::answered(window.records.len());
            for record in std::mem::take(&mut window.records) {
                match record {
                    Record::Index { name, generation } => match expected.get_mut(&name) {
                        None => differs(wrong, |w| {
                            write!(w, "index {name} on shard-{at}, the source has none")
                        })?,
                        Some(e) => {
                            e.declared += 1;
                            // A current index under the source's; a legacy
                            // one under the one generation its conversion
                            // chose, the first shard's.
                            let want = if e.generation != 0 {
                                e.generation
                            } else {
                                *e.incarnation.get_or_insert(generation)
                            };
                            if want != generation {
                                differs(wrong, |w| {
                                    write!(
                                        w,
                                        "index {name} has generation {generation:#x} on shard-{at}, {want:#x} expected"
                                    )
                                })?;
                            }
                        }
                    },
                    Record::Row { index, id, .. } => {
                        if shard_for(&id.to_le_bytes(), n) != at {
                            differs(wrong, |w| {
                                write!(
                                    w,
                                    "row {id} of {index} is on shard-{at}, not on the shard its id routes to"
                                )
                            })?;
                        }
                        match expected.get_mut(&index) {
                            Some(e) => e.held += 1,
                            None => differs(wrong, |w| {
                                write!(
                                    w,
                                    "row {id} of {index} on shard-{at}, the source has no such index"
                                )
                            })?,
                        }
                    }
                    Record::Key(key) => {
                        keys += 1;
                        let placed = shard_for(&key, n) == at
                            || payload_blob_of(&key)
                                .is_some_and(|(.., id, _)| shard_for(&id.to_le_bytes(), n) == at);
                        if !placed {
                            differs(wrong, |w| {
                                write!(w, "a key on shard-{at}, not on the shard it routes to")
                            })?;
                        }
                    }
                }
            }
            match window.next {
                crate::shard::Next::More(next) => cursor = next,
                crate::shard::Next::End => break,
                crate::shard::Next::Oversize(need) => {
                    bytes = usize::try_from(need).map_err(|_| {
                        io::Error::other("a record of the destination larger than memory")
                    })?;
                }
            }
        }
        for (name, e) in expected.iter_mut() {
            let held = std::mem::take(&mut e.held);
            if held != e.rows[at] {
                differs(wrong, |w| {
                    write!(
                        w,
                        "{name}: {held} live rows on shard-{at}, the source {}",
                        e.rows[at]
                    )
                })?;
            }
        }
        if keys != keys_on[at] {
            differs(wrong, |w| {
                write!(w, "{keys} keys on shard-{at}, the source's {}", keys_on[at])
            })?;
        }
    }
    for (name, e) in expected.iter() {
        if e.declared != n {
            differs(wrong, |w| {
                write!(
                    w,
                    "index {name} is declared on {} of {n} shards",
                    e.declared
                )
            })?;
        }
    }
    Ok(())
}

/// The destination's files read by the independent reader, not the engine:
/// per index one generation on every shard - a current one's the source's -,
/// its rows and tombstones on the shard its id routes to, as many as the
/// source's.
fn files(
    dest: &Destination,
    expected: &mut BTreeMap<String, Expected>,
    budget: &Budget,
    wrong: &mut Diagnostics,
) -> io::Result<()> {
    use super::super::fold::IdState;
    use super::super::source072::plan::{Decided, replay_index};
    use super::super::source072::stream::StreamError;
    // Its names on every shard, and the reader's own buffers, taken first.
    let structures = expected
        .keys()
        .map(|name| (name.len() as u64).saturating_add(super::REGISTRY_ENTRY))
        .fold(0u64, u64::saturating_add)
        .saturating_mul(super::dest_shards(dest)? as u64 + 1)
        .saturating_add(super::REPLAY_FIXED);
    let _structures = budget
        .charge("the destination's files listed", structures)
        .map_err(io::Error::other)?;
    let locks = crate::convert::lock_reopened(dest.path())?;
    let n = locks.shards().len();
    let scratch = dest.path().parent().unwrap_or(dest.path());
    let plan = plan_vectors(&locks, budget).map_err(stream_error)?;
    for d in &plan.defects {
        differs(wrong, |w| {
            write!(
                w,
                "the destination reads back damaged: {}",
                super::DefectLine(d)
            )
        })?;
    }
    // Per index: one generation, then its rows and tombstones.
    let mut defects = super::super::source072::stream::Defects::default();
    for ix in &plan.indexes {
        let Some(e) = expected.get_mut(&ix.name) else {
            continue;
        };
        let (name, entry) = (&ix.name, &mut e.back);
        if *entry.0.get_or_insert(ix.generation) != ix.generation {
            differs(wrong, |w| {
                write!(w, "index {name} reads back under two generations")
            })?;
        }
        let elsewhere = |id: u64| shard_for(&id.to_le_bytes(), n) != ix.shard;
        // Beside this replay's sort: what reads it full, nothing else.
        let memory = super::super::classify::replay_memory();
        let reading = super::super::writer::replay_reading_bytes(memory.window, ix.dim as usize)
            .ok_or_else(|| {
                io::Error::other(super::super::budget::Refusal::Overflow {
                    what: "the files' replay".into(),
                })
            })?;
        let sort = sort_quota(
            budget,
            "the files' replay sort",
            memory.sort,
            1,
            reading,
            super::super::source072::plan::FACT_MAX,
        )
        .map_err(io::Error::other)?;
        let memory = super::super::source072::plan::ReplayMemory { sort, ..memory };
        replay_index(
            &locks,
            ix,
            budget,
            scratch,
            memory,
            &mut defects,
            |id, decided| {
                let what = match decided {
                    Decided::Versioned(IdState { live: Some(_), .. }) => {
                        entry.1 += 1;
                        "row"
                    }
                    Decided::Versioned(IdState {
                        tombstone: Some(_), ..
                    }) => {
                        entry.2 += 1;
                        "tombstone"
                    }
                    Decided::Legacy(_) | Decided::Versioned(_) => return Ok(()),
                };
                if elsewhere(id) {
                    return differs(wrong, |w| {
                        write!(
                            w,
                            "index {name}: {what} {id} reads back on shard-{}",
                            ix.shard
                        )
                    })
                    .map_err(StreamError::Io);
                }
                Ok(())
            },
        )
        .map_err(stream_error)?;
        for d in defects.iter() {
            differs(wrong, |w| {
                write!(
                    w,
                    "the destination reads back damaged: {}",
                    super::DefectLine(d)
                )
            })?;
        }
        defects.clear();
    }
    for (name, e) in expected.iter() {
        let (generation, rows, tombstones) = e.back;
        if e.generation != 0 && generation != Some(e.generation) {
            differs(wrong, |w| {
                write!(
                    w,
                    "index {name} reads back under generation {generation:x?}, the source's {:#x}",
                    e.generation
                )
            })?;
        }
        if rows != e.rows.iter().sum::<u64>() || tombstones != e.tombstones {
            differs(wrong, |w| {
                write!(
                    w,
                    "index {name}: {rows} rows and {tombstones} tombstones read back, the source's {} and {}",
                    e.rows.iter().sum::<u64>(),
                    e.tombstones
                )
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tenant's 0.8 payload key kept whole is the row's payload, not a
    /// record beside it; one given an owner, or another key, is a record.
    #[test]
    fn a_payload_key_kept_whole_is_its_rows_payload() {
        let tenant = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        let hex: String = tenant
            .to_le_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let name = format!("{hex}::docs");
        let expected = BTreeMap::from([(name.clone(), Expected::new(7, 4, None, 2))]);
        let key = payload_blob_key(tenant, IndexGeneration::new(7), &name, 1, 1);
        assert!(own_payload(
            &key,
            &destination_key(&key, PrefixedKeys::Tenant).unwrap(),
            &expected
        ));
        assert!(
            !own_payload(
                &key,
                &destination_key(&key, PrefixedKeys::Anonymous).unwrap(),
                &expected
            ),
            "given an owner"
        );
        let other = payload_blob_key(tenant, IndexGeneration::new(7), "other", 1, 1);
        assert!(
            !own_payload(&other, &other, &expected),
            "of no index of the source"
        );
        assert!(!own_payload(b"k", b"k", &expected), "a user's record");
    }

    /// Counts whose size overflows are refused, not wrapped into a small
    /// charge: the shards or the names past what a count can say.
    #[test]
    fn counts_past_what_a_size_can_say_are_refused() {
        assert_eq!(
            counts_bytes(["docs"].into_iter(), usize::MAX),
            None,
            "shards"
        );
        assert_eq!(
            counts_bytes(["docs"; 3].into_iter(), usize::MAX / 8),
            None,
            "indexes per shard"
        );
        assert!(counts_bytes(["docs"].into_iter(), 8).is_some_and(|b| b > 0));
        let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
        assert!(
            budget
                .charge_size(
                    "the verification's counts",
                    counts_bytes(["docs"].into_iter(), usize::MAX)
                )
                .is_err()
        );
        assert_eq!(budget.reserved(), 0);
    }

    /// The counts, built as the verification builds them - one index at a
    /// time, then the per-shard counts - hold no more than `counts_bytes`
    /// at any allocation: across node boundaries, long names, many indexes.
    #[test]
    fn the_counts_hold_no_more_than_their_credit() {
        for (names, len) in [
            (1usize, 4usize),
            (5, 4),
            (6, 4),
            (11, 40),
            (12, 40),
            (64, 4),
            (300, 200),
            (2000, 12),
        ] {
            let n = 8;
            let all: Vec<String> = (0..names).map(|i| format!("{i:0len$}")).collect();
            let g = crate::memory::MemoryGovernor::unlimited_for_tests();
            let credit = g
                .try_reserve(counts_bytes(all.iter().map(String::as_str), n).unwrap())
                .unwrap();
            let mut held = None;
            let excess = crate::counting_allocator::excess_over(&g, || {
                let mut expected = BTreeMap::new();
                for name in &all {
                    expected.insert(name.clone(), Expected::new(0, 8, None, n));
                }
                held = Some((expected, vec![0u64; n], vec![0u64; n]));
            });
            drop((held, credit));
            assert_eq!(
                excess,
                0,
                "{names} names of {len} bytes: {excess} bytes past {:?}",
                counts_bytes(all.iter().map(String::as_str), n)
            );
        }
    }
}
