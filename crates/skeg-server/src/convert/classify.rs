// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Streamed verdict on the source's keys against the rows its indexes keep.
//! Keys come from each shard's index: no key list, no value except a routed
//! row's payload (read for its digest). A payload-shaped key is joined with
//! its row's copies by one external sort on (index, id). Undecided goes to
//! the run's diagnostics. Decisions match the whole read word for word.
//!
//! A row fact is a copy with its shard. A copy off its shard is already
//! undecided and speaks for no other.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use super::SourceLocks;
use super::budget::Budget;
use super::copy::{blob_of, blob_v2_of, index_tenant};
use super::diagnostics::{Diagnostics, Undecided};
use super::source_kv::SourceParts;
use super::source072::PayloadRef;
use super::spill::{Sorter, SpillError};
use crate::shard::shard_for;

/// Sort buffer, bytes, before it spills.
const SORT: u64 = 16 << 20;

/// A sort charge small enough that a small store spills: tests of the
/// verdict's memory then do not depend on how full a buffer is.
#[cfg(test)]
pub(crate) static SMALL_SORTS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// The small sort's charge; a test whose records need more sets it.
#[cfg(test)]
pub(crate) static SMALL_SORT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(64 << 10);

/// What a classifier was handed, recorded on this thread while a test
/// asks for it: what a bridge compares with an independent specification.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Handed {
    Row {
        name: String,
        id: u64,
        shard: usize,
        version: u64,
        routed: bool,
        declared: Option<PayloadRef>,
    },
    OffRow {
        name: String,
        id: u64,
        shard: usize,
    },
    OffTombstone {
        name: String,
        id: u64,
        shard: usize,
    },
    Excluded {
        name: String,
        shard: usize,
    },
}

#[cfg(test)]
thread_local! {
    /// `Some` while recording: every fact and exclusion handed, in order.
    pub(crate) static HANDED: std::cell::RefCell<Option<Vec<Handed>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn handed(f: impl FnOnce() -> Handed) {
    HANDED.with(|h| {
        if let Some(v) = h.borrow_mut().as_mut() {
            v.push(f());
        }
    });
}

pub(crate) fn sort_charge() -> u64 {
    #[cfg(test)]
    if SMALL_SORTS.load(std::sync::atomic::Ordering::Acquire) {
        return SMALL_SORT.load(std::sync::atomic::Ordering::Acquire);
    }
    SORT
}

/// What a replay feeding the verdict may hold.
pub(crate) fn replay_memory() -> super::source072::plan::ReplayMemory {
    #[cfg(test)]
    if SMALL_SORTS.load(std::sync::atomic::Ordering::Acquire) {
        return super::source072::plan::ReplayMemory {
            sort: SMALL_SORT.load(std::sync::atomic::Ordering::Acquire),
            ..super::writer::REPLAY
        };
    }
    super::writer::REPLAY
}

/// The indexes' rows as maps hold them, routed or not, and where each
/// routed row's copies are: what a test classifies against.
#[cfg(test)]
pub(crate) struct Kept<'a> {
    pub indexes: &'a BTreeMap<String, super::copy::SourceIndex>,
    pub routed: &'a BTreeSet<String>,
    pub copies: &'a BTreeMap<(String, u64), Vec<usize>>,
}

/// What the join knows of the indexes: each one's generation and which are
/// routed - never their rows.
pub(crate) struct Meta<'a> {
    pub generations: BTreeMap<&'a str, u128>,
    /// An index's dim, by name: what its rows' caches cost. Read from what
    /// the caller already holds, so nothing is made for it.
    pub dim: &'a (dyn Fn(&str) -> Option<u32> + Sync),
    pub routed: &'a BTreeSet<String>,
}

pub(crate) fn spill(e: SpillError) -> io::Error {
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
/// A row a replay holds off the shard that reads it: said, never a row.
const OFF_ROW: u8 = 2;
/// A tombstone a replay holds off the shard that writes it: said.
const OFF_TOMBSTONE: u8 = 3;

/// The verification's charge beside what it asks for: the shard's directory
/// and the one segment open at a time.
const VERIFYING_FIXED: u64 = 4 << 10;
/// The sort joining a shard's records' starts with its snapshot's entries.
const BOUNDARIES_SORT: u64 = 4 << 20;
const START: u8 = 0;
const ENTRY: u8 = 1;

/// A shard's verification, with the charge that covers it: the report goes
/// first.
struct Checked {
    verified: skeg_core::verify::Verified,
    _charge: super::budget::Charge,
}

/// The records' starts and the snapshot's entries, sorted by place: each
/// entry after the start it names, if any.
struct Joined(Option<Sorter>);

fn place(segment: u16, offset: u64, tag: u8, ordinal: u64) -> [u8; 19] {
    let mut k = [0u8; 19];
    k[..2].copy_from_slice(&segment.to_be_bytes());
    k[2..10].copy_from_slice(&offset.to_be_bytes());
    k[10] = tag;
    k[11..].copy_from_slice(&ordinal.to_be_bytes());
    k
}

impl skeg_core::verify::Boundaries for Joined {
    fn start(&mut self, segment: u16, offset: u64) -> io::Result<()> {
        self.0
            .as_mut()
            .ok_or_else(|| io::Error::other("a start after the join"))?
            .push(&place(segment, offset, START, 0), &[])
            .map_err(spill)
    }

    fn entry(&mut self, ordinal: u64, segment: u16, offset: u64, mismatch: bool) -> io::Result<()> {
        self.0
            .as_mut()
            .ok_or_else(|| io::Error::other("an entry after the join"))?
            .push(
                &place(segment, offset, ENTRY, ordinal),
                &[u8::from(mismatch)],
            )
            .map_err(spill)
    }

    fn first(&mut self) -> io::Result<Option<(u64, skeg_core::verify::SnapshotCheck)>> {
        use skeg_core::verify::SnapshotCheck;
        let mut merge = self
            .0
            .take()
            .ok_or_else(|| io::Error::other("a join made twice"))?
            .finish()
            .map_err(spill)?;
        let mut start: Option<(u16, u64)> = None;
        let mut first: Option<(u64, SnapshotCheck)> = None;
        while let Some(r) = merge.next() {
            let (k, v) = r?;
            let k: &[u8; 19] = k
                .try_into()
                .map_err(|_| io::Error::other("a boundary that does not read"))?;
            let segment = u16::from_be_bytes([k[0], k[1]]);
            let offset = u64::from_be_bytes(k[2..10].try_into().expect("eight bytes"));
            let ordinal = u64::from_be_bytes(k[11..].try_into().expect("eight bytes"));
            let failed = match (k[10], v) {
                (START, []) => {
                    start = Some((segment, offset));
                    None
                }
                (ENTRY, [_]) if start != Some((segment, offset)) => {
                    Some(SnapshotCheck::NotARecord { segment, offset })
                }
                (ENTRY, [1]) => Some(SnapshotCheck::EntryMismatch { segment, offset }),
                (ENTRY, [0]) => None,
                _ => return Err(io::Error::other("a boundary that does not read")),
            };
            if let Some(c) = failed
                && first.as_ref().is_none_or(|(o, _)| ordinal < *o)
            {
                first = Some((ordinal, c));
            }
        }
        merge.close()?;
        Ok(first)
    }
}

/// A source shard that failed verification: which one, and the store's
/// error. Fixed size, whatever the paths and names.
#[derive(Debug)]
pub(crate) struct Unverified {
    pub shard: usize,
    pub source: io::Error,
}

impl std::fmt::Display for Unverified {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "shard-{} of the source could not be verified: {}",
            self.shard, self.source
        )
    }
}

impl std::error::Error for Unverified {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Shard `shard` verified beneath its directory as held: every file opened
/// there, nothing waited on; what the verification holds charged first.
fn verify(
    locks: &SourceLocks,
    shard: usize,
    budget: &Budget,
    scratch: &std::path::Path,
) -> io::Result<Checked> {
    let mut charge = budget
        .charge("verifying a source shard", VERIFYING_FIXED)
        .map_err(refused)?;
    let (dir, _lock, _) = locks.shard_dir(shard)?;
    // Beside the join's sort: what the verification holds, a record at a
    // time, its size unknown before it is read. Half of what is free is left
    // to it.
    let free = budget.cap().saturating_sub(budget.reserved());
    let quota = super::spill::sort_quota(
        budget,
        "the boundaries' sort",
        BOUNDARIES_SORT,
        1,
        free / 2,
        19 + 1,
    )
    .map_err(refused)?;
    let mut joined = Joined(Some(
        Sorter::new(budget, scratch, quota, 19 + 1).map_err(spill)?,
    ));
    let mut refusal = None;
    let verified = skeg_core::verify::verify_store_within(
        skeg_core::vlog::Root::Dir(dir),
        &mut |total| match charge.resize(total.saturating_add(VERIFYING_FIXED)) {
            Ok(()) => std::ops::ControlFlow::Continue(()),
            Err(r) => {
                refusal = Some(r);
                std::ops::ControlFlow::Break(())
            }
        },
        &mut joined,
    );
    match (verified, refusal) {
        (Ok(verified), _) => Ok(Checked {
            verified,
            _charge: charge,
        }),
        (Err(_), Some(r)) => Err(refused(r)),
        // A refusal the join's sort met, as it came.
        (Err(e), None)
            if e.get_ref().is_some_and(
                <dyn std::error::Error + std::marker::Send + std::marker::Sync + 'static>::is::<
                    super::budget::Refusal,
                >,
            ) =>
        {
            Err(e)
        }
        (Err(e), None) => Err(io::Error::new(e.kind(), Unverified { shard, source: e })),
    }
}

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
    /// A routed copy's payload on its shard, by its digest: `None` while no
    /// key there holds one.
    payload: Option<[u8; 16]>,
}

fn read_row(shard: usize, v: &[u8]) -> Option<RowFact> {
    let version = u64::from_le_bytes(v.get(..8)?.try_into().ok()?);
    let routed = *v.get(8)? != 0;
    let declared = match (v.get(9)?, v.len()) {
        (0, 10) => None,
        (1, 10) => Some(PayloadRef::Cleared),
        (2, 18) => Some(PayloadRef::Blob(u64::from_le_bytes(
            v[10..18].try_into().ok()?,
        ))),
        _ => return None,
    };
    Some(RowFact {
        shard,
        version,
        routed,
        declared,
        payload: None,
    })
}

/// Key fact value: shape (0.8 blob with generation and version, or 0.7; plus
/// the value's digest if the index is routed), tenant, reached by its shard.
fn key_value(tenant: u128, shape: Shape, reached: bool) -> Vec<u8> {
    let mut v = Vec::with_capacity(1 + 16 + 24);
    v.push(u8::from(reached));
    v.extend_from_slice(&tenant.to_le_bytes());
    match shape {
        Shape::Current(generation, version) => {
            v.extend_from_slice(&generation.to_le_bytes());
            v.extend_from_slice(&version.to_le_bytes());
        }
        Shape::Legacy(Some(digest)) => v.extend_from_slice(&digest),
        Shape::Legacy(None) => {}
    }
    v
}

#[derive(Clone, Copy)]
enum Shape {
    /// A 0.8 blob of a generation and version.
    Current(u128, u64),
    /// A 0.7 key, and its value's digest where its index is routed.
    Legacy(Option<[u8; 16]>),
}

struct KeyFact {
    shard: usize,
    reached: bool,
    tenant: u128,
    shape: Shape,
}

fn read_key(shard: usize, v: &[u8]) -> Option<KeyFact> {
    let reached = *v.first()? != 0;
    let tenant = u128::from_le_bytes(v.get(1..17)?.try_into().ok()?);
    let shape = match v.len() {
        17 => Shape::Legacy(None),
        33 => Shape::Legacy(Some(v[17..33].try_into().ok()?)),
        41 => Shape::Current(
            u128::from_le_bytes(v[17..33].try_into().ok()?),
            u64::from_le_bytes(v[33..41].try_into().ok()?),
        ),
        _ => return None,
    };
    Some(KeyFact {
        shard,
        reached,
        tenant,
        shape,
    })
}

/// Decide every key of every shard against the rows `kept`, pushed from
/// their maps; undecided goes to `diagnostics`. Value logs are checked whole
/// first: a damaged one is reported and its keys not read.
///
/// # Errors
/// I/O, or a budget refusal (sort, shard open, count) as a
/// [`super::budget::Refusal`] inside.
#[cfg(test)]
pub(crate) async fn classify(
    locks: &SourceLocks,
    kept: &Kept<'_>,
    budget: &Budget,
    scratch: &std::path::Path,
    diagnostics: &mut Diagnostics,
) -> io::Result<()> {
    let n = locks.shard_count();
    let dim = |name: &str| kept.indexes.get(name).map(|ix| ix.dim);
    let meta = Meta {
        generations: kept
            .indexes
            .iter()
            .map(|(name, ix)| (name.as_str(), ix.generation))
            .collect(),
        dim: &dim,
        routed: kept.routed,
    };
    let mut classifier = Classifier::new(
        meta,
        n,
        super::copy::PrefixedKeys::Undeclared,
        budget,
        scratch,
        sort_charge(),
    )?;
    for (name, ix) in kept.indexes {
        if kept.routed.contains(name) {
            continue;
        }
        for &id in ix.rows.keys() {
            let version = ix.versions.get(&id).copied().unwrap_or(0);
            classifier.push_row(
                name,
                id,
                shard_for(&id.to_le_bytes(), n),
                version,
                false,
                ix.declared.get(&id).copied(),
            )?;
        }
    }
    for ((name, id), shards) in kept.copies {
        for &shard in shards {
            classifier.push_row(name, *id, shard, 0, true, None)?;
        }
    }
    classifier
        .finish(locks, budget, scratch, diagnostics)
        .await
        .map(drop)
}

/// Inputs of the destination's floor, as the verdict decides them: each
/// destination key on its shard (records as the declaration transforms them,
/// carried payload blobs on the row's shard) and each index's rows. Names
/// and tables stay charged while it lives. Says nothing of an undecided
/// source.
/// Leading bytes of an undeclared key a refusal shows.
const UNDECLARED_SHOWN: usize = 32;

pub(crate) struct FloorCounts {
    pub(crate) tables: Vec<super::budget::KeyTable>,
    /// Every index's rows, by name.
    pub(crate) rows: Vec<(String, u64)>,
    /// Each index's dim, in the order of `rows`; `None` for a name with no
    /// dim known, whose caches the floor then bounds by the process limit.
    pub(crate) dims: Vec<Option<u32>>,
    /// Whether any row of the index has a payload, in the order of `rows`.
    pub(crate) payloads: Vec<bool>,
    /// Rows per index, sorted by name: `row` binary-searches it.
    pub(crate) undeclared: u64,
    /// The first undeclared key's leading bytes, and its length.
    first_undeclared: ([u8; UNDECLARED_SHOWN], usize),
    overflowed: bool,
    prefixed: super::copy::PrefixedKeys,
    _charge: super::budget::Charge,
}

impl FloorCounts {
    /// What [`Self::new`] charges for these names over `n` shards.
    pub(crate) fn bytes(names: &BTreeMap<&str, u128>, n: usize) -> Option<u64> {
        let entry = (std::mem::size_of::<(String, u64)>()
            + std::mem::size_of::<Option<u32>>()
            + std::mem::size_of::<bool>()) as u64;
        let tables = (n as u64).checked_mul(std::mem::size_of::<super::budget::KeyTable>() as u64);
        tables.and_then(|t| {
            names.keys().try_fold(t, |b, name| {
                b.checked_add(entry)?.checked_add(name.len() as u64)
            })
        })
    }

    /// Charged before anything is held: a table per shard and an entry per
    /// index name.
    pub(crate) fn new(
        names: &BTreeMap<&str, u128>,
        dim: &dyn Fn(&str) -> Option<u32>,
        n: usize,
        prefixed: super::copy::PrefixedKeys,
        budget: &Budget,
    ) -> io::Result<Self> {
        let _charge = budget
            .charge_size("the floor's counts", Self::bytes(names, n))
            .map_err(refused)?;
        let mut rows = Vec::with_capacity(names.len());
        rows.extend(names.keys().map(|name| ((*name).to_owned(), 0)));
        let mut index_dims = Vec::with_capacity(names.len());
        index_dims.extend(names.keys().map(|name| dim(name)));
        let mut payloads = Vec::with_capacity(names.len());
        payloads.resize(names.len(), false);
        Ok(Self {
            tables: vec![super::budget::KeyTable::default(); n],
            rows,
            dims: index_dims,
            payloads,
            undeclared: 0,
            first_undeclared: ([0; UNDECLARED_SHOWN], 0),
            overflowed: false,
            prefixed,
            _charge,
        })
    }

    /// A record carried under the source key `parts` make: on the shard its
    /// destination key routes to, with that key's length, the key never made.
    pub(crate) fn record(&mut self, parts: &[&[u8]]) {
        let Some(gains) = super::copy::gains_owner(parts, self.prefixed) else {
            if self.undeclared == 0 {
                let (shown, len) = &mut self.first_undeclared;
                for (to, b) in shown.iter_mut().zip(parts.iter().flat_map(|p| p.iter())) {
                    *to = *b;
                }
                *len = parts.iter().map(|p| p.len()).sum();
            }
            self.undeclared = self.undeclared.saturating_add(1);
            return;
        };
        let owner = skeg_core::keyspace::owner_prefix(skeg_core::keyspace::ANONYMOUS);
        let owner: &[u8] = if gains { &owner } else { &[] };
        let len = parts.iter().map(|p| p.len() as u64).sum::<u64>() + owner.len() as u64;
        let shard = crate::shard::shard_for_parts(
            std::iter::once(owner).chain(parts.iter().copied()),
            self.tables.len(),
        );
        self.add(shard, len);
    }

    /// Row `id` of index `name` carried, with a payload or not.
    pub(crate) fn row(&mut self, name: &str, id: u64, payload: bool) {
        // An index it does not know leaves no floor either, as an overflow does.
        match self.rows.binary_search_by(|(n, _)| n.as_str().cmp(name)) {
            Ok(i) => match self.rows[i].1.checked_add(1) {
                Some(r) => {
                    self.rows[i].1 = r;
                    self.payloads[i] |= payload;
                }
                None => self.overflowed = true,
            },
            Err(_) => self.overflowed = true,
        }
        if payload {
            // tenant, marker, generation, name, id, version
            let len = (16 + 3 + 16 + 8 + 8 + name.len()) as u64;
            self.add(shard_for(&id.to_le_bytes(), self.tables.len()), len);
        }
    }

    /// Whether a row of index `name` has a payload; an index it does not
    /// know may.
    pub(crate) fn has_payloads(&self, name: &str) -> bool {
        self.rows
            .binary_search_by(|(n, _)| n.as_str().cmp(name))
            .map_or(true, |i| self.payloads[i])
    }

    /// Why the conversion cannot go on without the operator's declaration:
    /// keys whose owner only it can say.
    pub(crate) fn undeclared(&self) -> Option<String> {
        let (shown, len) = &self.first_undeclared;
        let hex: String = shown[..(*len).min(UNDECLARED_SHOWN)]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        (self.undeclared != 0).then(|| {
            format!(
                "{} key{} of sixteen bytes or more begin with a non-zero prefix (first: {hex}{}): the old layout does \
                 not say whether each is an anonymous key or a tenant's; declare it with \
                 --declare-prefixed-keys tenant|anonymous",
                self.undeclared,
                if self.undeclared == 1 { "" } else { "s" },
                if *len > UNDECLARED_SHOWN { "..." } else { "" },
            )
        })
    }

    fn add(&mut self, shard: usize, len: u64) {
        self.overflowed |= self.tables[shard].add(len).is_none();
    }

    /// The floor these counts make, and its key tables: `None` when a
    /// record's destination is undeclared or a count overflowed.
    pub(crate) fn floor(&self) -> Option<(super::budget::Floor, &[super::budget::KeyTable])> {
        if self.undeclared != 0 || self.overflowed {
            return None;
        }
        let shards = self.tables.len() as u64;
        let floor = super::budget::Floor {
            shards,
            value_cache_per_shard: 0,
            segments: super::budget::segments(shards, self.rows.iter().map(|(_, r)| *r))?,
            query_cache_process: query_cache_bound(
                self.rows
                    .iter()
                    .map(|(_, r)| *r)
                    .zip(self.dims.iter().copied()),
            ),
        };
        Some((floor, &self.tables))
    }
}

/// What the destination's row caches can hold of the process query cache
/// while it is converted, for `(rows, dim)` per index: a full cache over
/// every row, each row in one segment, capped at the process limit read now.
///
/// Rests on the conversion path: the store is flushed only (no fold or merge
/// keeps two generations of a row), write and verify never hold segments at
/// once, and the verification reads one row at a time. A dim unknown, or a
/// sum past a `u64`, is bounded by the limit. Credit other caches hold is not
/// taken off: it may be released before these caches need it.
pub(crate) fn query_cache_bound(indexes: impl IntoIterator<Item = (u64, Option<u32>)>) -> u64 {
    let limit = skeg_vector::process_query_cache().stats().limit;
    indexes
        .into_iter()
        .try_fold(0u64, |sum, (rows, dim)| {
            sum.checked_add(skeg_vector::row_cache_bound(
                rows,
                usize::try_from(dim?).ok()?,
            )?)
        })
        .map_or(limit, |sum| sum.min(limit))
}

/// The source's keys decided against the row facts pushed to it, through one
/// external sort by (index, id) opened before the first fact.
pub(crate) struct Classifier<'a> {
    meta: Meta<'a>,
    n: usize,
    counts: FloorCounts,
    sorter: Sorter,
    /// The sort's share at its making, its ceiling whenever it is charged
    /// again, and its longest record.
    sort: u64,
    max: u64,
    /// The shards of each index whose replay is not taken: their facts,
    /// already pushed, are passed over as if never pushed.
    excluded: BTreeMap<String, BTreeSet<usize>>,
}

/// The classifier's longest record under index names of up to `longest`
/// bytes: a fact's key and its longest value.
pub(crate) fn fact_max(longest: u64) -> u64 {
    2 + longest + 8 + 1 + 2 + 41
}

impl<'a> Classifier<'a> {
    /// Records sized by the longest index name in `meta`, sorted within
    /// `sort` bytes.
    ///
    /// # Errors
    /// Budget refusal, or I/O making the scratch.
    pub(crate) fn new(
        meta: Meta<'a>,
        n: usize,
        prefixed: super::copy::PrefixedKeys,
        budget: &Budget,
        scratch: &std::path::Path,
        sort: u64,
    ) -> io::Result<Self> {
        let longest = meta
            .generations
            .keys()
            .map(|name| name.len())
            .max()
            .unwrap_or(0) as u64;
        let counts = FloorCounts::new(&meta.generations, meta.dim, n, prefixed, budget)?;
        let max = fact_max(longest);
        let sorter = Sorter::new(budget, scratch, sort, max).map_err(spill)?;
        Ok(Self {
            meta,
            n,
            counts,
            sorter,
            sort,
            max,
            excluded: BTreeMap::new(),
        })
    }

    /// Row `id` of `name` on `shard`, which is not the shard that reads it.
    ///
    /// # Errors
    /// Sort refusal or spill failure.
    pub(crate) fn push_off_row(&mut self, name: &str, id: u64, shard: usize) -> io::Result<()> {
        #[cfg(test)]
        handed(|| Handed::OffRow {
            name: name.to_owned(),
            id,
            shard,
        });
        self.sorter
            .push(&sort_key(name, id, OFF_ROW, shard), &[])
            .map_err(spill)
    }

    /// Tombstone of `id` of `name` on `shard`, which is not the shard that
    /// writes it.
    ///
    /// # Errors
    /// Sort refusal or spill failure.
    pub(crate) fn push_off_tombstone(
        &mut self,
        name: &str,
        id: u64,
        shard: usize,
    ) -> io::Result<()> {
        #[cfg(test)]
        handed(|| Handed::OffTombstone {
            name: name.to_owned(),
            id,
            shard,
        });
        self.sorter
            .push(&sort_key(name, id, OFF_TOMBSTONE, shard), &[])
            .map_err(spill)
    }

    /// Index `name`'s replay on `shard` not taken: what it pushed decides
    /// and says nothing.
    pub(crate) fn exclude(&mut self, name: &str, shard: usize) {
        #[cfg(test)]
        handed(|| Handed::Excluded {
            name: name.to_owned(),
            shard,
        });
        self.excluded
            .entry(name.to_owned())
            .or_default()
            .insert(shard);
    }

    /// A copy of row `id` of `name` on `shard`: version, routed or not, and
    /// what its log declares of its payload.
    ///
    /// # Errors
    /// Sort refusal or spill failure.
    pub(crate) fn push_row(
        &mut self,
        name: &str,
        id: u64,
        shard: usize,
        version: u64,
        routed: bool,
        declared: Option<PayloadRef>,
    ) -> io::Result<()> {
        #[cfg(test)]
        handed(|| Handed::Row {
            name: name.to_owned(),
            id,
            shard,
            version,
            routed,
            declared,
        });
        self.sorter
            .push(
                &sort_key(name, id, ROW, shard),
                &row_value(version, routed, declared),
            )
            .map_err(spill)
    }

    /// Decide every key of every shard against the rows pushed; undecided
    /// goes to `diagnostics`. Value logs are checked whole first: a damaged
    /// one is reported and its keys not read.
    ///
    /// # Errors
    /// I/O, or a budget refusal (shard open, count) as a
    /// [`super::budget::Refusal`] inside.
    pub(crate) async fn finish(
        self,
        locks: &SourceLocks,
        budget: &Budget,
        scratch: &std::path::Path,
        diagnostics: &mut Diagnostics,
    ) -> io::Result<FloorCounts> {
        let Self {
            meta,
            n,
            mut counts,
            mut sorter,
            sort,
            max,
            excluded,
        } = self;
        let taken =
            |name: &str, shard: usize| !excluded.get(name).is_some_and(|s| s.contains(&shard));
        // A shard's verification and its key index are sized only once
        // reached: the sort stands aside for them, then takes what they
        // leave beside the routed payloads read for their digest.
        let resumed = |sorter: &mut Sorter, others: Option<u64>| -> io::Result<()> {
            let others = others.ok_or_else(|| {
                refused(super::budget::Refusal::Overflow {
                    what: "the verdict's sorts".into(),
                })
            })?;
            let quota =
                super::spill::sort_quota(budget, "the verdict's sorts", sort, 1, others, max)
                    .map_err(refused)?;
            sorter.resume(quota).map_err(spill)
        };
        sorter.park().map_err(spill)?;
        let names: BTreeSet<&str> = meta.generations.keys().copied().collect();
        // The keys, shard by shard: what needs no row decided here.
        for shard in locks.shards() {
            let checked = verify(locks, shard, budget, scratch)?;
            let report = &checked.verified;
            if report.structure != skeg_core::verify::Structure::Intact {
                let structure = format!("{:?}", report.structure).to_lowercase();
                diagnostics
                    .record(Undecided::ValueLogNotIntact, |w| {
                        write!(w, "shard-{shard}: the value log is {structure} and its records are not read: ")?;
                        let mut sep = "";
                        for s in &report.segments {
                            if let Some(f) = &s.finding {
                                write!(w, "{sep}segment {}: {f:?}", s.id)?;
                                sep = "; ";
                            }
                        }
                        if report.snapshot != skeg_core::verify::SnapshotCheck::Absent {
                            write!(w, "{sep}snapshot: {:?}", report.snapshot)?;
                        }
                        Ok(())
                    })
                    .map_err(refused)?;
                continue;
            }
            drop(checked);
            let opened = |e| match e {
                super::source072::stream::StreamError::Refused(r) => io::Error::other(r),
                super::source072::stream::StreamError::Io(e) => e,
            };
            // A partition of its keys at a time, the sort parked between.
            let parts = SourceParts::measure(locks, shard, budget)
                .await
                .map_err(opened)?;
            for part in 0..parts.count().map_err(opened)? {
                let kv = parts
                    .open(locks, shard, part, budget)
                    .await
                    .map_err(opened)?;
                let mut read = 0u64;
                kv.for_each_key(|key| {
                    if blob_of(key, &names).is_some_and(|(_, name, _)| meta.routed.contains(name)) {
                        read = read.max(kv.record_size(key).map_or(0, u64::from));
                    }
                });
                resumed(&mut sorter, read.checked_mul(2))?;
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
                                    .push(&sort_key(name, id, KEY, shard), &key_value(tenant, Shape::Current(generation, version), reached))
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
                            counts.record(&[key]);
                            return Ok(());
                        }
                        if let Some((tenant, name, id)) = blob_of(key, &names) {
                            // A routed row's copies are held to one payload: each
                            // one read under credit for its digest, none kept.
                            let digest = if meta.routed.contains(name) {
                                match kv.value(key, budget) {
                                    Ok(Some(held)) => Some(super::copy::payload_digest(name, held.bytes())),
                                    Ok(None) => return Err(io::Error::other("a listed key has no value")),
                                    Err(super::source072::stream::StreamError::Refused(r)) => return Err(refused(r)),
                                    Err(super::source072::stream::StreamError::Io(e)) => return Err(e),
                                }
                            } else {
                                None
                            };
                            return sorter.push(&sort_key(name, id, KEY, shard), &key_value(tenant, Shape::Legacy(digest), reached)).map_err(spill);
                        }
                        if !reached {
                            return diagnostics
                                .record(Undecided::RecordUnreached, |w| {
                                    write!(w, "shard-{shard} holds a record no GET reaches (its key routes elsewhere)")
                                })
                                .map_err(refused);
                        }
                        counts.record(&[key]);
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
                sorter.park().map_err(spill)?;
            }
        }
        resumed(&mut sorter, Some(0))?;
        // Each (index, id): its copies, then its keys, then what its log
        // declares against what its keys hold.
        let mut merge = sorter.finish().map_err(spill)?;
        let mut group: Option<(String, u64)> = None;
        let mut rows: Vec<RowFact> = Vec::new();
        let mut held = false;
        while let Some(r) = merge.next() {
            let (k, v) = r?;
            let (name, id, species, shard) =
                split_key(k).ok_or_else(|| io::Error::other("a sort record that is no fact"))?;
            if group.as_ref().is_none_or(|(g, i)| g != name || *i != id) {
                if let Some((g, i)) = group.take() {
                    declared(&g, i, &rows, held, &meta, diagnostics)?;
                    routed_payloads(&g, i, &rows, diagnostics)?;
                    if !rows.is_empty() {
                        counts.row(&g, i, held);
                    }
                }
                group = Some((name.to_owned(), id));
                rows.clear();
                held = false;
            }
            match species {
                ROW if !taken(name, shard) => {}
                OFF_ROW | OFF_TOMBSTONE if !taken(name, shard) => {}
                ROW => rows.push(read_row(shard, v).ok_or_else(|| io::Error::other("a row fact that does not read"))?),
                OFF_ROW => diagnostics
                    .record(Undecided::RowOffShard, |w| write!(w, "row {id} of {name} is on shard-{shard}, where no read of it goes"))
                    .map_err(refused)?,
                OFF_TOMBSTONE => diagnostics
                    .record(Undecided::TombstoneOffShard, |w| {
                        write!(w, "a tombstone of {id} of {name} is on shard-{shard}, where no write of it goes")
                    })
                    .map_err(refused)?,
                KEY => {
                    let key = read_key(shard, v).ok_or_else(|| io::Error::other("a key fact that does not read"))?;
                    // A decided key a GET reaches is also a record: the
                    // destination answers it as the source did.
                    let is = decide_key(name, id, &key, &mut rows, &meta, n, diagnostics)?;
                    held |= matches!(is, KeyIs::Payload);
                    if key.reached && !matches!(is, KeyIs::Said) {
                        let (tenant, id) = (key.tenant.to_le_bytes(), id.to_le_bytes());
                        match key.shape {
                            Shape::Current(generation, version) => {
                                let (generation, version) = (generation.to_le_bytes(), version.to_le_bytes());
                                counts.record(&super::copy::payload_parts(&tenant, &generation, name, &id, &version));
                            }
                            Shape::Legacy(_) => counts.record(&super::copy::legacy_payload_parts(&tenant, name, &id)),
                        }
                    }
                }
                _ => return Err(io::Error::other("a fact of no species")),
            }
        }
        if let Some((g, i)) = group.take() {
            declared(&g, i, &rows, held, &meta, diagnostics)?;
            routed_payloads(&g, i, &rows, diagnostics)?;
            if !rows.is_empty() {
                counts.row(&g, i, held);
            }
        }
        merge.close()?;
        Ok(counts)
    }
}

/// What a key shaped like a payload is, against its row's copies.
enum KeyIs {
    /// The row's payload.
    Payload,
    /// A record of the user's that only looks like one, carried as a record.
    Record,
    /// Undecided, and said.
    Said,
}

/// One payload-shaped key of row `id` of `name` against the row's copies:
/// the row's payload, a look-alike record, or undecided (reported). A routed
/// copy's payload is set on its row.
fn decide_key(
    name: &str,
    id: u64,
    key: &KeyFact,
    rows: &mut [RowFact],
    meta: &Meta<'_>,
    n: usize,
    diagnostics: &mut Diagnostics,
) -> io::Result<KeyIs> {
    let shard = key.shard;
    let index_generation = meta.generations[name];
    let owner = index_tenant(name).map_err(io::Error::other)?;
    let tenant = key.tenant;
    let on_its_shard = shard_for(&id.to_le_bytes(), n) == shard;
    let digest = match key.shape {
        Shape::Legacy(digest) => digest,
        Shape::Current(..) => None,
    };
    if let Shape::Current(generation, version) = key.shape {
        if index_generation != generation {
            diagnostics
                .record(Undecided::BlobOfNoIndexGeneration, |w| {
                    write!(
                        w,
                        "shard-{shard} holds a payload of row {id} of {name} for generation {generation:#x}, \
                         which no index of the source has"
                    )
                })
                .map_err(refused)?;
            return Ok(KeyIs::Said);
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
            return Ok(KeyIs::Said);
        }
        let current = rows.iter().any(|r| !r.routed && r.version == version);
        if current && on_its_shard {
            return Ok(KeyIs::Payload);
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
        return Ok(KeyIs::Said);
    }
    if index_generation != 0 {
        diagnostics
            .record(Undecided::LegacyKeyOfCurrentIndex, |w| {
                write!(
                    w,
                    "shard-{shard} holds a 0.7 payload key of row {id} of {name}, a current index whose \
                     payloads no read takes from such a key"
                )
            })
            .map_err(refused)?;
        return Ok(KeyIs::Said);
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
        return Ok(KeyIs::Said);
    }
    if meta.routed.contains(name) {
        if let Some(r) = rows.iter_mut().find(|r| r.routed && r.shard == shard) {
            r.payload = digest;
            return Ok(KeyIs::Payload);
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
        return Ok(KeyIs::Said);
    }
    let live = rows.iter().any(|r| !r.routed);
    if on_its_shard && live {
        return Ok(KeyIs::Payload);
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
        return Ok(KeyIs::Said);
    }
    if !key.reached {
        diagnostics
            .record(Undecided::PayloadShapedUnreached, |w| {
                write!(
                    w,
                    "shard-{shard} holds a payload-shaped record of {name} {id} no read reaches"
                )
            })
            .map_err(refused)?;
        return Ok(KeyIs::Said);
    }
    Ok(KeyIs::Record)
}

/// A routed row's copies against one another: the same payload on every
/// copy's shard, absent and empty told apart.
fn routed_payloads(
    name: &str,
    id: u64,
    rows: &[RowFact],
    diagnostics: &mut Diagnostics,
) -> io::Result<()> {
    let mut copies = rows.iter().filter(|r| r.routed);
    if let Some(first) = copies.next()
        && copies.any(|r| r.payload != first.payload)
    {
        diagnostics
            .record(Undecided::RoutedPayloadsDiffer, |w| {
                write!(
                    w,
                    "payloads of row {id} of {name} differ between its copies"
                )
            })
            .map_err(refused)?;
    }
    Ok(())
}

/// What a current index's log declares of row `id`'s payload against
/// whether a key holds one.
fn declared(
    name: &str,
    id: u64,
    rows: &[RowFact],
    held: bool,
    meta: &Meta<'_>,
    diagnostics: &mut Diagnostics,
) -> io::Result<()> {
    if meta.generations.get(name).is_none_or(|g| *g == 0) {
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
