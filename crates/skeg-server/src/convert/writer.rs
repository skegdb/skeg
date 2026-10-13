//! The destination's vector rows written as the source is replayed, a row at
//! a time, with the memory each one holds charged before it is allocated and
//! carried with it to the shard that applies it.
//!
//! # Shape
//!
//! Per source shard, in order, one at a time:
//!
//! 1. its value log is opened for payloads ([`SourceKv`]): the open's whole
//!    cost charged first, refused before allocating when it does not fit;
//! 2. each of its indexes is replayed ([`replay_index`]) on a thread of its
//!    own, the **producer**: for each id the replay decides, a row's charge
//!    is taken, its vector allocated and read through [`VectorFiles`] - a
//!    bounded set of open files, however many runs - and handed on through a
//!    channel of [`IN_FLIGHT`] places; a tombstone is handed on as it is;
//! 3. the **consumer**, the conversion's own task, takes each in turn: reads
//!    the row's payload from the source shard (charged before the read),
//!    adds the payload's share of the write's credit, and sends the write -
//!    its credit with it - to the destination, at most [`IN_FLIGHT`] at once.
//!
//! What a row holds is charged from before its vector exists until the shard
//! that applies it is done with it ([`ShardSet::vset_converted`] takes the
//! credit with the request). A refusal of the budget anywhere is the run's
//! RESOURCES: [`WriteError::Refused`], never an I/O error.
//!
//! # Scope of this first piece
//!
//! - Indexes whose rows are placed by hash: legacy (written at the version
//!   the shard gives) and current (at the source's version, tombstones
//!   included).
//! - A routed index ([`write_routed`]): its copies joined across shards
//!   through an external sort, each id's compared byte for byte before its
//!   one row is written - whichever writer the run uses.
//! - The caller has already read the source whole and decided it; the
//!   writer transcribes, and a defect it meets is an error, not a decision.
//!   The verification that follows still compares the destination with the
//!   whole read.
//! - The memory of the whole run is therefore not this path's yet: the
//!   writer's own share is what it bounds.

use std::collections::BTreeSet;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use futures_util::StreamExt;

use super::SourceLocks;
use super::budget::{Budget, Charge, Refusal};
use super::fold::IdState;
use super::source_kv::SourceKv;
use super::source072::plan::{Decided, IndexPlan, ReplayMemory, VectorFiles, VectorPlan, replay_index};
use super::source072::stream::StreamError;
use super::spill::Sorter;
use crate::shard::{IndexGeneration, ShardError, ShardSet, payload_blob_key, payload_key, row_write_bytes, tombstone_write_bytes};

/// Rows a writer has between the replay and the shards at once: in the
/// channel, and as many again in flight to the shards.
pub(crate) const IN_FLIGHT: usize = 256;

/// The replay's own memory: the sort's charge and each read window.
pub(crate) const REPLAY: ReplayMemory = ReplayMemory { sort: 16 << 20, window: 256 << 10 };

/// Why a write stopped.
#[derive(Debug)]
pub(crate) enum WriteError {
    /// The budget, or the destination's engine, refused memory: RESOURCES.
    Refused(Refusal),
    Io(io::Error),
}

impl From<StreamError> for WriteError {
    fn from(e: StreamError) -> Self {
        match e {
            StreamError::Refused(r) => Self::Refused(r),
            StreamError::Io(e) => Self::Io(e),
        }
    }
}

impl From<io::Error> for WriteError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// An engine's refusal of memory as the run's: typed, never prose.
pub(crate) fn shard_error(what: &str, e: ShardError, cap: u64) -> WriteError {
    match e {
        ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(rejected)) => {
            WriteError::Refused(engine_refusal(what, &rejected, cap))
        }
        e => WriteError::Io(io::Error::other(format!("{what}: {e}"))),
    }
}

/// The destination engine's refusal, in the budget's terms.
pub(crate) fn engine_refusal(what: &str, rejected: &crate::memory::MemoryRejected, cap: u64) -> Refusal {
    match *rejected {
        crate::memory::MemoryRejected::NoHeadroom { reserved, requested, .. } => {
            Refusal::Exceeds { what: format!("the destination's engine, {what}").into(), requested, reserved, cap }
        }
        _ => Refusal::Overflow { what: format!("the destination's engine, {what}").into() },
    }
}

/// What a writer did, in totals: read by the run's trace.
#[derive(Debug, Default)]
pub(crate) struct WriterStats {
    pub rows: AtomicU64,
    pub tombstones: AtomicU64,
    pub payloads: AtomicU64,
    pub payload_bytes: AtomicU64,
    pub vector_bytes: AtomicU64,
    /// Credit the writer itself owns - rows, payloads and tombstones in
    /// the producer, the channel or the consumer - now and at most. Kept by
    /// the charges' own lifetimes ([`Tracked`]): an error or a cancellation
    /// that drops a charge takes it off here too.
    pub writer_credit: AtomicU64,
    pub writer_credit_peak: AtomicU64,
    /// Credit handed to the shards with their writes, in total: from then
    /// on it is the shard's, released when the shard is done.
    pub credit_to_shards: AtomicU64,
    /// Time the producer waited for a place in the channel, and the
    /// consumer for something to take, in microseconds.
    pub producer_wait_us: AtomicU64,
    pub consumer_wait_us: AtomicU64,
    pub source_shards: AtomicU64,
}

impl WriterStats {
    fn hold(&self, bytes: u64) {
        let now = self.writer_credit.fetch_add(bytes, Ordering::AcqRel) + bytes;
        self.writer_credit_peak.fetch_max(now, Ordering::AcqRel);
    }

    fn release(&self, bytes: u64) {
        self.writer_credit.fetch_sub(bytes, Ordering::AcqRel);
    }
}

/// A charge the writer owns, counted in [`WriterStats::writer_credit`] for
/// exactly as long as it lives: until it is handed to a shard, or dropped.
struct Tracked<'s> {
    charge: Option<Charge>,
    stats: &'s WriterStats,
}

impl<'s> Tracked<'s> {
    fn new(charge: Charge, stats: &'s WriterStats) -> Self {
        stats.hold(charge.bytes());
        Self { charge: Some(charge), stats }
    }

    fn absorb(&mut self, other: Charge) {
        self.stats.hold(other.bytes());
        self.charge.as_mut().expect("held until handed over").absorb(other);
    }

    fn bytes(&self) -> u64 {
        self.charge.as_ref().map_or(0, Charge::bytes)
    }

    /// The credit, for the shard that takes the write with it.
    fn hand_over(mut self) -> crate::memory::MemoryReservation {
        let charge = self.charge.take().expect("held until handed over");
        self.stats.release(charge.bytes());
        self.stats.credit_to_shards.fetch_add(charge.bytes(), Ordering::Relaxed);
        charge.into_reservation()
    }
}

impl Drop for Tracked<'_> {
    fn drop(&mut self) {
        if let Some(c) = &self.charge {
            self.stats.release(c.bytes());
        }
    }
}

/// What the producer hands the consumer.
enum Item<'s> {
    Row { id: u64, version: Option<u64>, vector: Vec<f32>, charge: Tracked<'s>, payload: Payload },
    Tombstone { id: u64, version: u64 },
}

/// A row's payload as the producer hands it on.
enum Payload {
    None,
    /// The key the consumer reads it at, from the open source shard.
    Look(Vec<u8>),
    /// Read already, inside the row's charge.
    Held(Vec<u8>),
}

/// Write the vectors of every index of `plan` whose name is not in `routed`
/// into `s`, where they have been created. `scratch` is where the replay's
/// sort spills.
///
/// # Errors
/// [`WriteError::Refused`] when the budget or the engine refuses memory;
/// [`WriteError::Io`] otherwise, the replay's defects included.
pub(crate) async fn write_vectors(
    s: &ShardSet,
    locks: &SourceLocks,
    plan: &VectorPlan,
    routed: &BTreeSet<String>,
    budget: &Budget,
    scratch: &Path,
    stats: &WriterStats,
) -> Result<(), WriteError> {
    let shards: BTreeSet<usize> = plan.indexes.iter().filter(|ix| !routed.contains(&ix.name)).map(|ix| ix.shard).collect();
    for shard in shards {
        let kv = SourceKv::open(locks, shard, budget).await?;
        stats.source_shards.fetch_add(1, Ordering::Relaxed);
        for ix in plan.indexes.iter().filter(|ix| ix.shard == shard && !routed.contains(&ix.name)) {
            write_index(s, locks, ix, &kv, budget, scratch, stats).await?;
        }
        drop(kv);
    }
    Ok(())
}

/// One index of one source shard: producer on a thread of its own, consumer
/// here.
async fn write_index(
    s: &ShardSet,
    locks: &SourceLocks,
    ix: &IndexPlan,
    kv: &SourceKv,
    budget: &Budget,
    scratch: &Path,
    stats: &WriterStats,
) -> Result<(), WriteError> {
    let tenant = super::copy::index_tenant(&ix.name).map_err(io::Error::other)?;
    let dim = usize::try_from(ix.dim).map_err(io::Error::other)?;
    let (tx, rx) = tokio::sync::mpsc::channel::<Item<'_>>(IN_FLIGHT);
    let handle = tokio::runtime::Handle::current();
    tokio::task::block_in_place(|| {
        std::thread::scope(|scope| {
            let producer = scope.spawn(|| produce(locks, ix, tenant, dim, budget, scratch, stats, tx));
            let consumed = handle.block_on(consume(s, &ix.name, tenant, dim, Some(kv), budget, stats, rx));
            let produced = producer.join().map_err(|_| WriteError::Io(io::Error::other("the replay's thread panicked")))?;
            // The consumer's error first: a producer stopped because the
            // consumer went away says only that.
            consumed.and(produced)
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn produce<'s>(
    locks: &SourceLocks,
    ix: &IndexPlan,
    tenant: u128,
    dim: usize,
    budget: &Budget,
    scratch: &Path,
    stats: &'s WriterStats,
    tx: tokio::sync::mpsc::Sender<Item<'s>>,
) -> Result<(), WriteError> {
    let mut files = VectorFiles::new(locks, ix);
    let mut defects = Vec::new();
    let closed = || StreamError::Io(io::Error::other("the writer stopped taking rows"));
    let send = |item: Item<'s>| -> Result<(), StreamError> {
        let t = std::time::Instant::now();
        let r = tx.blocking_send(item).map_err(|_| closed());
        stats.producer_wait_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        r
    };
    // A row's share, and the key its payload is looked up by: at most a
    // current blob key, which is longer than a legacy one.
    let row_bytes = row_write_bytes(&ix.name, dim, None).and_then(|r| r.checked_add(crate::shard::blob_key_bytes(&ix.name)?));
    // One row's bytes, read into and turned into the vector: the producer's
    // own, charged for as long as it replays.
    let width = dim.checked_mul(4).ok_or_else(|| io::Error::other("a row too wide"))?;
    let _row_charge = budget.charge("the replay's row buffer", width as u64)?;
    let mut row = vec![0u8; width];
    replay_index(locks, ix, budget, scratch, REPLAY, &mut defects, |id, decided| {
        // Where the row is, its version, and whether its payload is looked
        // for: nothing allocated yet.
        let (at, version, look) = match decided {
            Decided::Legacy(Some(at)) => (at, None, true),
            Decided::Versioned(IdState { live: Some((at, version)), payload, .. }) => {
                (at, Some(version), payload != Some(super::source072::PayloadRef::Cleared))
            }
            Decided::Versioned(IdState { tombstone: Some(version), .. }) => {
                return send(Item::Tombstone { id, version });
            }
            Decided::Legacy(None) | Decided::Versioned(_) => return Ok(()),
        };
        // Charged before the vector and the payload's key exist.
        let charge = Tracked::new(budget.charge_size("a converted row in flight", row_bytes).map_err(StreamError::Refused)?, stats);
        let payload = match (look, version) {
            (false, _) => Payload::None,
            (true, None) => Payload::Look(payload_key(tenant, &ix.name, id)),
            (true, Some(v)) => Payload::Look(payload_blob_key(tenant, IndexGeneration::new(ix.generation), &ix.name, id, v)),
        };
        files.read(at, &mut row)?;
        let vector: Vec<f32> = row.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        stats.vector_bytes.fetch_add((dim * 4) as u64, Ordering::Relaxed);
        send(Item::Row { id, version, vector, charge, payload })
    })?;
    if let Some(d) = defects.first() {
        return Err(WriteError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("index {} on shard-{}: the replay found what the whole read did not: {d:?}", ix.name, ix.shard),
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn consume(
    s: &ShardSet,
    name: &str,
    tenant: u128,
    dim: usize,
    kv: Option<&SourceKv>,
    budget: &Budget,
    stats: &WriterStats,
    rx: tokio::sync::mpsc::Receiver<Item<'_>>,
) -> Result<(), WriteError> {
    let cap = budget.cap();
    let items = futures_util::stream::unfold(rx, |mut rx| async move {
        let t = std::time::Instant::now();
        let item = rx.recv().await;
        stats.consumer_wait_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        item.map(|i| (i, rx))
    });
    let writes = items
        .map(|item| async move {
            match item {
                Item::Row { id, version, vector, mut charge, payload } => {
                    let blob = match payload {
                        Payload::None => None,
                        Payload::Look(key) => {
                            let kv = kv.ok_or_else(|| io::Error::other("a payload to look up and no source shard open"))?;
                            kv.value(&key, budget)?.map(|(value, value_charge)| {
                                charge.absorb(value_charge);
                                value
                            })
                        }
                        // Its charge is in the row's already.
                        Payload::Held(value) => Some(bytes::Bytes::from(value)),
                    };
                    if let Some(value) = &blob {
                        // The rest of the write's share for a payload: its
                        // key, record and write-through copy; the value
                        // itself is the read's charge, carried along.
                        let with = row_write_bytes(name, dim, Some(value.len()));
                        let without = row_write_bytes(name, dim, None);
                        let more = with.zip(without).and_then(|(w, o)| w.checked_sub(o)?.checked_sub(value.len() as u64));
                        charge.absorb(budget.charge_size("a converted payload in flight", more)?);
                        stats.payloads.fetch_add(1, Ordering::Relaxed);
                        stats.payload_bytes.fetch_add(value.len() as u64, Ordering::Relaxed);
                    }
                    let r = s.vset_converted(name, id, vector, tenant, version, blob, charge.hand_over()).await;
                    r.map_err(|e| shard_error(&format!("writing rows of {name}"), e, cap))?;
                    stats.rows.fetch_add(1, Ordering::Relaxed);
                }
                Item::Tombstone { id, version } => {
                    let charge = Tracked::new(budget.charge_size("a converted tombstone in flight", tombstone_write_bytes(name))?, stats);
                    s.vdel_converted(name, id, tenant, version, charge.hand_over())
                        .await
                        .map_err(|e| shard_error(&format!("writing tombstones of {name}"), e, cap))?;
                    stats.tombstones.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok::<(), WriteError>(())
        })
        .buffer_unordered(IN_FLIGHT);
    let mut writes = std::pin::pin!(writes);
    while let Some(done) = writes.next().await {
        done?;
    }
    Ok(())
}

/// The rows of routed index `name`, one per id. Every copy is read on its
/// own shard, one shard open at a time - its vector's bits and its payload,
/// absent told from empty - into an external sort by (id, shard); each id's
/// copies are compared byte for byte with its first before that one is
/// written. Copies that differ are an error: the verdict told them the same
/// by their digests, which is no proof.
///
/// # Errors
/// [`WriteError::Refused`] when the budget or the engine refuses memory, a
/// record past what the sort admits among them; [`WriteError::Io`]
/// otherwise, copies that differ included.
pub(crate) async fn write_routed(
    s: &ShardSet,
    locks: &SourceLocks,
    plan: &VectorPlan,
    name: &str,
    budget: &Budget,
    scratch: &Path,
    stats: &WriterStats,
) -> Result<(), WriteError> {
    use super::copy::{Replayed, copy_key, replay_vectors};
    let indexes: Vec<&IndexPlan> = plan.indexes.iter().filter(|ix| ix.name == name).collect();
    let Some(first) = indexes.first() else { return Ok(()) };
    let tenant = super::copy::index_tenant(name).map_err(io::Error::other)?;
    let dim = usize::try_from(first.dim).map_err(io::Error::other)?;
    // The largest payload record any shard holds of the index: the bound of
    // a copy's record, checked again on every value read.
    let names = BTreeSet::from([name]);
    let mut largest = 0u64;
    for ix in &indexes {
        let kv = SourceKv::open(locks, ix.shard, budget).await?;
        kv.for_each_key(|key| {
            if super::copy::blob_of(key, &names).is_some() {
                largest = largest.max(kv.record_size(key).map_or(0, u64::from));
            }
        });
    }
    let understated: Result<(), ()> = crate::fp_check_at!(crate::failpoint::WriteFailpoint::RoutedLargestUnderstated, name, Err(()));
    if understated.is_err() {
        largest = 0;
    }
    let bounds = routed_bounds(name.len(), dim, largest).ok_or_else(|| Refusal::Overflow { what: format!("a copy's record of routed index {name}").into() })?;
    let width = bounds.width;
    let mut sorter = Sorter::new(budget, scratch, super::classify::sort_charge(), bounds.sorted).map_err(spilled)?;
    let _record_charge = budget.charge("a routed copy's record", bounds.record as u64)?;
    let mut record: Vec<u8> = Vec::with_capacity(bounds.record);
    for ix in &indexes {
        let kv = SourceKv::open(locks, ix.shard, budget).await?;
        stats.source_shards.fetch_add(1, Ordering::Relaxed);
        let mut defects = Vec::new();
        tokio::task::block_in_place(|| {
            replay_vectors(locks, ix, budget, scratch, super::classify::replay_memory(), &mut defects, |id, replayed| {
                let Replayed::Live { bits, .. } = replayed else { return Ok(()) };
                // The record was made for the index's width, read off its
                // first shard: a shard of another is refused before a copy
                // could grow it.
                if !bounds.fits(bits.len(), None) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("row {id} of {name} on shard-{} is {} bytes wide, the index's rows {width}", ix.shard, bits.len()),
                    ));
                }
                record.clear();
                record.extend_from_slice(bits);
                match kv.value(&payload_key(tenant, name, id), budget) {
                    Ok(None) => record.push(0),
                    // Past the bound measured: refused, never a record grown.
                    Ok(Some((value, _))) if !bounds.fits(bits.len(), Some(value.len())) => {
                        return Err(io::Error::other(Refusal::Exceeds {
                            what: format!("a payload of routed index {name} past the largest its shards held").into(),
                            requested: value.len() as u64,
                            reserved: 0,
                            cap: largest,
                        }));
                    }
                    Ok(Some((value, _charge))) => {
                        record.push(1);
                        record.extend_from_slice(&value);
                    }
                    Err(StreamError::Refused(r)) => return Err(io::Error::other(r)),
                    Err(StreamError::Io(e)) => return Err(e),
                }
                sorter.push(&copy_key(name, id, ix.shard), &record).map_err(super::classify::spill)
            })
        })
        .map_err(io_write)?;
        if let Some(d) = defects.first() {
            return Err(WriteError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("index {name} on shard-{}: the replay found what the whole read did not: {d:?}", ix.shard),
            )));
        }
    }
    drop((record, _record_charge));
    // From the merge to the last row's write acknowledged, a phase of its
    // own: the part of the routed write whose memory the rows may grow,
    // apart from the source's reads before it.
    let governor = budget.governor();
    let mut emitting = super::trace::phase("write-routed-emit", Some(&governor));
    let merge = sorter.finish().map_err(spilled)?;
    let (tx, rx) = tokio::sync::mpsc::channel::<Item<'_>>(IN_FLIGHT);
    let handle = tokio::runtime::Handle::current();
    let written = tokio::task::block_in_place(|| {
        std::thread::scope(|scope| {
            let producer = scope.spawn(|| {
                let produced = emit_routed(merge, name, dim, bounds, budget, stats, tx);
                crate::gate_blocking_at!(crate::failpoint::PlacementFailpoint::RoutedMergeStopped, name);
                produced
            });
            let consumed = handle.block_on(consume(s, name, tenant, dim, None, budget, stats, rx));
            let produced = producer.join().map_err(|_| WriteError::Io(io::Error::other("the routed merge's thread panicked")))?;
            consumed.and(produced)
        })
    });
    if written.is_ok() {
        emitting.ok();
    }
    written
}

/// The bounds of a routed index's copy records: a row's width in bytes, a
/// record's most - the bits, the payload's mark, the largest payload - and
/// what the sort admits with the copy's key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoutedBounds {
    pub width: usize,
    pub record: usize,
    pub sorted: u64,
}

/// The bounds for an index named in `name_len` bytes, of rows of `dim` and
/// whose largest payload record is `largest` bytes: `None` when one of them
/// does not fit, or the name does not fit a copy's key.
pub(crate) fn routed_bounds(name_len: usize, dim: usize, largest: u64) -> Option<RoutedBounds> {
    u16::try_from(name_len).ok()?;
    let width = dim.checked_mul(4)?;
    let record = width.checked_add(1)?.checked_add(usize::try_from(largest).ok()?)?;
    let key = name_len.checked_add(2 + 8 + 2)?;
    let sorted = u64::try_from(key.checked_add(record)?).ok()?;
    Some(RoutedBounds { width, record, sorted })
}

impl RoutedBounds {
    /// Whether a copy of `bits` bytes, and its payload of `payload` bytes if
    /// it has one, fits the record: asked before either is copied in.
    pub(crate) fn fits(&self, bits: usize, payload: Option<usize>) -> bool {
        bits == self.width && payload.is_none_or(|p| p <= self.record - self.width - 1)
    }
}

/// The sorted copies of routed index `name`, one row per id handed on once
/// every copy of it is compared with its first, the one held.
fn emit_routed<'s>(
    mut merge: super::spill::Merge,
    name: &str,
    dim: usize,
    bounds: RoutedBounds,
    budget: &Budget,
    stats: &'s WriterStats,
    tx: tokio::sync::mpsc::Sender<Item<'s>>,
) -> Result<(), WriteError> {
    let width = bounds.width;
    let row_bytes = row_write_bytes(name, dim, None);
    let _first_charge = budget.charge("a routed row's first copy", bounds.record as u64)?;
    let mut first: Vec<u8> = Vec::with_capacity(bounds.record);
    let mut group: Option<u64> = None;
    let send = |id: u64, first: &[u8]| -> Result<(), WriteError> {
        let mut charge = Tracked::new(budget.charge_size("a converted row in flight", row_bytes)?, stats);
        let vector: Vec<f32> = first[..width].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        stats.vector_bytes.fetch_add(width as u64, Ordering::Relaxed);
        let payload = match first[width] {
            0 => Payload::None,
            _ => {
                let value = &first[width + 1..];
                charge.absorb(budget.charge("a routed payload in flight", value.len() as u64)?);
                Payload::Held(value.to_vec())
            }
        };
        tx.blocking_send(Item::Row { id, version: None, vector, charge, payload })
            .map_err(|_| WriteError::Io(io::Error::other("the writer stopped taking rows")))
    };
    while let Some(r) = merge.next() {
        let (k, v) = r?;
        let (_, id, _) = super::copy::split_copy_key(k).ok_or_else(|| io::Error::other("a copy record that does not read"))?;
        if v.len() <= width || v.len() > bounds.record || v[width] > 1 || (v[width] == 0 && v.len() != width + 1) {
            return Err(WriteError::Io(io::Error::other("a copy record that does not read")));
        }
        if group == Some(id) {
            let differ = |what: &str| WriteError::Io(io::Error::new(io::ErrorKind::InvalidData, format!("copies of row {id} of {name} differ at the write: their {what}")));
            if v[..width] != first[..width] {
                return Err(differ("vectors"));
            }
            if v[width..] != first[width..] {
                return Err(differ("payloads"));
            }
            continue;
        }
        if let Some(done) = group {
            send(done, &first)?;
        }
        first.clear();
        first.extend_from_slice(v);
        group = Some(id);
    }
    if let Some(done) = group {
        send(done, &first)?;
    }
    merge.close()?;
    Ok(())
}

fn spilled(e: super::spill::SpillError) -> WriteError {
    match e {
        super::spill::SpillError::Refused(r) => WriteError::Refused(r),
        super::spill::SpillError::Io(e) => WriteError::Io(e),
    }
}

/// An I/O error as the writer's, a refusal inside it kept one.
fn io_write(e: io::Error) -> WriteError {
    match e.get_ref().and_then(|i| i.downcast_ref::<Refusal>()) {
        Some(r) => WriteError::Refused(r.clone()),
        None => WriteError::Io(e),
    }
}

impl From<Refusal> for WriteError {
    fn from(r: Refusal) -> Self {
        Self::Refused(r)
    }
}

#[cfg(test)]
#[path = "writer_tests.rs"]
mod tests;
