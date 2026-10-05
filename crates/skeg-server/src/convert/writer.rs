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
//!   included). A routed index's copies have to be joined across shards
//!   first; the caller writes those the materialised way.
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
            Refusal::Exceeds { what: format!("the destination's engine, {what}"), requested, reserved, cap }
        }
        _ => Refusal::Overflow { what: format!("the destination's engine, {what}") },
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
    Row { id: u64, version: Option<u64>, vector: Vec<f32>, charge: Tracked<'s>, payload: Option<Vec<u8>> },
    Tombstone { id: u64, version: u64 },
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
            let consumed = handle.block_on(consume(s, ix, tenant, dim, kv, budget, stats, rx));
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
        let payload = look.then(|| match version {
            None => payload_key(tenant, &ix.name, id),
            Some(v) => payload_blob_key(tenant, IndexGeneration::new(ix.generation), &ix.name, id, v),
        });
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
    ix: &IndexPlan,
    tenant: u128,
    dim: usize,
    kv: &SourceKv,
    budget: &Budget,
    stats: &WriterStats,
    rx: tokio::sync::mpsc::Receiver<Item<'_>>,
) -> Result<(), WriteError> {
    let name = ix.name.as_str();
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
                        None => None,
                        Some(key) => match kv.value(&key, budget)? {
                            None => None,
                            Some((value, value_charge)) => {
                                // The rest of the write's share for a payload: its
                                // key, record and write-through copy; the value
                                // itself is the read's charge, carried along.
                                let with = row_write_bytes(name, dim, Some(value.len()));
                                let without = row_write_bytes(name, dim, None);
                                let more = with.zip(without).and_then(|(w, o)| w.checked_sub(o)?.checked_sub(value.len() as u64));
                                let extra = budget.charge_size("a converted payload in flight", more)?;
                                charge.absorb(value_charge);
                                charge.absorb(extra);
                                stats.payloads.fetch_add(1, Ordering::Relaxed);
                                stats.payload_bytes.fetch_add(value.len() as u64, Ordering::Relaxed);
                                Some(value)
                            }
                        },
                    };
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

impl From<Refusal> for WriteError {
    fn from(r: Refusal) -> Self {
        Self::Refused(r)
    }
}

#[cfg(test)]
#[path = "writer_tests.rs"]
mod tests;
