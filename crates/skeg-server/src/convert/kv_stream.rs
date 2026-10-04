//! The destination's KV records written from the source's shards a record
//! at a time, with what each holds charged before it is allocated and
//! carried with it to the shard that writes it.
//!
//! # Shape
//!
//! Per source shard, one at a time:
//!
//! 1. its value log is opened ([`SourceKv`]), the open charged first;
//! 2. its keys are put through the external sort ([`Sorter`]), straight from
//!    the store's index: no list of them is made, and the index is not held
//!    across a write;
//! 3. from the sort, in key order: the record's destination key - the
//!    source's key, under the declaration of whose its long keys are - its
//!    share of the write charged before the key is made, its value read
//!    under a charge of its own, both carried to the shard
//!    ([`ShardSet::set_converted`]), at most [`IN_FLIGHT`] at once.
//!
//! Every key of the source its shard reaches is written - a payload blob
//! that happens to be reached as much as any other record, as the
//! materialised path carries it. A key its shard does not reach is a row's
//! payload blob, kept on the row's shard and carried with the row by the
//! vector writer; what else could make a key undecidable is decided before
//! this runs.
//!
//! # Scope of this piece
//!
//! The source is still read whole first, to decide it, and the destination
//! is verified against that read: this piece writes the records streamed.

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use futures_util::stream::{FuturesUnordered, StreamExt};

use super::SourceLocks;
use super::budget::Budget;
use super::copy::{PrefixedKeys, destination_key, destination_key_len};
use super::source_kv::SourceKv;
use super::spill::{SpillError, Sorter};
use super::writer::{WriteError, shard_error};
use crate::memory::MemoryReservation;
use crate::shard::{ShardSet, kv_write_bytes, shard_for};

/// Records sent to the shards at once.
pub(super) const IN_FLIGHT: usize = 256;

/// The sort's charge, per source shard.
const SORT: u64 = 16 << 20;

/// What the set running the writes keeps around each one's future: its
/// node, and the set's own stub and queue.
// ponytail: a declared allowance - futures-util's node is about 80 bytes
// around the future; the watch over writes parked once answered fails if it
// outgrows it.
const NODE: u64 = 128;

/// The size of the futures `f` makes.
fn future_size<F>(_: &impl Fn(Bytes, Bytes, MemoryReservation) -> F) -> u64 {
    std::mem::size_of::<F>() as u64
}

/// What a KV writer did, in totals: read by the run's trace.
#[derive(Debug, Default)]
pub(crate) struct KvStats {
    pub source_shards: AtomicU64,
    pub records: AtomicU64,
    pub key_bytes: AtomicU64,
    pub value_bytes: AtomicU64,
}

fn spill(e: SpillError) -> WriteError {
    match e {
        SpillError::Refused(r) => WriteError::Refused(r),
        SpillError::Io(e) => WriteError::Io(e),
    }
}

/// Write every record of every source shard into `s`.
///
/// # Errors
/// [`WriteError::Refused`] when the budget or the engine refuses memory;
/// [`WriteError::Io`] otherwise, an undecided record included.
pub(crate) async fn write_kv(
    s: &ShardSet,
    locks: &SourceLocks,
    budget: &Budget,
    prefixed: PrefixedKeys,
    scratch: &Path,
    stats: &KvStats,
) -> Result<(), WriteError> {
    let n = locks.shards().len();
    let cap = budget.cap();
    for shard in locks.shards() {
        let kv = SourceKv::open(locks, shard, budget).await?;
        stats.source_shards.fetch_add(1, Ordering::Relaxed);
        // The longest key, for the sort's widest record: counted, not kept.
        let mut longest = 0usize;
        kv.for_each_key(|k| longest = longest.max(k.len()));
        let mut sorter = Sorter::new(budget, scratch, SORT, longest as u64).map_err(spill)?;
        let mut failed = None;
        kv.for_each_key(|k| {
            if failed.is_none()
                && let Err(e) = sorter.push(k, &[])
            {
                failed = Some(e);
            }
        });
        if let Some(e) = failed {
            return Err(spill(e));
        }
        let mut merge = sorter.finish().map_err(spill)?;
        let write = |to: Bytes, value: Bytes, credit: MemoryReservation| async move {
            s.set_converted(to, value, credit).await.map_err(|e| shard_error("writing a KV record", e, cap))
        };
        // The writes' futures outlive the credit each carries, which the
        // shard releases before it answers: theirs is the writer's, charged
        // before the set is made and held until it is gone.
        let node = future_size(&write).checked_add(NODE);
        let _futures = budget.charge_size(
            "the KV writes' futures",
            node.and_then(|b| b.checked_mul(IN_FLIGHT as u64 + 1)).and_then(|b| b.checked_add(NODE)),
        )?;
        let mut writes = FuturesUnordered::new();
        while let Some(record) = merge.next() {
            let (key, _) = record?;
            // A key its shard does not reach is a row's payload blob, kept on
            // the row's shard and carried with the row; anything else of the
            // kind left the source undecided before this ran.
            if shard_for(key, n) != shard {
                continue;
            }
            let to_len = destination_key_len(key, prefixed).ok_or_else(|| {
                io::Error::other("a key whose owner is undeclared: the source should not have been decided")
            })?;
            // The write's share but the value, the destination key included,
            // before the key is made: the key goes with the request.
            let mut credit = budget.charge_size("a converted record in flight", kv_write_bytes(to_len, 0))?;
            let to = Bytes::from(destination_key(key, prefixed).expect("measured above"));
            let (value, value_charge) = kv.value(key, budget)?.ok_or_else(|| io::Error::other("a listed key has no value"))?;
            let whole = kv_write_bytes(to_len, value.len()).and_then(|b| b.checked_sub(value_charge.bytes()));
            credit.resize(whole.ok_or_else(|| io::Error::other("a record's size overflows"))?)?;
            credit.absorb(value_charge);
            stats.records.fetch_add(1, Ordering::Relaxed);
            stats.key_bytes.fetch_add(to_len as u64, Ordering::Relaxed);
            stats.value_bytes.fetch_add(value.len() as u64, Ordering::Relaxed);
            writes.push(write(to, value, credit.into_reservation()));
            while writes.len() >= IN_FLIGHT {
                writes.next().await.expect("one in flight")?;
            }
        }
        while let Some(done) = writes.next().await {
            done?;
        }
        merge.close()?;
        drop(kv);
    }
    Ok(())
}

#[cfg(test)]
#[path = "kv_stream_tests.rs"]
mod tests;
