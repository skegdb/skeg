// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Destination KV records written from the source's shards one record at a
//! time. Each record's memory is charged before it is allocated and travels
//! with it to the shard that writes it.
//!
//! Per source shard, one at a time:
//!
//! 1. open its value log ([`SourceKv`]), the open charged first;
//! 2. push its keys through the external sort ([`Sorter`]) straight from the
//!    store's index: no key list, index not held across a write;
//! 3. from the sort, in key order: the destination key (source key under the
//!    long-key declaration), its share of the write charged before the key is
//!    made, its value read under its own charge, both sent to the shard
//!    ([`ShardSet::set_converted`]), at most [`IN_FLIGHT`] at once.
//!
//! Every key its shard reaches is written, a reached payload blob included,
//! as the materialised path does. A key its shard does not reach is a row's
//! payload blob: it stays on the row's shard and the vector writer carries
//! it. Anything else undecidable was decided before this runs.
//!
//! The source is read whole first to decide it, and the destination is
//! verified against that read. Only the record writes are streamed.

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

/// What the set of in-flight writes keeps per future: its node, plus the
/// set's stub and queue.
// Allowance for futures-util's node; the watch over parked writes fails if
// it is outgrown.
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
/// [`WriteError::Refused`]: budget or engine refuses memory.
/// [`WriteError::Io`]: anything else, an undecided record included.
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
        // A write's future outlives the credit it carries (the shard
        // releases that before answering). The futures are charged to the
        // writer, before the set is made, until it is gone.
        let node = future_size(&write).checked_add(NODE);
        let _futures = budget.charge_size(
            "the KV writes' futures",
            node.and_then(|b| b.checked_mul(IN_FLIGHT as u64 + 1)).and_then(|b| b.checked_add(NODE)),
        )?;
        let mut writes = FuturesUnordered::new();
        while let Some(record) = merge.next() {
            let (key, _) = record?;
            // Off its shard: a row's payload blob, written with the row. Any
            // other such key was decided before this ran.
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
            let held = kv.value(key, budget)?.ok_or_else(|| io::Error::other("a listed key has no value"))?;
            // Sized while the value still holds its own credit: a refusal
            // here drops the two together.
            let whole = kv_write_bytes(to_len, held.bytes().len()).and_then(|b| b.checked_sub(held.credit()));
            credit.resize(whole.ok_or_else(|| io::Error::other("a record's size overflows"))?)?;
            let value = held.hand_to(&mut credit);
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
    }
    Ok(())
}

#[cfg(test)]
#[path = "kv_stream_tests.rs"]
mod tests;
