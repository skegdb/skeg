// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Destination KV records written from the source's shards one record at a
//! time. Each record's memory is charged before it is allocated and travels
//! with it to the shard that writes it.
//!
//! Per source shard, one at a time, and per key partition of it
//! ([`SourceParts`]), one at a time:
//!
//! 1. open the partition, the open charged first;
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
use super::budget::{Budget, Refusal};
use super::copy::{PrefixedKeys, destination_key, destination_key_len};
use super::source_kv::SourceParts;
use super::spill::{Largest, Sorter, SpillError, least_charge, sort_quota};
use super::writer::{WriteError, shard_error};
use crate::memory::MemoryReservation;
use crate::shard::{ShardSet, kv_write_bytes, shard_for};

/// Records sent to the shards at once.
pub(super) const IN_FLIGHT: usize = 256;

/// The sort's charge, per source shard, when the budget has room for it.
const SORT: u64 = 16 << 20;

/// What the set of in-flight writes keeps per future: its node, plus the
/// set's stub and queue.
// Allowance for futures-util's node; the watch over parked writes fails if
// it is outgrown.
pub(super) const NODE: u64 = 128;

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
        // Its keys a partition at a time, each partition's own sort and writes.
        let parts = SourceParts::measure(locks, shard, budget).await?;
        stats.source_shards.fetch_add(1, Ordering::Relaxed);
        for part in 0..parts.count()? {
            let kv = parts.open(locks, shard, part, budget).await?;
            // The longest key, for the sort's widest record, and the largest
            // writes this shard sends, for what is in flight beside the sort:
            // counted, not kept. A record's size bounds its value from above.
            let mut longest = 0usize;
            let mut largest = Largest::new(budget, 2 * IN_FLIGHT + 1)?;
            let mut overflow = false;
            kv.for_each_key(|k| {
                longest = longest.max(k.len());
                if shard_for(k, n) == shard
                    && let Some(to) = destination_key_len(k, prefixed)
                {
                    match kv_write_bytes(to, kv.record_size(k).map_or(0, |b| b as usize)) {
                        Some(b) => largest.offer(b),
                        None => overflow = true,
                    }
                }
            });
            let write = |to: Bytes, value: Bytes, credit: MemoryReservation| async move {
                s.set_converted(to, value, credit)
                    .await
                    .map_err(|e| shard_error("writing a KV record", e, cap))
            };
            // A write's future outlives the credit it carries (the shard
            // releases that before answering). The futures are charged to the
            // writer, before the sort, until it is gone.
            let overflowed = || Refusal::Overflow {
                what: "the KV records in flight".into(),
            };
            if overflow {
                return Err(overflowed().into());
            }
            let node = future_size(&write)
                .checked_add(NODE)
                .ok_or_else(overflowed)?;
            // The writes unanswered at once: up to `IN_FLIGHT`, and no more than
            // the budget holds beside the least sort. A write holds its bytes
            // (at most the largest ones, whichever they are), its future's node
            // and what its shard reserves for it, from before it is sent until
            // its task is reaped - past its answer. A shard reaps the ended
            // tasks whenever it admits a write, so beside the unanswered writes
            // there are at most as many answered and not reaped, and the one
            // being made.
            // The node twice: in the writer's set, and with the write's credit
            // for as long as the shard holds it.
            let each = crate::shard::request_tasks_bytes(1)
                .and_then(|t| t.checked_add(node.checked_mul(2)?))
                .ok_or_else(overflowed)?;
            let least = least_charge(longest as u64).ok_or_else(overflowed)?;
            let (cap, reserved) = (budget.cap(), budget.reserved());
            let room = cap
                .saturating_sub(reserved)
                .saturating_sub(least)
                .saturating_sub(each)
                .saturating_sub(NODE);
            let listed = !largest.is_empty();
            // Half of those that fit are the window, the other half the writes
            // answered and not reaped - unless every write there is fits.
            let (held, in_flight, all) = largest.fitting(each, room);
            let window = if all { held } else { held / 2 }.min(IN_FLIGHT);
            if listed && window == 0 {
                let requested = least
                    .saturating_add(each.saturating_mul(2))
                    .saturating_add(NODE);
                return Err(Refusal::Exceeds {
                    what: "a KV record in flight beside the KV sort".into(),
                    requested,
                    reserved,
                    cap,
                }
                .into());
            }
            let _futures = budget.charge_size(
                "the KV writes' futures",
                node.checked_mul(held as u64 + 1)
                    .and_then(|b| b.checked_add(NODE)),
            )?;
            // Beside the sort while it lives: those writes and their shards'
            // reservations. The futures are held above.
            let others = crate::shard::request_tasks_bytes(held + 1)
                .and_then(|t| {
                    t.checked_add(in_flight)?
                        .checked_add(node.checked_mul(held as u64 + 1)?)
                })
                .ok_or_else(overflowed)?;
            let quota = sort_quota(budget, "the KV sort", SORT, 1, others, longest as u64)?;
            let mut sorter = Sorter::new(budget, scratch, quota, longest as u64).map_err(spill)?;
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
            let mut writes = FuturesUnordered::new();
            while let Some(record) = merge.next() {
                let (key, _) = record?;
                // Off its shard: a row's payload blob, written with the row. Any
                // other such key was decided before this ran.
                if shard_for(key, n) != shard {
                    continue;
                }
                let to_len = destination_key_len(key, prefixed).ok_or_else(|| {
                    io::Error::other(
                        "a key whose owner is undeclared: the source should not have been decided",
                    )
                })?;
                // The write's share but the value, the destination key included,
                // before the key is made: the key goes with the request.
                let mut credit = budget
                    .charge_size("a converted record in flight", kv_write_bytes(to_len, 0))?;
                let to = Bytes::from(destination_key(key, prefixed).expect("measured above"));
                let held = kv
                    .value(key, budget)?
                    .ok_or_else(|| io::Error::other("a listed key has no value"))?;
                // Sized while the value still holds its own credit: a refusal
                // here drops the two together.
                let whole = kv_write_bytes(to_len, held.bytes().len())
                    .and_then(|b| b.checked_sub(held.credit()));
                credit
                    .resize(whole.ok_or_else(|| io::Error::other("a record's size overflows"))?)?;
                let value = held.hand_to(&mut credit);
                // The future's node too, while the shard holds the write: a
                // write whose caller went away keeps its node until the shard
                // drops its end of the reply.
                credit.absorb(budget.charge("a converted record's future, handed over", node)?);
                stats.records.fetch_add(1, Ordering::Relaxed);
                stats.key_bytes.fetch_add(to_len as u64, Ordering::Relaxed);
                stats
                    .value_bytes
                    .fetch_add(value.len() as u64, Ordering::Relaxed);
                writes.push(write(to, value, credit.into_reservation()));
                while writes.len() >= window {
                    writes.next().await.expect("one in flight")?;
                }
            }
            while let Some(done) = writes.next().await {
                done?;
            }
            merge.close()?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "kv_stream_tests.rs"]
mod tests;
