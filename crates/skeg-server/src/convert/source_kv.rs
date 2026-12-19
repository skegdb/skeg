// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A source shard's value log opened read-only, whole or a key partition at a
//! time, for the conversion's phases that read its keys and values.
//!
//! The shard is read beneath the directory the source's locks hold, measure
//! and open alike: every file opened relative to it, no link followed, a
//! regular file or an error. A name repointed after locking is never
//! followed, a FIFO never waited on.
//!
//! Memory, in the order taken:
//!
//! 0. **Measuring** reads what recovery will read, a window at a time. What
//!    it keeps (segment ids, counted before listing; the ids the snapshot
//!    names; the window; a wider record's buffer, sized from its header,
//!    decodable or not) is charged before allocation, or the open is
//!    refused.
//! 1. **Before the open**, its whole cost is charged: the key index as it
//!    will stand ([`key_index_bytes`] of the keys and key bytes the files can
//!    hold) and what recovery holds meanwhile (snapshot read and decoded,
//!    the tail's summary). All from [`skeg_core::vlog::open_bound`]: file
//!    lengths plus one pass over the snapshot through a small buffer. A
//!    shard whose bound does not fit is refused before any allocation.
//!    Its table of tenants is charged as recovery fills it, and held by that
//!    table: how many tenants the files hold is not known before.
//! 2. **After the open**, the charge shrinks to the index and the store's
//!    own structures. The value cache is one byte, so a read keeps nothing.
//! 3. **Each value** is charged before it is read at twice its record's size
//!    (the record read and the value decoded), then narrowed to the value.
//!    The charge goes with the value to whoever writes it. The read runs on
//!    the caller's thread: on the blocking pool, the task and its thread are
//!    freed by the runtime after the read returns.
//!
//! One shard at a time: the caller drops one before opening the next.
//!
//! The bound is the files', not the live keys': a store with a stale or
//! missing snapshot is charged for every segment's worth of keys.
//!
//! A shard whose whole open does not fit what is free when it is measured
//! opens a key partition at a time ([`SourceParts`]): its keys counted by
//! bucket in the same measure, and split into the fewest partitions whose
//! largest open fits half of what is free, the rest left to the work beside
//! it. Each partition's open is charged before it, as a whole shard's is,
//! and recovers only its keys; one partition is open at a time. A bucket
//! that alone does not fit is refused by name: the resident index of one
//! bucket is this path's limit. Each partition reads the shard's files
//! again.

use std::io;

use bytes::Bytes;
use skeg_core::partition::{KEY_BUCKETS, KeyPartition};
use skeg_core::vlog::{BoundedGet, OpenBound, PartitionedBound, VLog};

use super::SourceLocks;
use super::budget::{Budget, Charge, key_index_bytes};
use super::source072::stream::StreamError;

/// What measuring a shard holds before its scan window: the shard's
/// directory, path and lock handle.
// Allowance; the allocator check over the open fails if it is outgrown.
pub(crate) const MEASURING_FIXED: u64 = 4 << 10;

/// What an open of `bound` leaves held (key index and the store's own
/// structures), and its peak while it runs. `None` on overflow.
#[must_use]
pub(crate) fn open_bytes(bound: &OpenBound) -> Option<(u64, u64)> {
    let held = key_index_bytes(bound.keys, bound.key_bytes)?.checked_add(bound.resident)?;
    Some((held, held.checked_add(bound.scratch)?))
}

/// An open source shard's value log and the credit its index holds.
///
/// Field order is drop order: store first, credit after, on every path.
/// Opened read-only, the store runs no committer and registers with none:
/// nothing outlives its drop.
pub(crate) struct SourceKv {
    vlog: VLog,
    _index: Charge,
    /// The keys its index holds.
    part: KeyPartition,
    /// The most its open was charged at once: the measure and the open's
    /// own charge, its table of tenants.
    admitted: u64,
    /// The shard, and its values read so far: where a test makes a read fail.
    #[cfg(any(test, feature = "failpoints"))]
    at: (usize, std::sync::atomic::AtomicUsize),
    /// Last: what the store left once it and its credit are gone.
    #[cfg(test)]
    _watched: watched::Opened,
}

impl SourceKv {
    /// The most opening this shard was charged at once.
    pub(crate) fn admitted(&self) -> u64 {
        self.admitted
    }

    /// Open shard `shard` of the source whole, its whole cost charged first.
    ///
    /// # Errors
    /// Budget refusal, or I/O measuring or opening it.
    #[cfg(test)]
    pub(crate) async fn open(
        locks: &SourceLocks,
        shard: usize,
        budget: &Budget,
    ) -> Result<Self, StreamError> {
        let parts = SourceParts::measure(locks, shard, budget).await?;
        parts
            .open_part(locks, shard, KeyPartition::WHOLE, budget)
            .await
    }

    /// Whether `key` is one this store's partition holds: a key it does not
    /// hold is not absent, it is read from another partition's store.
    pub(crate) fn holds(&self, key: &[u8]) -> bool {
        self.part.holds(key)
    }

    /// The keys its index holds.
    pub(crate) fn partition(&self) -> KeyPartition {
        self.part
    }

    /// Visit every key the shard holds, borrowed from its index: no list of
    /// them is made.
    pub(crate) fn for_each_key(&self, f: impl FnMut(&[u8])) {
        self.vlog.for_each_key(f);
    }

    /// The size of the record at `key`, its value within it; `None` when the
    /// shard holds no such key.
    pub(crate) fn record_size(&self, key: &[u8]) -> Option<u32> {
        debug_assert!(
            self.part.holds(key),
            "the size of a key its open partition does not hold"
        );
        self.vlog.record_size(key)
    }

    /// The value at `key` with the credit covering it; `None` if absent.
    ///
    /// # Errors
    /// Budget refusal, I/O, or a damaged record.
    pub(crate) fn value(
        &self,
        key: &[u8],
        budget: &Budget,
    ) -> Result<Option<SourceValue>, StreamError> {
        if !self.part.holds(key) {
            return Err(StreamError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a source read of a key its open partition does not hold",
            )));
        }
        #[cfg(any(test, feature = "failpoints"))]
        {
            let k = self.at.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let key = format!("shard-{}:value:{k}", self.at.0);
            crate::fp_at!(
                crate::failpoint::WriteFailpoint::SourceReadError,
                &key,
                Err(StreamError::Io(io::Error::other(
                    "failpoint: a source read failed"
                )))
            );
        }
        let Some(size) = self.vlog.record_size(key) else {
            return Ok(None);
        };
        let mut charge = budget
            .charge("a source value in flight", u64::from(size) * 2)
            .map_err(StreamError::Refused)?;
        // On the caller's thread: a blocking-pool task is freed after it
        // returns, past the credit that covered it.
        let value = match self
            .vlog
            .get_bounded_sync(key, size)
            .map_err(|e| io::Error::other(e.to_string()))?
        {
            BoundedGet::Found(v) => v,
            BoundedGet::Missing => return Ok(None),
            BoundedGet::Oversize { record_bytes } => {
                return Err(StreamError::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("a source record grew from {size} to {record_bytes} bytes while held"),
                )));
            }
        };
        charge
            .resize(value.len() as u64)
            .map_err(StreamError::Refused)?;
        Ok(Some(SourceValue { value, charge }))
    }
}

/// Its close measured from its first step: what the store held and did not
/// free is told apart from what others allocated while it was open.
#[cfg(test)]
impl Drop for SourceKv {
    fn drop(&mut self) {
        self._watched.closing();
    }
}

/// Source opens and the bytes their recoveries read, for a run's report.
pub(crate) static SOURCE_OPENS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static SOURCE_BYTES_READ: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// The most partitions a source shard was split into.
#[cfg(test)]
pub(crate) static SOURCE_PARTITIONS_MOST: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// A source shard measured once, its keys counted by bucket, and split into
/// the fewest key partitions that open within the budget: whole when the
/// whole open fits what is free at the measure, else each partition within
/// half of it, the other half left to the work beside it. Holds its counts
/// under credit until it is dropped.
pub(crate) struct SourceParts {
    bound: PartitionedBound,
    of: Result<u16, super::budget::Refusal>,
    /// The most measuring held at once.
    window: u64,
    counts: Charge,
}

impl SourceParts {
    /// Measure shard `shard` of the source, what it holds charged as it
    /// grows.
    ///
    /// # Errors
    /// Budget refusal, or I/O measuring it.
    pub(crate) async fn measure(
        locks: &SourceLocks,
        shard: usize,
        budget: &Budget,
    ) -> Result<Self, StreamError> {
        use skeg_core::vlog::PARTITIONED_BOUND_BYTES;
        // The path, the lock taken for it and the counts by bucket, then the
        // scan's window beside them.
        let fixed = MEASURING_FIXED + PARTITIONED_BOUND_BYTES;
        let mut measuring = budget
            .charge("measuring a source shard", fixed)
            .map_err(StreamError::Refused)?;
        let (bound, window) = {
            let (dir, _lock, _path) = locks.shard_dir(shard)?;
            let mut refused = None;
            let mut window = fixed;
            let measured = skeg_core::vlog::open_bound_partitioned(
                skeg_core::vlog::Root::Dir(dir),
                &mut |total| match measuring.resize(total.saturating_add(fixed)) {
                    Ok(()) => {
                        window = window.max(measuring.bytes());
                        std::ops::ControlFlow::Continue(())
                    }
                    Err(r) => {
                        refused = Some(r);
                        std::ops::ControlFlow::Break(())
                    }
                },
            );
            let bound = match (measured, refused) {
                (Ok(b), _) => b,
                (Err(_), Some(r)) => return Err(StreamError::Refused(r)),
                (Err(e), None) => return Err(StreamError::Io(e)),
            };
            (bound, window)
        };
        // The scan's window went with the measure; the counts stay.
        measuring
            .resize(PARTITIONED_BOUND_BYTES)
            .expect("a charge shrinks");
        let of = partitions(&bound, budget);
        #[cfg(test)]
        if let Ok(of) = of {
            SOURCE_PARTITIONS_MOST.fetch_max(u64::from(of), std::sync::atomic::Ordering::Relaxed);
        }
        Ok(Self {
            bound,
            of,
            window,
            counts: measuring,
        })
    }

    /// How many partitions the shard opens in, one at a time.
    ///
    /// # Errors
    /// Even the smallest partition does not fit.
    pub(crate) fn count(&self) -> Result<u16, StreamError> {
        self.of.clone().map_err(StreamError::Refused)
    }

    /// Partition `part` of [`Self::count`], opened.
    ///
    /// # Errors
    /// As [`Self::count`]; budget refusal, or I/O opening it.
    pub(crate) async fn open(
        &self,
        locks: &SourceLocks,
        shard: usize,
        part: u16,
        budget: &Budget,
    ) -> Result<SourceKv, StreamError> {
        let of = self.count()?;
        let part = KeyPartition::new(part, of).ok_or_else(|| {
            StreamError::Io(io::Error::other(format!("no partition {part} of {of}")))
        })?;
        self.open_part(locks, shard, part, budget).await
    }

    async fn open_part(
        &self,
        locks: &SourceLocks,
        shard: usize,
        part: KeyPartition,
        budget: &Budget,
    ) -> Result<SourceKv, StreamError> {
        #[cfg(test)]
        let watching = watched::Opening::begin();
        // The path and the lock, until the open's charge is taken.
        let fixed = budget
            .charge("a source shard's directory and lock", MEASURING_FIXED)
            .map_err(StreamError::Refused)?;
        let (dir, lock, path) = locks.shard_dir(shard)?;
        let (index, opening) = match open_bytes(&self.bound.of(part)) {
            Some(b) => b,
            None => {
                return Err(StreamError::Refused(super::budget::Refusal::Overflow {
                    what: "a source shard's key index".into(),
                }));
            }
        };
        let mut charge = budget
            .charge("a source shard's key index and its recovery", opening)
            .map_err(StreamError::Refused)?;
        let admitted = self
            .window
            .max(charge.bytes() + fixed.bytes() + self.counts.bytes());
        drop(fixed);
        let (tenants, refused) = budget.held_table("a source shard's table of tenants");
        let vlog = VLog::open_read_only_part(dir, &path, lock, tenants, &self.bound, part)
            .await
            .map_err(|e| match refused.lock().take() {
                Some(r) => StreamError::Refused(r),
                None => StreamError::Io(io::Error::other(format!("{}: {e}", path.display()))),
            })?;
        SOURCE_OPENS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        SOURCE_BYTES_READ.fetch_add(self.bound.read_bytes, std::sync::atomic::Ordering::Relaxed);
        vlog.set_cache_budget(1);
        charge.resize(index).map_err(StreamError::Refused)?;
        let table = vlog.tenant_table().1;
        let admitted = admitted + table;
        #[cfg(test)]
        let held = charge.bytes() + table;
        Ok(SourceKv {
            vlog,
            _index: charge,
            part,
            admitted,
            #[cfg(any(test, feature = "failpoints"))]
            at: (shard, std::sync::atomic::AtomicUsize::new(0)),
            #[cfg(test)]
            _watched: watching.opened(admitted, held),
        })
    }
}

/// The fewest partitions `bound` opens in under `budget` as it stands: one
/// when the whole open fits what is free, else the fewest whose largest
/// fits half of it. `KEY_BUCKETS` partitions are the most: past them a
/// bucket alone does not fit, refused by name.
fn partitions(bound: &PartitionedBound, budget: &Budget) -> Result<u16, super::budget::Refusal> {
    use super::budget::Refusal;
    let overflow = || Refusal::Overflow {
        what: "a source shard's key index".into(),
    };
    let largest = |of: u16| -> Option<u64> {
        (0..of).try_fold(0u64, |most, p| {
            Some(most.max(open_bytes(&bound.of(KeyPartition::new(p, of)?))?.1))
        })
    };
    let (cap, reserved) = (budget.cap(), budget.reserved());
    let free = cap.saturating_sub(reserved);
    if largest(1).ok_or_else(overflow)? <= free {
        return Ok(1);
    }
    let mut of = 2u16;
    loop {
        let most = largest(of).ok_or_else(overflow)?;
        if most <= free / 2 {
            return Ok(of);
        }
        if usize::from(of) == KEY_BUCKETS {
            return Err(Refusal::Exceeds {
                what: "a source shard's largest key partition, twice over for the work beside it"
                    .into(),
                requested: most.saturating_mul(2),
                reserved,
                cap,
            });
        }
        of *= 2;
    }
}

/// A source value and the credit covering it, released after it however
/// the holder drops it: the fields drop in order, and none is bound apart.
#[derive(Debug)]
pub(crate) struct SourceValue {
    value: Bytes,
    charge: Charge,
}

impl SourceValue {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.value
    }

    /// The credit covering the value.
    pub(crate) fn credit(&self) -> u64 {
        self.charge.bytes()
    }

    /// The value handed on, its credit merged into `into`'s, nothing
    /// released between: once `into` is sized, the last step of a handoff.
    pub(crate) fn hand_to(self, into: &mut impl Absorbs) -> Bytes {
        into.absorb(self.charge);
        self.value
    }
}

/// A holder that takes a credit into its own, releasing none of it.
pub(crate) trait Absorbs {
    fn absorb(&mut self, credit: Charge);
}

impl Absorbs for Charge {
    fn absorb(&mut self, credit: Charge) {
        Self::absorb(self, credit);
    }
}

#[cfg(test)]
mod credit_tests {
    use super::*;

    #[test]
    fn a_source_open_and_drop_keeps_its_bookkeeping_on_credit() {
        const CHILD: &str = "SKEG_TEST_SOURCE_OPEN_CREDIT";
        const NAME: &str = "convert::source_kv::credit_tests::a_source_open_and_drop_keeps_its_bookkeeping_on_credit";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact", "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            println!("{}", String::from_utf8_lossy(&out.stdout));
            assert!(
                out.status.success(),
                "source open bookkeeping escaped credit\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        use skeg_core::failpoint::detach_gate;
        let root = tempfile::TempDir::new().unwrap();
        crate::convert::test_store::write(root.path(), 1, &[]);
        // Where a shared committer runs, the writing store's files are
        // detached by it on its own thread, held at the gate here and let go
        // inside the watch: a detach that ends while another store opens is
        // not the open's. Per-file durability has no shared committer, and
        // nothing reaches the gate.
        let shared = skeg_platform::resolve_durability_model()
            == skeg_platform::DurabilityModel::DeviceGlobal;
        let gate = shared.then(detach_gate::close);
        let (entered, done) = detach_gate::counts();
        rt.block_on(async {
            let log = VLog::open(&root.path().join("shard-0")).await.unwrap();
            log.set(b"key", b"value", skeg_core::Durability::Kernel)
                .await
                .unwrap();
            log.flush().await.unwrap();
        });
        if shared {
            detach_gate::wait(|e, _| e > entered);
        }
        let locks = crate::convert::lock_reopened(root.path()).unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let seen = crate::convert::unrecorded(|| {
            rt.block_on(async {
                crate::counting_allocator::deficit_trace::arm();
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                if let Some(gate) = gate {
                    drop(gate);
                    let mut done = detach_gate::wait(|_, d| d > done).1;
                    while detach_gate::table().0 != 0 {
                        done = detach_gate::wait(|_, d| d > done).1;
                    }
                }
                let kv = SourceKv::open(&locks, 0, &budget).await.unwrap();
                drop(kv);
                watch.finish()
            })
        });
        crate::counting_allocator::deficit_trace::print();
        println!(
            "SOURCE-OPEN deficit={} reserved={}",
            seen.deficit,
            budget.reserved()
        );
        assert_eq!(budget.reserved(), 0);
        assert_eq!(seen.deficit, 0, "source open bookkeeping escaped credit");
    }

    /// A source of `tenants` tenants, one key each, locked; its directory
    /// with it.
    fn source_of_tenants(
        rt: &tokio::runtime::Runtime,
        tenants: u128,
    ) -> (tempfile::TempDir, crate::convert::SourceLocks) {
        let root = tempfile::TempDir::new().unwrap();
        crate::convert::test_store::write(root.path(), 1, &[]);
        rt.block_on(async {
            let log = VLog::open(&root.path().join("shard-0")).await.unwrap();
            for t in 0..tenants {
                log.set(
                    &skeg_core::keyspace::stored(t + 1, b"k"),
                    b"v",
                    skeg_core::Durability::Relaxed,
                )
                .await
                .unwrap();
            }
            log.flush().await.unwrap();
        });
        let locks = crate::convert::lock_reopened(root.path()).unwrap();
        (root, locks)
    }

    /// A source shard whose tenants' table does not fit is refused as a
    /// budget refusal that names it, not as a storage error, with nothing
    /// left held: on a budget with room for the open's whole charge and what
    /// measuring it held, nothing more.
    #[test]
    fn a_source_shard_s_tenant_table_past_the_budget_is_a_budget_refusal() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (root, locks) = source_of_tenants(&rt, 15_000);
        let mut window = 0;
        let bound = skeg_core::vlog::open_bound_within(
            skeg_core::vlog::Root::Path(&root.path().join("shard-0")),
            &mut |total| {
                window = window.max(total);
                std::ops::ControlFlow::Continue(())
            },
        )
        .unwrap();
        let (_, opening) = open_bytes(&bound).unwrap();
        let measuring = MEASURING_FIXED + window;
        // 15 000 tenants grow a table from 16 384 buckets to 32 768, both at
        // once, of 33 B and more each.
        assert!(
            measuring < (16_384 + 32_768) * 33,
            "the fixture's room of {measuring} B holds its table"
        );
        let budget = Budget::new(opening + measuring).unwrap();
        match rt.block_on(SourceKv::open(&locks, 0, &budget)) {
            Ok(_) => panic!("opened with no room for its table of tenants"),
            Err(StreamError::Refused(r)) => assert!(
                r.to_string().contains("table of tenants"),
                "refused for another reason: {r}"
            ),
            Err(StreamError::Io(e)) => panic!("a storage error for a table past the budget: {e}"),
        }
        assert_eq!(budget.reserved(), 0, "a refused open left credit held");
    }

    /// What a measure holds, it holds while it runs: the scan window its
    /// charge follows is freed by the time the measure returns. That is what
    /// lets an open's charge be taken with the measure's back at its fixed
    /// part, here and for a destination.
    #[test]
    fn a_measure_s_window_is_freed_when_the_measure_returns() {
        use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (root, _locks) = source_of_tenants(&rt, 300);
        let dir = root.path().join("shard-0");
        let mut window = 0;
        let before = live_bytes();
        reset_peak();
        let bound =
            skeg_core::vlog::open_bound_within(skeg_core::vlog::Root::Path(&dir), &mut |total| {
                window = window.max(total);
                std::ops::ControlFlow::Continue(())
            });
        let (peak, after) = (peak_bytes() - before, live_bytes() - before);
        bound.unwrap();
        assert!(
            window > MEASURING_FIXED && peak > MEASURING_FIXED as isize,
            "the measure held no window ({window} asked, {peak} allocated): the test proves nothing"
        );
        assert!(
            after <= MEASURING_FIXED as isize,
            "the measure kept {after} B past its return, its charge back at {MEASURING_FIXED}"
        );
    }

    /// The measure's scan window and the open's own charge are never held
    /// together: an open is admitted for the larger, each beside the
    /// measure's counts by bucket, with its tenants' table, and fits a budget
    /// of that and the table once more (a table that grows holds its old
    /// allocation with the new), short of the two summed.
    #[test]
    fn a_source_shard_opens_within_the_larger_of_its_measure_and_its_open() {
        use skeg_core::vlog::PARTITIONED_BOUND_BYTES as COUNTS;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (root, locks) = source_of_tenants(&rt, 300);
        let mut window = 0;
        let bound = skeg_core::vlog::open_bound_partitioned(
            skeg_core::vlog::Root::Path(&root.path().join("shard-0")),
            &mut |total| {
                window = window.max(total);
                std::ops::ControlFlow::Continue(())
            },
        )
        .unwrap();
        let (_, opening) = open_bytes(&bound.of(KeyPartition::WHOLE)).unwrap();
        assert!(
            window > 0 && opening > 0,
            "the fixture measures and opens something"
        );
        let roomy = Budget::new(1 << 30).unwrap();
        let kv = rt.block_on(SourceKv::open(&locks, 0, &roomy)).unwrap();
        let table = kv.vlog.tenant_table().1;
        assert_eq!(
            kv.admitted(),
            (MEASURING_FIXED + COUNTS + window).max(opening + MEASURING_FIXED + COUNTS) + table
        );
        let admitted = kv.admitted();
        drop(kv);
        assert!(
            admitted + table < MEASURING_FIXED + COUNTS + window + opening,
            "the fixture's window and open are each more than its table twice"
        );
        let exact = Budget::new(admitted + table).unwrap();
        drop(rt.block_on(SourceKv::open(&locks, 0, &exact)).unwrap());
        assert_eq!(exact.reserved(), 0);
    }

    /// A source of `keys` anonymous keys, locked; its directory with it.
    fn source_of_keys(
        rt: &tokio::runtime::Runtime,
        keys: u64,
    ) -> (tempfile::TempDir, crate::convert::SourceLocks) {
        let root = tempfile::TempDir::new().unwrap();
        crate::convert::test_store::write(root.path(), 1, &[]);
        rt.block_on(async {
            let log = VLog::open(&root.path().join("shard-0")).await.unwrap();
            for i in 0..keys {
                log.set(
                    format!("key-{i:08}").as_bytes(),
                    &[(i % 251) as u8; 24],
                    skeg_core::Durability::Relaxed,
                )
                .await
                .unwrap();
            }
            log.write_snapshot().await.unwrap();
            log.set(
                b"key-00000003",
                b"overwritten",
                skeg_core::Durability::Relaxed,
            )
            .await
            .unwrap();
            log.del(b"key-00000004", skeg_core::Durability::Relaxed)
                .await
                .unwrap();
            log.flush().await.unwrap();
        });
        let locks = crate::convert::lock_reopened(root.path()).unwrap();
        (root, locks)
    }

    /// A shard whose whole open does not fit what is free opens a partition
    /// at a time, each within half of it: the partitions' keys are the whole
    /// shard's, each once and with its value; a key a partition does not
    /// hold is an error to read there, never absent; nothing stays held.
    #[test]
    fn a_shard_past_what_is_free_opens_a_partition_at_a_time() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_root, locks) = source_of_keys(&rt, 20_000);
        let roomy = Budget::new(1 << 30).unwrap();
        let whole = rt
            .block_on(SourceParts::measure(&locks, 0, &roomy))
            .unwrap();
        assert_eq!(whole.count().unwrap(), 1);
        let (_, peak) = open_bytes(&whole.bound.of(KeyPartition::WHOLE)).unwrap();
        let mut expected = std::collections::BTreeMap::new();
        let kv = rt.block_on(whole.open(&locks, 0, 0, &roomy)).unwrap();
        kv.for_each_key(|k| {
            expected.insert(k.to_vec(), ());
        });
        let expected: std::collections::BTreeMap<Vec<u8>, Vec<u8>> = expected
            .into_keys()
            .map(|k| {
                let v = kv.value(&k, &roomy).unwrap().unwrap().bytes().to_vec();
                (k, v)
            })
            .collect();
        drop(kv);
        drop(whole);
        assert_eq!(
            expected.get(&b"key-00000003"[..]).map(Vec::as_slice),
            Some(&b"overwritten"[..])
        );
        assert!(!expected.contains_key(&b"key-00000004"[..]) && expected.len() == 19_999);
        // Room for the measure and for less than the whole open.
        let tight = Budget::new(peak * 3 / 4).unwrap();
        let parts = rt
            .block_on(SourceParts::measure(&locks, 0, &tight))
            .unwrap();
        let of = parts.count().unwrap();
        assert!(
            of > 1,
            "{of} partitions for an open of {peak} B under {} B",
            tight.cap()
        );
        let mut union = std::collections::BTreeMap::new();
        for p in 0..of {
            let kv = rt.block_on(parts.open(&locks, 0, p, &tight)).unwrap();
            let (_, opening) =
                open_bytes(&parts.bound.of(KeyPartition::new(p, of).unwrap())).unwrap();
            assert!(
                opening <= (tight.cap() - skeg_core::vlog::PARTITIONED_BOUND_BYTES) / 2,
                "partition {p} opens at {opening} B"
            );
            let mut keys = Vec::new();
            kv.for_each_key(|k| keys.push(k.to_vec()));
            for k in keys {
                let v = kv
                    .value(&k, &tight)
                    .unwrap()
                    .expect("a listed key has a value")
                    .bytes()
                    .to_vec();
                assert!(union.insert(k, v).is_none(), "a key in two partitions");
            }
            let outside = expected
                .keys()
                .find(|k| !kv.holds(k))
                .expect("a key of another partition");
            match kv.value(outside, &tight) {
                Err(StreamError::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::InvalidInput),
                other => panic!(
                    "a key outside the partition read as {:?}",
                    other.map(|v| v.is_some())
                ),
            }
        }
        assert_eq!(union, expected);
        drop(parts);
        assert_eq!(tight.reserved(), 0);
    }

    /// A partition's open refused at either of its two charges, its directory
    /// and lock or its key index, the one before it opened and closed: a
    /// refusal by name, nothing held past the shard's counts while the
    /// refusal is alive, and the same partition opening once nothing refuses
    /// it. The table of tenants grows on the governor, not through these
    /// charges; its guard and its error are the same `open_part` for a
    /// partition and for the whole shard, refused in
    /// `a_source_shard_s_tenant_table_past_the_budget_is_a_budget_refusal`.
    #[test]
    fn a_partition_refused_at_either_charge_leaves_only_the_counts_held() {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_root, locks) = source_of_keys(&rt, 20_000);
        let roomy = Budget::new(1 << 30).unwrap();
        let whole = rt
            .block_on(SourceParts::measure(&locks, 0, &roomy))
            .unwrap();
        let (_, peak) = open_bytes(&whole.bound.of(KeyPartition::WHOLE)).unwrap();
        drop(whole);
        let budget = Budget::new(peak * 3 / 4).unwrap();
        let parts = rt
            .block_on(SourceParts::measure(&locks, 0, &budget))
            .unwrap();
        assert!(
            parts.count().unwrap() > 1,
            "the shard opens whole: the switch is not reached"
        );
        let counts = budget.reserved();
        drop(rt.block_on(parts.open(&locks, 0, 0, &budget)).unwrap());
        assert_eq!(
            budget.reserved(),
            counts,
            "the first partition left credit held"
        );
        let mut refused = Vec::new();
        for k in 0.. {
            budget
                .asks()
                .refuse
                .store(budget.asks().seen.load(Acquire) + k, Release);
            match rt.block_on(parts.open(&locks, 0, 1, &budget)) {
                Ok(kv) => {
                    drop(kv);
                    break;
                }
                Err(StreamError::Refused(r)) => {
                    assert_eq!(
                        budget.reserved(),
                        counts,
                        "a refused partition left credit held, at ask {k}"
                    );
                    refused.push(r.to_string());
                }
                Err(StreamError::Io(e)) => panic!("a storage error at ask {k}: {e}"),
            }
        }
        budget.asks().refuse.store(u64::MAX, Release);
        assert_eq!(
            refused.len(),
            2,
            "refused at other than the open's two charges: {refused:?}"
        );
        assert!(
            refused[0].contains("a source shard's directory and lock"),
            "first refusal: {}",
            refused[0]
        );
        assert!(
            refused[1].contains("a source shard's key index and its recovery"),
            "second refusal: {}",
            refused[1]
        );
        drop(parts);
        assert_eq!(budget.reserved(), 0);
    }

    /// The fewest partitions whose largest fits half of what is free, or a
    /// refusal that names the partition when even a bucket alone does not.
    #[test]
    fn a_shard_is_split_into_the_fewest_partitions_that_fit_or_refused_by_name() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (_root, locks) = source_of_keys(&rt, 20_000);
        let roomy = Budget::new(1 << 30).unwrap();
        let parts = rt
            .block_on(SourceParts::measure(&locks, 0, &roomy))
            .unwrap();
        let largest = |of: u16| {
            (0..of)
                .map(|p| {
                    open_bytes(&parts.bound.of(KeyPartition::new(p, of).unwrap()))
                        .unwrap()
                        .1
                })
                .max()
                .unwrap()
        };
        let (one, two, four) = (largest(1), largest(2), largest(4));
        assert!(one > two && two > four, "{one} {two} {four}");
        // Free: exactly twice the largest of four, short of twice two's.
        let budget = Budget::new(2 * four).unwrap();
        assert_eq!(partitions(&parts.bound, &budget).unwrap(), 4);
        let budget = Budget::new(2 * four - 1).unwrap();
        assert!(partitions(&parts.bound, &budget).unwrap() > 4);
        let budget = Budget::new(one).unwrap();
        assert_eq!(partitions(&parts.bound, &budget).unwrap(), 1);
        // Less free than any partition twice over.
        let budget = Budget::new(1 << 20).unwrap();
        let _held = budget.charge("beside", (1 << 20) - 1000).unwrap();
        let refused = partitions(&parts.bound, &budget).unwrap_err().to_string();
        assert!(refused.contains("largest key partition"), "{refused}");
    }

    /// An open source shard holds a credit for its tenants' table beside its
    /// index's, and both go with it.
    #[test]
    fn a_source_shard_holds_credit_for_its_tenant_table() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (root, locks) = source_of_tenants(&rt, 300);
        let bound = skeg_core::vlog::open_bound(&root.path().join("shard-0")).unwrap();
        let (index, _) = open_bytes(&bound).unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let kv = rt
            .block_on(SourceKv::open(&locks, 0, &budget))
            .map_err(|_| "the open failed")
            .unwrap();
        let (room, credit) = kv.vlog.tenant_table();
        assert!(room >= 300, "room for {room} tenants");
        assert!(
            credit >= 32 * room as u64,
            "{credit} B of credit for a table with room for {room} tenants"
        );
        assert_eq!(
            budget.reserved(),
            index + credit,
            "index {index} B, table {credit} B"
        );
        drop(kv);
        assert_eq!(budget.reserved(), 0, "the credit outlived the store");
    }
}

/// Each source store opened while a test watches the process: what its
/// open was admitted for against what it held, measured apart from the
/// workspace beside it. Counters only: watching allocates nothing.
#[cfg(test)]
pub(crate) mod watched {
    use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

    use crate::counting_allocator as alloc;

    /// Stores opened.
    pub(crate) static OPENS: AtomicU64 = AtomicU64::new(0);
    /// The most an open's heap passed what it was admitted for.
    pub(crate) static OPEN_OVER: AtomicI64 = AtomicI64::new(i64::MIN);
    /// The most an open store held past its index's credit.
    pub(crate) static HELD_OVER: AtomicI64 = AtomicI64::new(i64::MIN);
    /// The most an open store held.
    pub(crate) static HELD_MOST: AtomicI64 = AtomicI64::new(0);
    /// The most of what a store held that its close did not free.
    pub(crate) static LEFT_MOST: AtomicI64 = AtomicI64::new(i64::MIN);
    /// Stores open now, and the most at once.
    pub(crate) static LIVE: AtomicI64 = AtomicI64::new(0);
    pub(crate) static LIVE_MOST: AtomicI64 = AtomicI64::new(0);

    pub(crate) fn reset() {
        OPENS.store(0, Ordering::Release);
        for (c, v) in [
            (&OPEN_OVER, i64::MIN),
            (&HELD_OVER, i64::MIN),
            (&HELD_MOST, 0),
            (&LEFT_MOST, i64::MIN),
            (&LIVE_MOST, 0),
        ] {
            c.store(v, Ordering::Release);
        }
    }

    /// An open from its first charge; dropped unfinished, it sets nothing aside.
    pub(crate) struct Opening {
        mark: isize,
        outer: isize,
        done: bool,
    }

    impl Opening {
        pub(crate) fn begin() -> Self {
            let outer = alloc::process_peak_bytes();
            let mark = alloc::source_opening();
            alloc::process_reset_peak();
            Self {
                mark,
                outer,
                done: false,
            }
        }

        /// Opened, admitted for `admitted` at most at once and `held` once open.
        pub(crate) fn opened(mut self, admitted: u64, held: u64) -> Opened {
            self.done = true;
            let peak = alloc::process_peak_bytes() - self.mark;
            alloc::process_raise_peak(self.outer);
            OPEN_OVER.fetch_max(peak as i64 - admitted as i64, Ordering::AcqRel);
            let resident = alloc::source_opened(self.mark);
            HELD_OVER.fetch_max(resident as i64 - held as i64, Ordering::AcqRel);
            HELD_MOST.fetch_max(resident as i64, Ordering::AcqRel);
            OPENS.fetch_add(1, Ordering::AcqRel);
            let live = LIVE.fetch_add(1, Ordering::AcqRel) + 1;
            LIVE_MOST.fetch_max(live, Ordering::AcqRel);
            Opened {
                resident,
                closing: std::sync::atomic::AtomicIsize::new(0),
            }
        }
    }

    impl Drop for Opening {
        fn drop(&mut self) {
            if !self.done {
                alloc::process_raise_peak(self.outer);
                alloc::source_closed(alloc::source_opened(self.mark));
            }
        }
    }

    /// An open store: what it set aside, given back when it closes.
    #[derive(Debug)]
    pub(crate) struct Opened {
        resident: isize,
        /// The process's heap as the store began to close.
        closing: std::sync::atomic::AtomicIsize,
    }

    impl Opened {
        pub(crate) fn closing(&self) {
            self.closing
                .store(alloc::process_live_bytes(), Ordering::Release);
        }
    }

    impl Drop for Opened {
        fn drop(&mut self) {
            let freed = self.closing.load(Ordering::Acquire) - alloc::process_live_bytes();
            LEFT_MOST.fetch_max((self.resident - freed) as i64, Ordering::AcqRel);
            alloc::source_closed(self.resident);
            LIVE.fetch_sub(1, Ordering::AcqRel);
        }
    }
}
