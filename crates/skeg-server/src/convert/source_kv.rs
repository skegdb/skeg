// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! One source shard's value log, opened only to read values by key while
//! the vectors are written, one payload at a time.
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
//! missing snapshot is charged for every segment's worth of keys. A shard
//! refused for that is never opened past its credit: the resident index is
//! this path's limit.

use std::io;

use bytes::Bytes;
use skeg_core::vlog::{BoundedGet, OpenBound, VLog};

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
    /// The shard, and its values read so far: where a test makes a read fail.
    #[cfg(any(test, feature = "failpoints"))]
    at: (usize, std::sync::atomic::AtomicUsize),
    /// Last: what the store left once it and its credit are gone.
    #[cfg(test)]
    _watched: watched::Opened,
}

impl SourceKv {
    /// Open shard `shard` of the source, its whole cost charged first.
    ///
    /// # Errors
    /// Budget refusal, or I/O measuring or opening it.
    pub(crate) async fn open(locks: &SourceLocks, shard: usize, budget: &Budget) -> Result<Self, StreamError> {
        #[cfg(test)]
        let watching = watched::Opening::begin();
        // The measurement's window covers the path and the lock taken for
        // it too; the open's charge is taken before it is let go.
        let mut measuring = budget.charge("measuring a source shard", MEASURING_FIXED).map_err(StreamError::Refused)?;
        // The shard as held: directory open beneath the source's root, lock
        // proven to be the one found there.
        let (dir, lock, path) = locks.shard_dir(shard)?;
        // Charges what the measure is about to keep; a refusal stops it.
        let mut refused = None;
        let measured = skeg_core::vlog::open_bound_within(skeg_core::vlog::Root::Dir(dir), &mut |total| {
            match measuring.resize(total.saturating_add(MEASURING_FIXED)) {
                Ok(()) => std::ops::ControlFlow::Continue(()),
                Err(r) => {
                    refused = Some(r);
                    std::ops::ControlFlow::Break(())
                }
            }
        });
        let bound = match (measured, refused) {
            (Ok(b), _) => b,
            (Err(_), Some(r)) => return Err(StreamError::Refused(r)),
            (Err(e), None) => return Err(StreamError::Io(e)),
        };
        let (index, opening) = match open_bytes(&bound) {
            Some(b) => b,
            None => return Err(StreamError::Refused(super::budget::Refusal::Overflow { what: "a source shard's key index".into() })),
        };
        let mut charge = budget.charge("a source shard's key index and its recovery", opening).map_err(StreamError::Refused)?;
        #[cfg(test)]
        let admitted = charge.bytes() + measuring.bytes();
        drop(measuring);
        let (tenants, refused) = budget.held_table("a source shard's table of tenants");
        let vlog = VLog::open_read_only_beneath_on(dir, &path, lock, tenants).await.map_err(|e| match refused.lock().take() {
            Some(r) => StreamError::Refused(r),
            None => StreamError::Io(io::Error::other(format!("{}: {e}", path.display()))),
        })?;
        vlog.set_cache_budget(1);
        charge.resize(index).map_err(StreamError::Refused)?;
        #[cfg(test)]
        let (admitted, held) = (admitted + vlog.tenant_table().1, charge.bytes() + vlog.tenant_table().1);
        Ok(Self {
            vlog,
            _index: charge,
            #[cfg(any(test, feature = "failpoints"))]
            at: (shard, std::sync::atomic::AtomicUsize::new(0)),
            #[cfg(test)]
            _watched: watching.opened(admitted, held),
        })
    }

    /// Visit every key the shard holds, borrowed from its index: no list of
    /// them is made.
    pub(crate) fn for_each_key(&self, f: impl FnMut(&[u8])) {
        self.vlog.for_each_key(f);
    }

    /// The size of the record at `key`, its value within it; `None` when the
    /// shard holds no such key.
    pub(crate) fn record_size(&self, key: &[u8]) -> Option<u32> {
        self.vlog.record_size(key)
    }

    /// The value at `key` with the credit covering it; `None` if absent.
    ///
    /// # Errors
    /// Budget refusal, I/O, or a damaged record.
    pub(crate) fn value(&self, key: &[u8], budget: &Budget) -> Result<Option<SourceValue>, StreamError> {
        #[cfg(any(test, feature = "failpoints"))]
        {
            let k = self.at.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let key = format!("shard-{}:value:{k}", self.at.0);
            crate::fp_at!(crate::failpoint::WriteFailpoint::SourceReadError, &key, Err(StreamError::Io(io::Error::other("failpoint: a source read failed"))));
        }
        let Some(size) = self.vlog.record_size(key) else { return Ok(None) };
        let mut charge = budget.charge("a source value in flight", u64::from(size) * 2).map_err(StreamError::Refused)?;
        // On the caller's thread: a blocking-pool task is freed after it
        // returns, past the credit that covered it.
        let value = match self.vlog.get_bounded_sync(key, size).map_err(|e| io::Error::other(e.to_string()))? {
            BoundedGet::Found(v) => v,
            BoundedGet::Missing => return Ok(None),
            BoundedGet::Oversize { record_bytes } => {
                return Err(StreamError::Io(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("a source record grew from {size} to {record_bytes} bytes while held"),
                )));
            }
        };
        charge.resize(value.len() as u64).map_err(StreamError::Refused)?;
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
        Charge::absorb(self, credit);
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
                .env(CHILD, "1").output().unwrap();
            println!("{}", String::from_utf8_lossy(&out.stdout));
            assert!(out.status.success(), "source open bookkeeping escaped credit\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let root = tempfile::TempDir::new().unwrap();
        crate::convert::test_store::write(root.path(), 1, &[]);
        rt.block_on(async {
            let log = VLog::open(&root.path().join("shard-0")).await.unwrap();
            log.set(b"key", b"value", skeg_core::Durability::Kernel).await.unwrap();
            log.flush().await.unwrap();
        });
        let locks = crate::convert::lock_reopened(root.path()).unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let seen = crate::convert::unrecorded(|| rt.block_on(async {
            crate::counting_allocator::deficit_trace::arm();
            let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
            let kv = SourceKv::open(&locks, 0, &budget).await.unwrap();
            drop(kv);
            watch.finish()
        }));
        crate::counting_allocator::deficit_trace::print();
        println!("SOURCE-OPEN deficit={} reserved={}", seen.deficit, budget.reserved());
        assert_eq!(budget.reserved(), 0);
        assert_eq!(seen.deficit, 0, "source open bookkeeping escaped credit");
    }

    /// A source of `tenants` tenants, one key each, locked; its directory
    /// with it.
    fn source_of_tenants(rt: &tokio::runtime::Runtime, tenants: u128) -> (tempfile::TempDir, crate::convert::SourceLocks) {
        let root = tempfile::TempDir::new().unwrap();
        crate::convert::test_store::write(root.path(), 1, &[]);
        rt.block_on(async {
            let log = VLog::open(&root.path().join("shard-0")).await.unwrap();
            for t in 0..tenants {
                log.set(&skeg_core::keyspace::stored(t + 1, b"k"), b"v", skeg_core::Durability::Relaxed).await.unwrap();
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
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let (root, locks) = source_of_tenants(&rt, 15_000);
        let mut window = 0;
        let bound = skeg_core::vlog::open_bound_within(skeg_core::vlog::Root::Path(&root.path().join("shard-0")), &mut |total| {
            window = window.max(total);
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
        let (_, opening) = open_bytes(&bound).unwrap();
        let measuring = MEASURING_FIXED + window;
        // 15 000 tenants grow a table from 16 384 buckets to 32 768, both at
        // once, of 33 B and more each.
        assert!(measuring < (16_384 + 32_768) * 33, "the fixture's room of {measuring} B holds its table");
        let budget = Budget::new(opening + measuring).unwrap();
        match rt.block_on(SourceKv::open(&locks, 0, &budget)) {
            Ok(_) => panic!("opened with no room for its table of tenants"),
            Err(StreamError::Refused(r)) => assert!(r.to_string().contains("table of tenants"), "refused for another reason: {r}"),
            Err(StreamError::Io(e)) => panic!("a storage error for a table past the budget: {e}"),
        }
        assert_eq!(budget.reserved(), 0, "a refused open left credit held");
    }

    /// An open source shard holds a credit for its tenants' table beside its
    /// index's, and both go with it.
    #[test]
    fn a_source_shard_holds_credit_for_its_tenant_table() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let (root, locks) = source_of_tenants(&rt, 300);
        let bound = skeg_core::vlog::open_bound(&root.path().join("shard-0")).unwrap();
        let (index, _) = open_bytes(&bound).unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let kv = rt.block_on(SourceKv::open(&locks, 0, &budget)).map_err(|_| "the open failed").unwrap();
        let (room, credit) = kv.vlog.tenant_table();
        assert!(room >= 300, "room for {room} tenants");
        assert!(credit >= 32 * room as u64, "{credit} B of credit for a table with room for {room} tenants");
        assert_eq!(budget.reserved(), index + credit, "index {index} B, table {credit} B");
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
        for (c, v) in [(&OPEN_OVER, i64::MIN), (&HELD_OVER, i64::MIN), (&HELD_MOST, 0), (&LEFT_MOST, i64::MIN), (&LIVE_MOST, 0)] {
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
            Self { mark, outer, done: false }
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
            Opened { resident, closing: std::sync::atomic::AtomicIsize::new(0) }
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
            self.closing.store(alloc::process_live_bytes(), Ordering::Release);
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
