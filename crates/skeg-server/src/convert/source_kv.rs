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
}

impl SourceKv {
    /// Open shard `shard` of the source, its whole cost charged first.
    ///
    /// # Errors
    /// Budget refusal, or I/O measuring or opening it.
    pub(crate) async fn open(locks: &SourceLocks, shard: usize, budget: &Budget) -> Result<Self, StreamError> {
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
        drop(measuring);
        let vlog = VLog::open_read_only_beneath(dir, &path, lock).await.map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
        vlog.set_cache_budget(1);
        charge.resize(index).map_err(StreamError::Refused)?;
        Ok(Self {
            vlog,
            _index: charge,
            #[cfg(any(test, feature = "failpoints"))]
            at: (shard, std::sync::atomic::AtomicUsize::new(0)),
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
    pub(crate) fn value(&self, key: &[u8], budget: &Budget) -> Result<Option<(Bytes, Charge)>, StreamError> {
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
        Ok(Some((value, charge)))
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
        let locks = crate::convert::lock_source(root.path()).unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let seen = crate::convert::unrecorded(|| rt.block_on(async {
            crate::counting_allocator::deficit_trace::arm();
            let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
            crate::counting_allocator::site_trace::open();
            let kv = SourceKv::open(&locks, 0, &budget).await.unwrap();
            drop(kv);
            watch.finish()
        }));
        crate::counting_allocator::site_trace::close("source-open");
        crate::counting_allocator::deficit_trace::print();
        println!("SOURCE-OPEN deficit={} reserved={}", seen.deficit, budget.reserved());
        assert_eq!(budget.reserved(), 0);
        assert_eq!(seen.deficit, 0, "source open bookkeeping escaped credit");
    }
}
