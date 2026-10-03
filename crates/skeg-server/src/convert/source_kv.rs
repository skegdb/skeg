//! One source shard's value log, opened for reading values by key while the
//! vectors are written - a payload at a time - and nothing else.
//!
//! Memory, in the order it is taken:
//!
//! 0. **Measuring** the open reads what recovery will read, a window at a
//!    time: the window is charged first. A record larger than the scan's
//!    chunk grows it past that charge - declared, not covered.
//! 1. **Before the open**, the open's whole cost is charged: the key index
//!    as it will stand ([`key_index_bytes`] of the keys and key bytes the
//!    files can hold), and what recovery holds beside it while it runs - the
//!    snapshot read and decoded, the tail's summary. All of it comes from
//!    [`skeg_core::vlog::open_bound`], which reads the files' lengths and one
//!    pass over the snapshot through a small buffer. A shard whose bound
//!    does not fit is refused here, before anything of it is allocated.
//! 2. **After the open**, the charge shrinks to the index and the store's
//!    own structures: the recovery's scratch is gone. The value cache is set to one byte, so a
//!    read keeps nothing.
//! 3. **Each value** is charged before it is read, at twice its record's
//!    size - the record the read takes and the value decoded from it - and
//!    the charge is narrowed to the value once it is in hand; it goes with
//!    the value to whoever writes it.
//!
//! One shard at a time: the caller drops one before it opens the next.
//!
//! The bound is the files', not the live keys': a store whose snapshot is
//! stale, or has none, is charged for every segment's worth of keys. A
//! shard that is refused for it is refused, never opened past its credit -
//! the resident index is this path's limit, declared, and a shard too large
//! for it needs the sort/merge join instead.

use std::io;
use std::path::Path;

use bytes::Bytes;
use skeg_core::vlog::{BoundedGet, OpenBound, VLog};

use super::SourceLocks;
use super::budget::{Budget, Charge, key_index_bytes};
use super::source072::stream::StreamError;

/// What an open of `bound` leaves held - the key index and the store's own
/// structures - and the most the open holds while it runs; `None` on
/// overflow.
#[must_use]
pub(crate) fn open_bytes(bound: &OpenBound) -> Option<(u64, u64)> {
    let held = key_index_bytes(bound.keys, bound.key_bytes)?.checked_add(bound.resident)?;
    Some((held, held.checked_add(bound.scratch)?))
}

/// An open source shard's value log and the credit its index holds.
pub(crate) struct SourceKv {
    vlog: VLog,
    _index: Charge,
    pub bound: OpenBound,
}

impl SourceKv {
    /// Open shard `shard` of the source, its whole cost charged first.
    ///
    /// # Errors
    /// The budget refusing the open; an I/O error measuring or opening it.
    pub(crate) async fn open(locks: &SourceLocks, shard: usize, budget: &Budget) -> Result<Self, StreamError> {
        // The measurement's window covers the path and the lock taken for
        // it too; the open's charge is taken before it is let go.
        let measuring = budget.charge("measuring a source shard", skeg_core::segment::SCAN_WINDOW as u64).map_err(StreamError::Refused)?;
        let (path, lock) = locks.shard_held(shard)?;
        let bound = skeg_core::vlog::open_bound(&path)?;
        let (index, opening) = match open_bytes(&bound) {
            Some(b) => b,
            None => return Err(StreamError::Refused(super::budget::Refusal::Overflow { what: "a source shard's key index".to_owned() })),
        };
        let mut charge = budget.charge("a source shard's key index and its recovery", opening).map_err(StreamError::Refused)?;
        drop(measuring);
        let vlog = VLog::open_read_only_held(&path, lock).await.map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
        vlog.set_cache_budget(1);
        charge.resize(index).map_err(StreamError::Refused)?;
        Ok(Self { vlog, _index: charge, bound })
    }

    /// Let the store go, then its credit. Its group committer is a task of
    /// its own that ends once it next runs and finds the store gone: the
    /// runtime is given that turn before the credit is released.
    // ponytail: a yield, not a join - on a runtime of several threads the
    // task's cell (about 200 bytes) can outlive the release; a close on the
    // store that awaits its committer is the fix.
    pub(crate) async fn close(self) {
        let Self { vlog, _index: charge, .. } = self;
        drop(vlog);
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
        drop(charge);
    }

    /// The value at `key`, with the credit that covers it; `None` when the
    /// shard holds no such key.
    ///
    /// # Errors
    /// The budget refusing the read; an I/O error or a damaged record.
    pub(crate) async fn value(&self, key: &[u8], budget: &Budget) -> Result<Option<(Bytes, Charge)>, StreamError> {
        let Some(size) = self.vlog.record_size(key) else { return Ok(None) };
        let mut charge = budget.charge("a source value in flight", u64::from(size) * 2).map_err(StreamError::Refused)?;
        let value = match self.vlog.get_bounded(key, size).await.map_err(|e| io::Error::other(e.to_string()))? {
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

/// [`open_bytes`] of shard `dir`, for a caller that wants the number
/// without the open.
///
/// # Errors
/// An I/O error measuring it.
pub(crate) fn shard_open_bytes(dir: &Path) -> io::Result<Option<(u64, u64)>> {
    Ok(open_bytes(&skeg_core::vlog::open_bound(dir)?))
}
