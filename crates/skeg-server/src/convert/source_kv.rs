//! One source shard's value log, opened for reading values by key while the
//! vectors are written - a payload at a time - and nothing else.
//!
//! Memory, in the order it is taken:
//!
//! The shard is read beneath the directory the source's locks hold: the
//! measure and the open alike, every file opened relative to it, no link
//! on the way, a regular file or an error - a name repointed after the
//! locks were taken is never followed, a FIFO never waited on.
//!
//! 0. **Measuring** the open reads what recovery will read, a window at a
//!    time. What it keeps - the segments' ids, counted before they are
//!    listed; the ids the snapshot names; the window, and a wider record's
//!    from the size its header gives, decodable or not - is charged before
//!    it is allocated, or the open is refused there.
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
//!    the value to whoever writes it. The read is made on the caller's
//!    thread: one handed to the runtime's blocking pool leaves its task, and
//!    the pool's thread, for the runtime to free after it has returned.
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

/// What measuring a shard holds before its scan's window: the shard's
/// directory, path and lock handle.
// An allowance; the allocator check over the open fails if it is
// outgrown.
pub(crate) const MEASURING_FIXED: u64 = 4 << 10;

/// What an open of `bound` leaves held - the key index and the store's own
/// structures - and the most the open holds while it runs; `None` on
/// overflow.
#[must_use]
pub(crate) fn open_bytes(bound: &OpenBound) -> Option<(u64, u64)> {
    let held = key_index_bytes(bound.keys, bound.key_bytes)?.checked_add(bound.resident)?;
    Some((held, held.checked_add(bound.scratch)?))
}

/// An open source shard's value log and the credit its index holds.
///
/// Dropped store first, credit after - the fields' order - on every path,
/// an error's included. Opened read-only, the store runs no committer and
/// registers with none: nothing of it outlives its drop.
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
        let mut measuring = budget.charge("measuring a source shard", MEASURING_FIXED).map_err(StreamError::Refused)?;
        // The shard as held - its directory open beneath the source's root,
        // the lock proven to be the one found beneath it - and every file of
        // the measure and the open read beneath that directory.
        let (dir, lock, path) = locks.shard_dir(shard)?;
        // What the measure keeps - the segments' ids, the ids the snapshot
        // names, its scan's window, a wider record's from the size its header
        // gives - charged before it is allocated, or the measure stops there.
        let mut refused = None;
        let measured = skeg_core::vlog::open_bound_within(skeg_core::vlog::Root::Dir(&dir), &mut |total| {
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
        let vlog = VLog::open_read_only_beneath(&dir, &path, lock).await.map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
        vlog.set_cache_budget(1);
        charge.resize(index).map_err(StreamError::Refused)?;
        Ok(Self { vlog, _index: charge, bound })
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

    /// The value at `key`, with the credit that covers it; `None` when the
    /// shard holds no such key.
    ///
    /// # Errors
    /// The budget refusing the read; an I/O error or a damaged record.
    pub(crate) fn value(&self, key: &[u8], budget: &Budget) -> Result<Option<(Bytes, Charge)>, StreamError> {
        let Some(size) = self.vlog.record_size(key) else { return Ok(None) };
        let mut charge = budget.charge("a source value in flight", u64::from(size) * 2).map_err(StreamError::Refused)?;
        // Read here, on the caller's thread: a read handed to the runtime
        // leaves its task to be freed by the runtime after it has returned,
        // past the credit that covered it.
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

/// [`open_bytes`] of shard `dir`, for a caller that wants the number
/// without the open.
///
/// # Errors
/// An I/O error measuring it.
pub(crate) fn shard_open_bytes(dir: &Path) -> io::Result<Option<(u64, u64)>> {
    Ok(open_bytes(&skeg_core::vlog::open_bound(dir)?))
}
