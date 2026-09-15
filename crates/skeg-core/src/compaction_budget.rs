//! What a compaction is allowed to hold in memory while it moves records.
//!
//! A compaction reads records out of one segment and writes them into
//! another. The bytes in between - the buffers it decodes into, the copies it
//! queues, the relocations still in flight - are memory the store is holding
//! on top of everything else it holds, and nothing in the shape of the work
//! bounds them: a segment is as large as its rotation cap, and a reclaim of a
//! store full of dead data would read all of it before writing any of it.
//!
//! So the bytes are borrowed, not merely counted. A run takes credit BEFORE it
//! allocates, and gives it back when the buffers are actually gone - not when
//! the write was handed to the committer, which transfers who is responsible
//! for the memory without freeing any of it.
//!
//! The credit is process-wide. Per-store windows that each stay inside their
//! own limit still add up across stores, and a host runs many: the ceiling
//! that matters is the sum, so the sum is what is lent out.

use std::sync::Arc;
use std::sync::LazyLock;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::segment::MAX_SEGMENT_SIZE;

/// Payload one compaction run holds in flight at a time.
pub(crate) const COMPACTION_WINDOW_BYTES: u64 = 4 << 20;

/// Memory every compaction in this process holds in flight, together.
pub(crate) const COMPACTION_BUDGET_BYTES: u64 = 16 << 20;

/// What the committer is still holding when a window's credit comes back.
///
/// The credit is returned when the compaction's own copies are dropped, which
/// is after every append of the window has been answered. The committer
/// answers from inside its flush, and releases the batch it concatenated when
/// that flush returns - a moment later. Those bytes belong to the committer,
/// not to the compaction, and they are bounded by the window that produced
/// them, so the ceiling this module holds the process to is the budget plus
/// one window. Naming it is the point: a bound nobody wrote down is a bound
/// nobody notices being crossed.
#[cfg(test)]
pub(crate) const COMPACTION_COMMITTER_LAG_BYTES: u64 = COMPACTION_WINDOW_BYTES;

/// The ceiling compaction holds this process to: what it lends, plus what the
/// committer has not released yet of the last window it was handed.
#[cfg(test)]
pub(crate) const fn ceiling_bytes() -> u64 {
    COMPACTION_BUDGET_BYTES + COMPACTION_COMMITTER_LAG_BYTES
}

/// Credit is lent in kibibytes: a semaphore counts permits, and one permit per
/// byte would be 16 million of them for a budget a few megabytes wide.
const GRAIN: u64 = 1 << 10;

fn permits_for(bytes: u64) -> u32 {
    let permits = bytes.div_ceil(GRAIN);
    u32::try_from(permits).unwrap_or(u32::MAX)
}

/// One oversized relocation at a time, process-wide.
///
/// A valid record can be as large as a segment, and no amount of credit makes
/// it smaller: it cannot be split, and refusing it would leave its segment
/// unreclaimable for ever. So it is moved alone, as the single buffer it was
/// read into - one copy, never two - and this lease is what "alone" means.
/// The ceiling the process is held to is therefore the budget plus the
/// largest record in the store, and that sentence is the contract.
fn oversized_lease() -> &'static Arc<Semaphore> {
    static LEASE: LazyLock<Arc<Semaphore>> = LazyLock::new(|| Arc::new(Semaphore::new(1)));
    &LEASE
}

fn budget() -> &'static Arc<Semaphore> {
    static BUDGET: LazyLock<Arc<Semaphore>> =
        LazyLock::new(|| Arc::new(Semaphore::new(permits_for(COMPACTION_BUDGET_BYTES) as usize)));
    &BUDGET
}

/// Borrowed bytes, returned when this drops.
///
/// Held alongside the buffers it paid for, so the return happens where the
/// memory is actually released and cannot happen twice.
#[derive(Debug)]
pub(crate) struct Credit {
    _permit: OwnedSemaphorePermit,
    #[cfg(test)]
    charged: u64,
}

// What the process has borrowed.
//
// A credit is taken where the work is decided and released where the buffer
// dies - a blocking pool, a committer thread - so per-thread bookkeeping would
// show credit leaving and never coming back. Process-wide is the honest view,
// and the tests that read it run alone.
#[cfg(test)]
static OUTSTANDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
impl Drop for Credit {
    fn drop(&mut self) {
        OUTSTANDING.fetch_sub(self.charged, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Borrow credit for `bytes` of payload in flight, waiting until there is
/// room.
///
/// A request wider than one window is a record that cannot be split, and it
/// takes the oversized lease instead of the budget: one such record moves at a
/// time, in the single buffer it was read into. Waiting is what makes a full
/// budget push back on the producer instead of letting it read ahead.
///
/// # Errors
///
/// Refuses - before anything is allocated - a request larger than any record
/// this engine could have written, which is a segment's worth of bytes. That
/// is the corrupt-length case `scan_file` stops at, restated where the
/// allocation would happen.
pub(crate) async fn take(bytes: u64) -> crate::Result<Credit> {
    if bytes > MAX_SEGMENT_SIZE {
        return Err(crate::Error::InvalidRecord {
            msg: "compaction asked for more memory than a segment can hold",
        });
    }
    let (pool, wanted) = if bytes > COMPACTION_WINDOW_BYTES {
        // Not charged against the budget: a record this size would exhaust it
        // by itself, and a caller already holding a window would then be
        // waiting for credit only it could release. The lease bounds it
        // instead - one at a time, stated in the ceiling.
        (oversized_lease(), 1)
    } else {
        (budget(), permits_for(bytes))
    };
    let permit = Arc::clone(pool)
        .acquire_many_owned(wanted)
        .await
        .map_err(|_| crate::Error::InvalidRecord {
            msg: "compaction credit closed",
        })?;
    #[cfg(test)]
    OUTSTANDING.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    Ok(Credit {
        _permit: permit,
        #[cfg(test)]
        charged: bytes,
    })
}

/// Bytes borrowed and not yet given back, process-wide.
#[cfg(test)]
pub(crate) fn outstanding_bytes() -> u64 {
    OUTSTANDING.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_window_is_lent_and_returned_once() {
        let credit = take(COMPACTION_WINDOW_BYTES).await.unwrap();
        assert_eq!(
            outstanding_bytes(),
            COMPACTION_WINDOW_BYTES,
            "a window is charged for the buffer it is"
        );
        drop(credit);
        assert_eq!(outstanding_bytes(), 0, "the credit came back exactly once");
    }

    #[tokio::test]
    async fn a_full_budget_makes_the_next_run_wait() {
        let mut held = Vec::new();
        let windows = COMPACTION_BUDGET_BYTES / COMPACTION_WINDOW_BYTES;
        for _ in 0..windows {
            held.push(take(COMPACTION_WINDOW_BYTES).await.unwrap());
        }
        let mut queued = Box::pin(take(COMPACTION_WINDOW_BYTES));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            std::future::Future::poll(queued.as_mut(), &mut cx).is_pending(),
            "a full budget must push back, not lend what it does not have"
        );
        drop(held);
        let got = queued.await.unwrap();
        assert_eq!(outstanding_bytes(), COMPACTION_WINDOW_BYTES);
        drop(got);
    }

    #[tokio::test]
    async fn one_oversized_record_moves_at_a_time() {
        let big = take(COMPACTION_WINDOW_BYTES + 1).await.unwrap();
        let mut second = Box::pin(take(COMPACTION_WINDOW_BYTES + 1));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            std::future::Future::poll(second.as_mut(), &mut cx).is_pending(),
            "two oversized records at once would put two of them in the ceiling"
        );
        // An ordinary window still runs beside it: the oversized record does
        // not take the budget, it takes the lease. Holding the budget hostage
        // would deadlock a caller that already has a window and then meets an
        // oversized record inside it.
        let window = take(COMPACTION_WINDOW_BYTES).await.unwrap();
        drop(window);
        drop(big);
        second.await.unwrap();
    }

    #[tokio::test]
    async fn more_than_a_segment_is_refused_before_anything_is_allocated() {
        let refused = take(MAX_SEGMENT_SIZE + 1).await;
        assert!(refused.is_err(), "no record can be that large");
        assert_eq!(outstanding_bytes(), 0, "a refusal lends nothing");
    }
}
