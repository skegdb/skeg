// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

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

/// The ceiling compaction holds this process to.
///
/// Every buffer a compaction holds is charged here, including the copies it
/// hands to the committer: the credit travels with them and comes back when
/// they are dropped, so there is no tail of bytes outside the budget.
#[cfg(test)]
pub(crate) const fn ceiling_bytes() -> u64 {
    COMPACTION_BUDGET_BYTES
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
    #[cfg(test)]
    ledger: Option<Arc<std::sync::atomic::AtomicU64>>,
}

// What the process has borrowed.
//
// A credit is taken where the work is decided and released where the buffer
// dies - a blocking pool, a committer thread - so per-thread bookkeeping would
// show credit leaving and never coming back. Process-wide is the honest view,
// and the tests that read it run alone.
#[cfg(test)]
static OUTSTANDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// A test's own view, beside the process's: what the credits taken inside
// [`ledgered`] still hold, wherever they are dropped. Other tests that
// compact meanwhile move the process's count, never this one.
#[cfg(test)]
tokio::task_local! {
    static LEDGER: Arc<std::sync::atomic::AtomicU64>;
}

/// `work`, every credit it takes counted on `ledger` too.
#[cfg(test)]
pub(crate) async fn ledgered<F: std::future::Future>(
    ledger: Arc<std::sync::atomic::AtomicU64>,
    work: F,
) -> F::Output {
    LEDGER.scope(ledger, work).await
}

#[cfg(test)]
impl Drop for Credit {
    fn drop(&mut self) {
        OUTSTANDING.fetch_sub(self.charged, std::sync::atomic::Ordering::Relaxed);
        if let Some(ledger) = &self.ledger {
            ledger.fetch_sub(self.charged, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Borrow credit for `bytes` of memory against the shared budget, waiting
/// until there is room.
///
/// One call, one wait. A caller that already holds credit must not come back
/// for more: four compactions each holding a window and each asking for the
/// copies they are about to make would hold the whole budget and wait for each
/// other for ever. Ask once for everything the step needs, then share what you
/// took - `Arc<Credit>` is how a window's credit follows the copies made from
/// it into the committer.
///
/// # Errors
///
/// Refuses - before anything is allocated - a request larger than the budget
/// itself: a step that cannot fit can never be admitted, and waiting for room
/// that will never exist is a hang, not backpressure. A record too wide for a
/// window goes through [`take_oversized`] instead.
pub(crate) async fn take(bytes: u64) -> crate::Result<Credit> {
    if bytes > COMPACTION_BUDGET_BYTES {
        return Err(crate::Error::InvalidRecord {
            msg: "compaction asked the budget for more than it holds",
        });
    }
    admit(budget(), permits_for(bytes), bytes).await
}

/// Borrow the oversized lease for a record that cannot fit a window.
///
/// Not charged against the budget: a record this size would exhaust it by
/// itself, and a caller already holding a window would then be waiting for
/// credit only it could release. The lease bounds it instead - one at a time -
/// and the ceiling the process is held to is the budget plus this record.
///
/// # Errors
///
/// Refuses, before anything is allocated, a request larger than any record
/// this engine could have written, which is a segment's worth of bytes. That
/// is the corrupt-length case `scan_file` stops at, restated where the
/// allocation would happen.
pub(crate) async fn take_oversized(bytes: u64) -> crate::Result<Credit> {
    if bytes > MAX_SEGMENT_SIZE * 2 {
        return Err(crate::Error::InvalidRecord {
            msg: "compaction asked for more memory than a segment can hold",
        });
    }
    admit(oversized_lease(), 1, bytes).await
}

async fn admit(
    pool: &'static Arc<Semaphore>,
    permits: u32,
    #[cfg_attr(not(test), allow(unused_variables))] bytes: u64,
) -> crate::Result<Credit> {
    let permit = Arc::clone(pool)
        .acquire_many_owned(permits)
        .await
        .map_err(|_| crate::Error::InvalidRecord {
            msg: "compaction credit closed",
        })?;
    #[cfg(test)]
    OUTSTANDING.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    let ledger = LEDGER.try_with(Arc::clone).ok();
    #[cfg(test)]
    if let Some(ledger) = &ledger {
        ledger.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(Credit {
        _permit: permit,
        #[cfg(test)]
        charged: bytes,
        #[cfg(test)]
        ledger,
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

    /// A test's credits, counted apart from every other test's: the process
    /// count moves with any test that compacts meanwhile.
    fn ledger() -> Arc<std::sync::atomic::AtomicU64> {
        Arc::new(std::sync::atomic::AtomicU64::new(0))
    }

    fn lent(ledger: &std::sync::atomic::AtomicU64) -> u64 {
        ledger.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[tokio::test]
    async fn a_window_is_lent_and_returned_once() {
        let l = ledger();
        ledgered(l.clone(), async {
            let credit = take(COMPACTION_WINDOW_BYTES).await.unwrap();
            assert_eq!(
                lent(&l),
                COMPACTION_WINDOW_BYTES,
                "a window is charged for the buffer it is"
            );
            drop(credit);
            assert_eq!(lent(&l), 0, "the credit came back exactly once");
        })
        .await;
    }

    #[tokio::test]
    async fn a_full_budget_makes_the_next_run_wait() {
        let l = ledger();
        ledgered(l.clone(), async {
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
            assert_eq!(lent(&l), COMPACTION_WINDOW_BYTES);
            drop(got);
        })
        .await;
    }

    #[tokio::test]
    async fn one_oversized_record_moves_at_a_time() {
        let l = ledger();
        ledgered(l.clone(), async {
            let big = take_oversized(COMPACTION_WINDOW_BYTES + 1).await.unwrap();
            let mut second = Box::pin(take_oversized(COMPACTION_WINDOW_BYTES + 1));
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
        })
        .await;
    }

    #[tokio::test]
    async fn more_than_a_segment_is_refused_before_anything_is_allocated() {
        let l = ledger();
        ledgered(l.clone(), async {
            let refused = take_oversized(MAX_SEGMENT_SIZE * 2 + 1).await;
            assert!(refused.is_err(), "no record can be that large");
            assert_eq!(lent(&l), 0, "a refusal lends nothing");
        })
        .await;
    }

    /// A window is charged to the budget whatever its size: routing it to the
    /// lease by its size alone let an ordinary window in beside a full budget,
    /// and put ordinary relocations behind one another for no reason.
    #[tokio::test]
    async fn a_window_wider_than_one_window_is_still_budget_credit() {
        let l = ledger();
        ledgered(l.clone(), async {
            let mut held = Vec::new();
            let windows = COMPACTION_BUDGET_BYTES / (COMPACTION_WINDOW_BYTES * 2);
            for _ in 0..windows {
                held.push(take(COMPACTION_WINDOW_BYTES * 2).await.unwrap());
            }
            assert_eq!(lent(&l), COMPACTION_BUDGET_BYTES);
            let mut queued = Box::pin(take(COMPACTION_WINDOW_BYTES * 2));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(
                std::future::Future::poll(queued.as_mut(), &mut cx).is_pending(),
                "a full budget must hold back a window, whatever the window costs"
            );
            drop(held);
            queued.await.unwrap();
        })
        .await;
    }

    #[tokio::test]
    async fn a_step_that_cannot_fit_is_refused_rather_than_parked_for_ever() {
        let l = ledger();
        ledgered(l.clone(), async {
            let refused = take(COMPACTION_BUDGET_BYTES + 1).await;
            assert!(refused.is_err(), "the budget can never hold that");
            assert_eq!(lent(&l), 0);
        })
        .await;
    }
}
