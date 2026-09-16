//! What the overlapped payload reads are allowed to hold, across every query
//! at once.
//!
//! Reading a search's payloads one after another holds one blob at a time.
//! Reading them together holds as many as are in flight, and that is the only
//! memory this bounds: a payload stops being charged when it is placed in the
//! answer, where it was always going to be. The answer itself is not on a
//! budget - it is `k` blobs now as it was before, and no query fails or stalls
//! for the size of what it has already found.
//!
//! Two limits, both process-wide, because memory is: how many reads may be in
//! flight, and how many bytes of them may be outstanding. A read is admitted
//! for a size it declares BEFORE it allocates anything - the index knows what
//! a record weighs - and the read that follows is bound to that size, so a
//! value that grew in between is refused rather than silently read.

use std::sync::{Mutex, OnceLock};

use tokio::sync::{Notify, Semaphore, SemaphorePermit};

/// Payload reads outstanding at once, over the whole process.
const MAX_READS: usize = 8;
/// Bytes admitted and not yet placed in an answer, over the whole process.
const MAX_HELD_BYTES: usize = 1 << 20;

struct Budget {
    reads: Semaphore,
    held: Mutex<usize>,
    placed: Notify,
}

fn budget() -> &'static Budget {
    static BUDGET: OnceLock<Budget> = OnceLock::new();
    BUDGET.get_or_init(|| Budget {
        reads: Semaphore::new(MAX_READS),
        held: Mutex::new(0),
        placed: Notify::new(),
    })
}

/// One admitted read: its slot and the bytes it declared, held until the blob
/// is placed in the answer. Dropping it - placing the blob, or dropping the
/// whole query - gives both back.
pub(crate) struct Held {
    bytes: usize,
    // Held for its lifetime and read by nobody: the permit IS the slot, and
    // returning it is what dropping this does.
    #[expect(dead_code, reason = "the permit is held, not read")]
    slot: SemaphorePermit<'static>,
}

impl Held {
    /// What this admission is allowed to read.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        *budget().held.lock().expect("held bytes") -= self.bytes;
        // Only when something was actually returned: a release of nothing
        // wakes every waiter to find the budget exactly as full as it was.
        budget().placed.notify_waiters();
    }
}

/// Take `bytes` of room if there is any, without waiting.
///
/// A read bigger than the whole budget must still be possible, or a query
/// holding one could never finish: a caller that would hold nothing otherwise
/// is always admitted, and then nothing else is until it is placed. So the
/// limit is exceeded by one read, and never by two.
fn take_room(bytes: usize) -> bool {
    let mut held = budget().held.lock().expect("held bytes");
    if *held == 0 || *held + bytes <= MAX_HELD_BYTES {
        *held += bytes;
        return true;
    }
    false
}

/// Admit a read of `bytes`, waiting for a slot and for room. Nothing is read
/// and nothing is allocated for it before this returns.
pub(crate) async fn admit(bytes: usize) -> Held {
    let slot = budget()
        .reads
        .acquire()
        .await
        .expect("the payload budget is never closed");
    loop {
        if take_room(bytes) {
            return Held { bytes, slot };
        }
        // Registered before the check is re-run, so a release between the two
        // cannot be missed.
        let placed = budget().placed.notified();
        if take_room(bytes) {
            return Held { bytes, slot };
        }
        placed.await;
    }
}

/// Fill the budget from a test that is not async: the room and a slot, taken
/// without waiting for either, and given back when it is dropped.
#[cfg(test)]
pub(crate) fn hold_for_test(bytes: usize) -> Held {
    let slot = budget()
        .reads
        .try_acquire()
        .expect("a slot for the test to hold");
    assert!(
        take_room(bytes),
        "the room this test needs is already taken"
    );
    Held { bytes, slot }
}

/// Bytes held right now, for the tests that hold this module to its limits.
#[cfg(test)]
pub(crate) fn held_bytes() -> usize {
    *budget().held.lock().expect("held bytes")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Poll;

    /// The budget is process-wide, so these run one at a time. An async lock
    /// because these are async tests: a blocking one held across an await is
    /// the deadlock this module is otherwise about.
    async fn exclusive() -> tokio::sync::MutexGuard<'static, ()> {
        static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
        ONE_AT_A_TIME.lock().await
    }

    fn is_pending<F: Future>(fut: &mut std::pin::Pin<&mut F>) -> bool {
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        matches!(fut.as_mut().poll(&mut cx), Poll::Pending)
    }

    /// Nothing starts while the bytes already held are over the limit.
    #[tokio::test]
    async fn a_full_budget_starts_no_read() {
        let _one = exclusive().await;
        let held = admit(MAX_HELD_BYTES).await;
        let mut waiting = std::pin::pin!(admit(4096));
        assert!(is_pending(&mut waiting), "a read started with no room");
        drop(held);
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(2), waiting)
                .await
                .is_ok(),
            "placing the blob did not release the room"
        );
    }

    /// A blob larger than the whole budget is read anyway, or a query that
    /// asked for it could never finish.
    #[tokio::test]
    async fn one_oversized_blob_may_always_start() {
        let _one = exclusive().await;
        assert_eq!(held_bytes(), 0);
        let held = admit(MAX_HELD_BYTES * 4).await;
        // Over the limit by that one blob: the next read waits for it.
        let mut waiting = std::pin::pin!(admit(MAX_HELD_BYTES * 4));
        assert!(
            is_pending(&mut waiting),
            "a second read joined an oversized one"
        );
        drop(held);
        assert!(!is_pending(&mut waiting));
    }

    /// Dropping the query drops the buffers, and the credit goes with them.
    #[tokio::test]
    async fn dropping_the_work_returns_what_it_held() {
        let _one = exclusive().await;
        let work = async {
            let _held = admit(4096).await;
            std::future::pending::<()>().await;
        };
        // Boxed, so that dropping the handle really drops the future:
        // `pin!` leaves it on the stack and a `drop` of the pin drops a
        // borrow, which is not what a cancelled query does.
        let mut work = Box::pin(work);
        assert!(is_pending(&mut work.as_mut()));
        assert_eq!(held_bytes(), 4096);
        drop(work);
        assert_eq!(held_bytes(), 0, "a cancelled read kept its credit");
    }

    /// The slots are the limit on reads in flight, and they come back.
    #[tokio::test]
    async fn the_slots_bound_the_reads_in_flight() {
        let _one = exclusive().await;
        let mut slots = Vec::new();
        for _ in 0..MAX_READS {
            slots.push(admit(8).await);
        }
        let mut waiting = std::pin::pin!(admit(8));
        assert!(is_pending(&mut waiting), "more reads in flight than slots");
        slots.pop();
        assert!(!is_pending(&mut waiting));
    }

    #[tokio::test]
    #[ignore = "E05 audit regression; run in isolation with --ignored --test-threads=1"]
    async fn audit_already_admitted_reads_do_not_hold_two_oversized_blobs() {
        let _one = exclusive().await;
        // The setup this was written for - two reads admitted before either
        // size is known - is no longer reachable: a read declares its size to
        // be admitted at all. What is left of it is the question it asked,
        // whether two oversized reads can be outstanding at once.
        let first_blob = admit(MAX_HELD_BYTES * 4).await;
        let mut second = Box::pin(admit(MAX_HELD_BYTES * 4));
        let admitted = !is_pending(&mut second.as_mut());
        let measured = held_bytes();
        drop(second);
        drop(first_blob);
        assert!(
            !admitted,
            "a second oversized read was admitted alongside one"
        );
        assert!(
            measured <= MAX_HELD_BYTES + MAX_HELD_BYTES * 4,
            "two already admitted oversized reads held {measured} bytes"
        );
    }

    #[tokio::test]
    #[ignore = "process-wide budget and payload gates; run E05 audit in isolation"]
    async fn audit_plain_attach_must_obey_a_full_global_budget() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, fired_search_gate_at, release_search_gate_at,
        };
        use crate::shard::{BlobScope, IndexGeneration, attach_payloads};
        let _one = exclusive().await;
        let dir = tempfile::tempdir().unwrap();
        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name: "audit-plain",
        };
        let key = "910071";
        let fp = SearchFailpoint::PayloadReadHolds;
        // A row with no blob, and a row the cache already holds, are both
        // answered without consulting the budget: neither allocates anything
        // to consult it about. This one is written, then read back through a
        // store that has never seen it.
        {
            let vlog = skeg_core::vlog::VLog::open(dir.path()).await.unwrap();
            vlog.tenant(0)
                .set(
                    &scope.key(910071, 1),
                    &[9u8; 4096],
                    skeg_core::Durability::Relaxed,
                )
                .await
                .unwrap();
        }
        let vlog = skeg_core::vlog::VLog::open(dir.path()).await.unwrap();
        // Positive control: without pressure this exact call enters its read.
        arm_search_gate_at(fp, key);
        let mut work = Box::pin(attach_payloads(
            &vlog,
            scope,
            vec![(910071, 1.0, 1)],
            true,
            None,
        ));
        let pending = is_pending(&mut work.as_mut());
        let entered = fired_search_gate_at(fp, key);
        drop(work);
        release_search_gate_at(fp, key);
        assert!(
            pending && entered,
            "the control did not reach the payload read"
        );

        let held = hold_for_test(MAX_HELD_BYTES);
        arm_search_gate_at(fp, key);
        let mut work = Box::pin(attach_payloads(
            &vlog,
            scope,
            vec![(910071, 1.0, 1)],
            true,
            None,
        ));
        let pending = is_pending(&mut work.as_mut());
        let entered = fired_search_gate_at(fp, key);
        drop(work);
        release_search_gate_at(fp, key);
        drop(held);
        assert!(pending, "full-budget work should wait");
        assert!(
            !entered,
            "the plain prefix started a read while the global byte budget was full"
        );
    }

    #[test]
    #[ignore = "external watchdog and process-wide budget; run E05 audit in isolation"]
    fn audit_empty_pipeline_returns_pending_instead_of_spinning() {
        use std::sync::mpsc;
        use std::time::Duration;
        let (ready_tx, ready_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel();
        let (polled_tx, polled_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                use crate::shard::{BlobScope, IndexGeneration, attach_overlapped};
                let dir = tempfile::tempdir().unwrap();
                let scope = BlobScope {
                    tenant: 0,
                    generation: IndexGeneration::LEGACY,
                    name: "audit-empty",
                };
                {
                    let vlog = skeg_core::vlog::VLog::open(dir.path()).await.unwrap();
                    vlog.tenant(0)
                        .set(
                            &scope.key(910072, 1),
                            &[9u8; 4096],
                            skeg_core::Durability::Relaxed,
                        )
                        .await
                        .unwrap();
                }
                // Reopened, so the blob is on the disk and not in the cache:
                // a cached blob is handed back without a read.
                let vlog = skeg_core::vlog::VLog::open(dir.path()).await.unwrap();
                let hits = [(910072, 1.0, 1)];
                let mut out = Vec::new();
                let mut work = Box::pin(attach_overlapped(&vlog, scope, &hits, &mut out, None));
                ready_tx.send(()).unwrap();
                go_rx.recv().unwrap();
                let pending = is_pending(&mut work.as_mut());
                polled_tx.send(pending).unwrap();
            });
        });
        ready_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let held = hold_for_test(MAX_HELD_BYTES);
        go_tx.send(()).unwrap();
        // A same-runtime timeout cannot observe a poll that never returns.
        let before_release = polled_rx.recv_timeout(Duration::from_secs(1));
        drop(held); // unblock the buggy implementation before asserting
        if before_release.is_err() {
            polled_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("poll did not return even after releasing the external budget");
        }
        worker.join().unwrap();
        assert!(
            matches!(before_release, Ok(true)),
            "an empty pipeline did not return Pending while another query held the budget: {before_release:?}"
        );
    }

    #[tokio::test]
    #[ignore = "process-wide budget; run E05 audit in isolation"]
    async fn audit_cancelling_budget_waiters_returns_all_slots() {
        let _one = exclusive().await;
        let held = admit(MAX_HELD_BYTES).await;
        let mut waiters: Vec<_> = (0..MAX_READS).map(|_| Box::pin(admit(4096))).collect();
        for waiter in &mut waiters {
            assert!(is_pending(&mut waiter.as_mut()));
        }
        drop(waiters);
        drop(held);
        let mut slots = Vec::new();
        for _ in 0..MAX_READS {
            slots.push(
                tokio::time::timeout(std::time::Duration::from_secs(1), admit(4096))
                    .await
                    .expect("a cancelled budget waiter kept a read slot"),
            );
        }
        drop(slots);
        assert_eq!(held_bytes(), 0);
    }

    #[tokio::test]
    #[ignore = "E05 design control: existing bounded-read API, run with audit probes"]
    async fn audit_existing_size_guard_rejects_a_value_that_grew() {
        use crate::shard::{BlobScope, IndexGeneration};
        use skeg_core::{BoundedGet, Durability, VLog};
        let dir = tempfile::tempdir().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name: "audit-size",
        };
        let key = scope.key(910074, 1);
        let store = vlog.tenant(0);
        store
            .set(&key, &[1; 256], Durability::Relaxed)
            .await
            .unwrap();
        let reserved = store
            .record_size(&key)
            .expect("size exists before a payload read");
        assert!(matches!(
            store.get_bounded(&key, reserved).await.unwrap(),
            BoundedGet::Found(_)
        ));
        // Simulate a change while admission is waiting. The read must check
        // its own entry, not trust the earlier size probe.
        store
            .set(&key, &[2; 8192], Durability::Relaxed)
            .await
            .unwrap();
        assert!(
            matches!(
                store.get_bounded(&key, reserved).await.unwrap(),
                BoundedGet::Oversize { .. }
            ),
            "a value larger than the reserved size was returned"
        );
    }

    #[tokio::test]
    #[ignore = "E05 contract: the reorder window, run in isolation"]
    async fn audit_missing_payloads_can_fill_reorder_state_beyond_read_slots() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, fired_search_gate_at, release_search_gate_at,
        };
        use crate::shard::{BlobScope, IndexGeneration, LOOKAHEAD, attach_overlapped};
        let _one = exclusive().await;
        let dir = tempfile::tempdir().unwrap();
        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name: "audit-lookahead",
        };
        let vlog = skeg_core::VLog::open(dir.path()).await.unwrap();
        let hits: Vec<_> = (930000..930064).map(|id| (id, 1.0, 1)).collect();
        // The head and the tail have blobs; everything between them is
        // absent, so nothing between them needs a read, a slot or a byte.
        // What keeps the tail from being reached is the window alone.
        for id in [930000u64, 930063] {
            vlog.tenant(0)
                .set(
                    &scope.key(id, 1),
                    &[9u8; 4096],
                    skeg_core::Durability::Relaxed,
                )
                .await
                .unwrap();
        }
        drop(vlog);
        // Reopened: a blob the cache still holds is handed back without a
        // read, and a read is what these gates park.
        let vlog = skeg_core::VLog::open(dir.path()).await.unwrap();
        let fp = SearchFailpoint::PayloadReadHolds;
        arm_search_gate_at(fp, "930000");
        arm_search_gate_at(fp, "930063");
        let mut out = Vec::new();
        let mut work = Box::pin(attach_overlapped(&vlog, scope, &hits, &mut out, None));
        for _ in 0..128 {
            let _ = is_pending(&mut work.as_mut());
            if fired_search_gate_at(fp, "930063") {
                break;
            }
            tokio::task::yield_now().await;
        }
        let first = fired_search_gate_at(fp, "930000");
        let last = fired_search_gate_at(fp, "930063");
        drop(work);
        release_search_gate_at(fp, "930000");
        release_search_gate_at(fp, "930063");
        assert!(first, "the head was not parked");
        assert!(
            !last,
            "the 64th hit was reached with the first still parked and a window of {LOOKAHEAD}"
        );
        assert!(
            out.is_empty(),
            "nothing after the parked head can be placed"
        );
    }

    #[tokio::test]
    #[ignore = "E05 diagnostic: counts unnecessary wakeups, not a timing benchmark"]
    async fn audit_zero_byte_release_wakes_blocked_readers() {
        use std::sync::Arc;
        use std::task::{Context, Wake, Waker};
        struct Counter(AtomicUsize);
        impl Wake for Counter {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let _one = exclusive().await;
        let held = admit(MAX_HELD_BYTES).await;
        let counter = Arc::new(Counter(AtomicUsize::new(0)));
        let waker = Waker::from(counter.clone());
        let mut cx = Context::from_waker(&waker);
        let mut waiting: Vec<_> = (0..4).map(|_| Box::pin(admit(4096))).collect();
        for waiter in &mut waiting {
            assert!(waiter.as_mut().poll(&mut cx).is_pending());
        }
        counter.0.store(0, Ordering::Relaxed);
        // A read admitted for nothing, released: it frees no room, so waking
        // anyone to look at the budget is waking them to find it unchanged.
        drop(admit(0).await);
        let wakes = counter.0.load(Ordering::Relaxed);
        let bytes = held_bytes();
        drop(waiting);
        drop(held);
        assert_eq!(bytes, MAX_HELD_BYTES, "the release unexpectedly made space");
        assert_eq!(wakes, 0, "a release of nothing woke a waiter");
        println!("released_bytes=0, newly_available_bytes=0, woken_waiters={wakes}");
    }

    /// Cancelling the caller does not cancel the read, so it must not
    /// uncharge it either.
    ///
    /// The blocking pool is given one thread and that thread is occupied, so
    /// the queued read cannot start. The future waiting for it is dropped -
    /// what a cancelled search does - and the bytes stay charged until the
    /// read itself is over, not until the waiting was.
    #[test]
    #[ignore = "process-wide budget and a private blocking pool; run in isolation"]
    fn a_cancelled_read_keeps_its_credit_until_the_read_ends() {
        use crate::shard::{BlobScope, IndexGeneration, attach_payloads};
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        let rt = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let scope = BlobScope {
                tenant: 0,
                generation: IndexGeneration::LEGACY,
                name: "audit-cancel",
            };
            {
                let vlog = skeg_core::VLog::open(dir.path()).await.unwrap();
                vlog.tenant(0)
                    .set(
                        &scope.key(920001, 1),
                        &[3u8; 8192],
                        skeg_core::Durability::Relaxed,
                    )
                    .await
                    .unwrap();
            }
            // Reopened, so the value is on the disk and not in the cache: a
            // cache hit reads nothing and there would be no job to follow.
            let vlog = skeg_core::VLog::open(dir.path()).await.unwrap();
            let (busy_tx, busy_rx) = mpsc::channel::<()>();
            let (occupied_tx, occupied_rx) = mpsc::channel::<()>();
            let occupier = tokio::task::spawn_blocking(move || {
                occupied_tx.send(()).unwrap();
                busy_rx.recv().unwrap();
            });
            occupied_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            let before = held_bytes();
            let mut work = Box::pin(attach_payloads(
                &vlog,
                scope,
                vec![(920001, 1.0, 1)],
                true,
                None,
            ));
            assert!(
                is_pending(&mut work.as_mut()),
                "the read cannot finish while the pool is occupied"
            );
            let admitted = held_bytes();
            drop(work);
            let after_cancel = held_bytes();

            busy_tx.send(()).unwrap();
            occupier.await.unwrap();
            let since = Instant::now();
            while held_bytes() > before && since.elapsed() < Duration::from_secs(5) {
                tokio::task::yield_now().await;
            }
            let after_drain = held_bytes();

            assert!(admitted > before, "the read was not charged before it ran");
            assert_eq!(
                after_cancel, admitted,
                "the cancelled caller took the credit with it and left the read running"
            );
            assert_eq!(after_drain, before, "the finished read kept its credit");
        });
    }
}
