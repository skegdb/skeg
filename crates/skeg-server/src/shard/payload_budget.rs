// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a payload read is admitted on: the process's memory governor for its
//! bytes, and a read slot for its turn.
//!
//! A read is admitted for the size the index declares BEFORE it allocates
//! anything, and the read that follows is bound to that size, so a value
//! that grew in between is refused rather than silently read. The credit is
//! a reservation on the governor, taken without waiting: no room is a
//! refusal of the whole search, never a wait while part of an answer is
//! already held. It lives as long as the bytes do - inside the read while it
//! runs, then inside the blob itself (`shard::Charged`) - so no buffer of a
//! payload exists without it.
//!
//! The slots are a different limit, on concurrency and IO rather than on
//! memory: how many reads may be in flight over the whole process
//! (`search.payload_read_slots`). A read waits for its slot and gives it
//! back when the read ends; its credit outlives the slot.

use std::sync::{Arc, OnceLock};

use tokio::sync::{Semaphore, SemaphorePermit};

use crate::memory::{MemoryGovernor, MemoryRejected, MemoryReservation};

/// Read slots when `search.payload_read_slots` is not set.
pub const DEFAULT_READ_SLOTS: usize = 8;

/// The slots in force: installed once, or the default at the first read.
static SLOTS: OnceLock<usize> = OnceLock::new();

/// Test probe: reads waiting for a slot now.
#[cfg(test)]
pub(crate) static SLOT_WAITERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Set the process's read slots (`search.payload_read_slots`), once, before
/// the first read. `Err` with the slots already in force when they differ.
pub fn install_read_slots(slots: usize) -> Result<(), usize> {
    match *SLOTS.get_or_init(|| slots) {
        installed if installed == slots => Ok(()),
        installed => Err(installed),
    }
}

fn reads() -> &'static Semaphore {
    static READS: OnceLock<Semaphore> = OnceLock::new();
    READS.get_or_init(|| Semaphore::new(*SLOTS.get_or_init(|| DEFAULT_READ_SLOTS)))
}

/// What a read's job holds past its buffer, for as long as the job lives:
/// the hold the value log keeps for it, the shared handles in it, and the
/// blocking task and its channel.
pub(crate) const READ_JOB: u64 = 512;

/// One admitted read: the credit for its record buffer, which the blob keeps
/// once the read is over; the credit for decoding it, the key and value
/// copied out while that buffer still lives, given back when the read
/// returns; the credit of its job, held by the job itself; and its slot,
/// which goes back when the read ends. `bound` is the record size the read
/// may find, apart from what was reserved for it.
pub(crate) struct Admitted {
    pub(crate) credit: Arc<MemoryReservation>,
    _decode: MemoryReservation,
    pub(crate) job: Arc<MemoryReservation>,
    pub(crate) slot: Arc<SemaphorePermit<'static>>,
    bound: u64,
}

impl Admitted {
    /// The record size this admission is allowed to read.
    pub(crate) fn bound(&self) -> u64 {
        self.bound
    }
}

/// Admit a read of a `bytes`-long record: its credits on `governor` at once
/// (the record, its decode, its job) or the refusal, then a slot, waited
/// for. Nothing is read and nothing is allocated for it before this
/// returns.
pub(crate) async fn admit(
    governor: &Arc<MemoryGovernor>,
    bytes: u64,
) -> Result<Admitted, MemoryRejected> {
    let credit = governor.try_reserve(bytes)?;
    let decode = governor.try_reserve(bytes)?;
    let job = governor.try_reserve(READ_JOB)?;
    #[cfg(test)]
    SLOT_WAITERS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let slot = reads().acquire().await;
    #[cfg(test)]
    SLOT_WAITERS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    let slot = slot.expect("the read slots are never closed");
    Ok(Admitted {
        credit: Arc::new(credit),
        _decode: decode,
        job: Arc::new(job),
        slot: Arc::new(slot),
        bound: bytes,
    })
}

/// Every slot, taken without waiting, for a test that needs the reads to
/// have none.
#[cfg(test)]
pub(crate) fn hold_every_slot_for_test() -> SemaphorePermit<'static> {
    let slots = u32::try_from(*SLOTS.get_or_init(|| DEFAULT_READ_SLOTS)).unwrap();
    reads()
        .try_acquire_many(slots)
        .expect("every slot free for the test to hold")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::task::Poll;

    /// The slots are process-wide, so these run one at a time. An async lock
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

    fn governor(room: u64) -> Arc<MemoryGovernor> {
        #[derive(Debug)]
        struct Room(u64);
        impl crate::memory::MemorySource for Room {
            fn headroom(&self) -> crate::memory::Headroom {
                crate::memory::Headroom::Known(self.0)
            }
        }
        Arc::new(MemoryGovernor::new(Arc::new(Room(room)), None, Some(0)).unwrap())
    }

    /// No room is a refusal at once, never a wait, and it takes no slot.
    #[tokio::test]
    async fn a_read_without_room_is_refused_at_once() {
        let _one = exclusive().await;
        let g = governor(2 * 4096 + READ_JOB);
        let held = admit(&g, 4096).await.unwrap();
        let mut refused = std::pin::pin!(admit(&g, 1));
        let Poll::Ready(Err(MemoryRejected::NoHeadroom { .. })) = refused
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        else {
            panic!("a read with no room was not refused at once");
        };
        drop(held);
        assert_eq!(g.reserved_bytes(), 0);
    }

    /// Dropping the query drops the buffers, and the credit goes with them.
    #[tokio::test]
    async fn dropping_the_work_returns_what_it_held() {
        let _one = exclusive().await;
        let g = governor(1 << 30);
        let work = async {
            let _held = admit(&g, 4096).await.unwrap();
            std::future::pending::<()>().await;
        };
        // Boxed, so that dropping the handle really drops the future:
        // `pin!` leaves it on the stack and a `drop` of the pin drops a
        // borrow, which is not what a cancelled query does.
        let mut work = Box::pin(work);
        assert!(is_pending(&mut work.as_mut()));
        assert_eq!(
            g.reserved_bytes(),
            2 * 4096 + READ_JOB,
            "the record, its decode and its job"
        );
        drop(work);
        assert_eq!(g.reserved_bytes(), 0, "a cancelled read kept its credit");
    }

    /// The slots are the limit on reads in flight, and they come back.
    #[tokio::test]
    async fn the_slots_bound_the_reads_in_flight() {
        let _one = exclusive().await;
        let g = governor(1 << 30);
        let slots = *SLOTS.get_or_init(|| DEFAULT_READ_SLOTS);
        let mut held = Vec::new();
        for _ in 0..slots {
            held.push(admit(&g, 8).await.unwrap());
        }
        let mut waiting = std::pin::pin!(admit(&g, 8));
        assert!(is_pending(&mut waiting), "more reads in flight than slots");
        held.pop();
        assert!(!is_pending(&mut waiting));
    }

    /// A read cancelled while it waits for a slot gives the slot nothing and
    /// its credit back.
    #[tokio::test]
    async fn cancelling_slot_waiters_returns_every_slot_and_credit() {
        let _one = exclusive().await;
        let g = governor(1 << 30);
        let every = hold_every_slot_for_test();
        let mut waiters: Vec<_> = (0..4).map(|_| Box::pin(admit(&g, 4096))).collect();
        for waiter in &mut waiters {
            assert!(is_pending(&mut waiter.as_mut()));
        }
        drop(waiters);
        drop(every);
        assert_eq!(g.reserved_bytes(), 0, "a cancelled waiter kept its credit");
        let slots = *SLOTS.get_or_init(|| DEFAULT_READ_SLOTS);
        let mut taken = Vec::new();
        for _ in 0..slots {
            taken.push(
                tokio::time::timeout(std::time::Duration::from_secs(1), admit(&g, 8))
                    .await
                    .expect("a cancelled waiter kept a read slot")
                    .unwrap(),
            );
        }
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

    /// With every slot taken elsewhere, an overlapped attach with nothing in
    /// flight returns Pending: it does not spin on an admission it cannot get.
    #[test]
    #[ignore = "external watchdog and process-wide slots; run E05 audit in isolation"]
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
                let g = governor(1 << 30);
                let hits = [(910072, 1.0, 1)];
                let mut out = Vec::new();
                let mut overhead = g.try_reserve(0).unwrap();
                let mut work = Box::pin(attach_overlapped(
                    &vlog,
                    scope,
                    &hits,
                    &mut out,
                    None,
                    &g,
                    &mut overhead,
                ));
                ready_tx.send(()).unwrap();
                go_rx.recv().unwrap();
                let pending = is_pending(&mut work.as_mut());
                polled_tx.send(pending).unwrap();
            });
        });
        ready_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let every = hold_every_slot_for_test();
        go_tx.send(()).unwrap();
        // A same-runtime timeout cannot observe a poll that never returns.
        let before_release = polled_rx.recv_timeout(Duration::from_secs(1));
        drop(every); // unblock a spinning implementation before asserting
        if before_release.is_err() {
            polled_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("poll did not return even after releasing the slots");
        }
        worker.join().unwrap();
        assert!(
            matches!(before_release, Ok(true)),
            "an empty pipeline did not return Pending while every slot was held: {before_release:?}"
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
        let g = governor(1 << 30);
        let fp = SearchFailpoint::PayloadReadHolds;
        arm_search_gate_at(fp, "930000");
        arm_search_gate_at(fp, "930063");
        let mut out = Vec::new();
        let mut overhead = g.try_reserve(0).unwrap();
        let mut work = Box::pin(attach_overlapped(
            &vlog,
            scope,
            &hits,
            &mut out,
            None,
            &g,
            &mut overhead,
        ));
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

    /// Cancelling the caller does not cancel the read, so it must not
    /// uncharge it either.
    ///
    /// The blocking pool is given one thread and that thread is occupied, so
    /// the queued read cannot start. The future waiting for it is dropped -
    /// what a cancelled search does - and the bytes stay charged until the
    /// read itself is over, not until the waiting was.
    #[test]
    #[ignore = "process-wide slots and a private blocking pool; run in isolation"]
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
            let g = governor(1 << 30);
            let (busy_tx, busy_rx) = mpsc::channel::<()>();
            let (occupied_tx, occupied_rx) = mpsc::channel::<()>();
            let occupier = tokio::task::spawn_blocking(move || {
                occupied_tx.send(()).unwrap();
                busy_rx.recv().unwrap();
            });
            occupied_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            let mut work = Box::pin(attach_payloads(
                &vlog,
                scope,
                vec![(920001, 1.0, 1)],
                true,
                None,
                &g,
            ));
            assert!(
                is_pending(&mut work.as_mut()),
                "the read cannot finish while the pool is occupied"
            );
            let admitted = g.reserved_bytes();
            drop(work);
            let after_cancel = g.reserved_bytes();

            busy_tx.send(()).unwrap();
            occupier.await.unwrap();
            let since = Instant::now();
            while g.reserved_bytes() > 0 && since.elapsed() < Duration::from_secs(5) {
                tokio::task::yield_now().await;
            }
            let after_drain = g.reserved_bytes();

            assert!(admitted >= 8192, "the read was not charged before it ran");
            assert!(
                after_cancel >= 8192,
                "the cancelled caller took the read's credit with it and left the read running"
            );
            assert_eq!(after_drain, 0, "the finished read kept its credit");
        });
    }
}
