// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The tasks routed writes run on: one pool per memory governor, made once
//! on the governor's owner runtime with its whole capacity charged first, its
//! works admitted by a bounded semaphore, each work's buffers on a credit
//! taken before they are made, and run to its end whatever its caller does.
//!
//! A task's memory is freed by the runtime after its future is gone, at a
//! moment nothing here can see. So a work never gets a task of its own: the
//! pool keeps at most `slots` tasks, made one at a time as works need them
//! and kept, and its whole capacity - every task's cell, the queue, the answer
//! slots - is a standing charge on the governor, taken once before any of it
//! is made and held for the governor's life. The pool refers to the governor
//! only weakly, so nothing it made keeps the governor alive. A work allocates
//! only its own buffers, on a credit only it holds and drops after them; its
//! answer travels in a slot of the pool.
//!
//! The owner runtime is bound to the governor once and never replaced. When it
//! ends, the pool's sentinel - a task on it - is dropped with it: the scope is
//! closed for good, every work still queued goes, its buffers before its
//! credit, every caller still waiting is answered `Unavailable`, and every
//! later work is refused. A work and the end meet under the queue's lock, so
//! each work is queued before the end, and goes with it, or refused after it.
//! An owner runtime already gone when the first pool is asked for leaves no
//! scope: its sentinel goes as it is made, the ask is refused and the scope
//! is closed for good. What that charge paid for is given back once it is
//! freed: the state pool, sentinel and tasks share is one allocation, held
//! only through [`Share`]s, and the last share takes it out of that
//! allocation, drops it and only then gives back what is owed. The
//! sentinel's task cell is the exception: the runtime frees it at a moment
//! nothing here can see, so its part of the charge stays, one per governor.
//! Nothing is made again or moved elsewhere.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use futures_util::FutureExt;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

use super::ShardError;
use crate::memory::{MemoryGovernor, MemoryReservation};

/// Work a pool task runs to its end.
pub(super) trait Work: Send + Sync + 'static {
    type Out: Send + 'static;
    /// The most a pool task's future may be, checked before any task is
    /// made: past it the work is refused, in every build.
    const CELL_FUTURE: usize;
    fn run(self) -> impl std::future::Future<Output = Self::Out> + Send;
}

/// A spawned task's own header and trailer, beside its future.
pub(super) const TASK_HEADER: usize = 256;

/// What the pool allocates once besides its slots, its tasks and its queue's
/// buffer: itself, the queue's lock, the semaphore, the notifiers, the
/// sentinel and its task.
const POOL_FIXED: usize = 2048;

fn refused(e: crate::memory::MemoryRejected) -> ShardError {
    ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(e))
}

/// One work's answer and the admission it holds, shared by the work's task
/// and its caller: free again once both are done with it.
struct Slot<O> {
    /// `Some(None)`: the work ended without an answer - it panicked, or the
    /// scope ended under it.
    out: parking_lot::Mutex<Option<Option<O>>>,
    done: Notify,
    users: AtomicUsize,
    permit: parking_lot::Mutex<Option<OwnedSemaphorePermit>>,
}

impl<O> Slot<O> {
    /// Answer `Unavailable` to a caller still waiting here, once.
    fn end(&self) {
        if self.users.load(Ordering::SeqCst) > 0 {
            let mut out = self.out.lock();
            if out.is_none() {
                *out = Some(None);
            }
            drop(out);
            self.done.notify_one();
        }
    }
}

/// A work on its way to a task. Fields drop in order: an unrun work's
/// buffers go before its credit.
struct Job<W: Work> {
    work: W,
    _credit: MemoryReservation,
    slot: usize,
}

/// The works waiting for a task, and whether the scope has ended.
struct Queue<W: Work> {
    jobs: VecDeque<Job<W>>,
    ended: bool,
}

#[cfg(test)]
thread_local! {
    /// Tests: when `Some`, a sentinel ending on this thread leaves here, once
    /// its end is marked, a share of what it holds, kept until the test
    /// drops it: boxed, or in a slot the test made, an `Option<Held<W>>`, so
    /// nothing is allocated for it.
    static HOLD_AT_END: std::cell::RefCell<Option<Option<Box<dyn std::any::Any>>>> =
        const { std::cell::RefCell::new(None) };
}

/// Tests: what a sentinel leaves at its end.
#[cfg(test)]
type Held<W> = Share<W>;

/// What the pool, its sentinel and its tasks share: one allocation, its
/// buffers inside, held only through [`Share`]s.
struct Shared<W: Work> {
    queue: parking_lot::Mutex<Queue<W>>,
    /// Wakes a task for a queued work, or every task at the end.
    ready: Notify,
    admitted: Arc<Semaphore>,
    answers: Box<[Slot<W::Out>]>,
    free: parking_lot::Mutex<Vec<usize>>,
    /// Lets the sentinel go when the pool does.
    closed: Notify,
    /// Bytes given back to `to` once this state is freed: set only for a
    /// scope refused at its making, before its builder lets go.
    owed: AtomicU64,
    to: Weak<MemoryGovernor>,
}

/// A hold on the shared state. The last one takes the state out of its
/// allocation, which frees it, drops it, and only then gives back what is
/// owed.
struct Share<W: Work>(Option<Arc<Shared<W>>>);

impl<W: Work> Share<W> {
    fn new(shared: Shared<W>) -> Self {
        Self(Some(Arc::new(shared)))
    }
}

impl<W: Work> Clone for Share<W> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<W: Work> std::ops::Deref for Share<W> {
    type Target = Shared<W>;
    fn deref(&self) -> &Shared<W> {
        self.0
            .as_deref()
            .expect("a share holds the state until it is dropped")
    }
}

impl<W: Work> Drop for Share<W> {
    fn drop(&mut self) {
        let Some(mut last) = self.0.take().and_then(Arc::into_inner) else {
            return;
        };
        let owed = *last.owed.get_mut();
        let to = std::mem::take(&mut last.to);
        drop(last);
        if owed > 0
            && let Some(to) = to.upgrade()
        {
            to.release_standing(owed);
        }
    }
}

/// What ends the scope when the owner runtime drops it: a value held by a
/// task on that runtime. Its end needs nothing of that runtime.
struct Sentinel<W: Work> {
    share: Share<W>,
}

impl<W: Work> Drop for Sentinel<W> {
    fn drop(&mut self) {
        let shared = &*self.share;
        let jobs = {
            let mut queue = shared.queue.lock();
            queue.ended = true;
            std::mem::take(&mut queue.jobs)
        };
        #[cfg(test)]
        let _ = HOLD_AT_END.try_with(|hold| {
            if let Some(held) = hold.borrow_mut().as_mut() {
                let share: Held<W> = self.share.clone();
                match held
                    .as_mut()
                    .and_then(|slot| slot.downcast_mut::<Option<Held<W>>>())
                {
                    Some(slot) => *slot = Some(share),
                    None => *held = Some(Box::new(share)),
                }
            }
        });
        shared.admitted.close();
        for job in jobs {
            let slot = job.slot;
            drop(job);
            leave(&shared.answers, &shared.free, slot);
        }
        for slot in &shared.answers {
            slot.end();
        }
        shared.ready.notify_waiters();
    }
}

/// The sentinel's task: holds it until the pool lets it go or the owner
/// runtime drops it.
fn sentinel_task<W: Work>(
    sentinel: Sentinel<W>,
) -> impl std::future::Future<Output = ()> + Send + 'static {
    async move {
        sentinel.share.closed.notified().await;
    }
}

/// Bytes of the sentinel's task cell: a task's header and its future, as
/// the type it is. Charged with the scope and never given back: the
/// scheduler frees the cell at a point no public API shows.
pub(super) fn sentinel_cell<W: Work>() -> usize {
    fn future<W: Work, F>(_: fn(Sentinel<W>) -> F) -> usize {
        std::mem::size_of::<F>()
    }
    TASK_HEADER + future(sentinel_task::<W>)
}

/// At most `slots` works in flight, on at most `slots` tasks of the owner
/// runtime.
pub(super) struct Pool<W: Work> {
    shared: Share<W>,
    /// Where each work's own credit is taken.
    memory: Weak<MemoryGovernor>,
    owner: tokio::runtime::Handle,
    slots: usize,
    tasks: parking_lot::Mutex<usize>,
}

/// Bytes the queue's buffer holds: a job per admission, made once.
fn queue_bytes<W: Work>(slots: usize) -> usize {
    slots * std::mem::size_of::<Job<W>>()
}

/// The pool's whole capacity: its queue, its slots, a cell for every task it
/// may make, and itself.
pub(super) fn capacity<W: Work>(slots: usize) -> usize {
    queue_bytes::<W>(slots)
        + slots
            * (std::mem::size_of::<Slot<W::Out>>()
                + std::mem::size_of::<usize>()
                + W::CELL_FUTURE
                + TASK_HEADER)
        + POOL_FIXED
}

/// A slot's user done with it: the last one clears it and frees it, then
/// gives its admission back.
fn leave<O>(answers: &[Slot<O>], free: &parking_lot::Mutex<Vec<usize>>, slot: usize) {
    let s = &answers[slot];
    if s.users.fetch_sub(1, Ordering::AcqRel) == 1 {
        let _ = s.out.lock().take();
        let permit = s.permit.lock().take();
        free.lock().push(slot);
        drop(permit);
    }
}

/// The caller's hold on its slot, let go however the caller ends.
struct Caller<'a, O> {
    answers: &'a [Slot<O>],
    free: &'a parking_lot::Mutex<Vec<usize>>,
    slot: usize,
}

impl<O> Drop for Caller<'_, O> {
    fn drop(&mut self) {
        leave(self.answers, self.free, self.slot);
    }
}

/// Bind `owner` as `memory`'s owner runtime, unless one is bound already: the
/// first binding stands for the governor's life.
pub(crate) fn bind_owner(memory: &MemoryGovernor, owner: tokio::runtime::Handle) {
    let mut scope = memory.scope();
    if scope.owner.is_none() {
        scope.owner = Some(owner);
    }
}

impl<W: Work> Pool<W> {
    /// `memory`'s pool: made once, on its owner runtime, its whole capacity
    /// charged first; the same pool on every later call, ended or not.
    /// `Unavailable` when no owner runtime is bound or it is gone before the
    /// pool is made; a refusal of the charge leaves nothing made.
    pub(super) fn scope(
        memory: &Arc<MemoryGovernor>,
        slots: usize,
    ) -> Result<Arc<Self>, ShardError> {
        Self::scope_charged(memory, memory, slots)
    }

    /// [`scope`](Self::scope), the pool's standing charge and scope on `held`
    /// and each work's credit on `works`: one governor in use, two where a
    /// test needs to tell them apart.
    fn scope_charged(
        held: &Arc<MemoryGovernor>,
        works: &Arc<MemoryGovernor>,
        slots: usize,
    ) -> Result<Arc<Self>, ShardError> {
        let mut scope = held.scope();
        if let Some(state) = &scope.state {
            return Arc::clone(state).downcast::<Self>().map_err(|_| {
                ShardError::Storage("the governor's scope holds another kind of pool".to_owned())
            });
        }
        if scope.gone {
            return Err(ShardError::Unavailable);
        }
        let owner = scope.owner.clone().ok_or(ShardError::Unavailable)?;
        let charge = capacity::<W>(slots) as u64;
        held.charge_standing(charge).map_err(refused)?;
        let pool = Self::build(Arc::downgrade(works), Arc::downgrade(held), owner, slots);
        if pool.shared.queue.lock().ended {
            // A runtime already gone drops the sentinel as it is spawned, or
            // is dropping it: the scope is closed, and all but the
            // sentinel's cell goes back once the last share has freed what
            // it pays for. The owed amount is set before the pool lets go,
            // and the pool's own allocation is freed before its share goes.
            scope.gone = true;
            pool.shared
                .owed
                .store(charge - sentinel_cell::<W>() as u64, Ordering::Release);
            drop(Arc::into_inner(pool));
            return Err(ShardError::Unavailable);
        }
        scope.state = Some(pool.clone());
        Ok(pool)
    }

    fn build(
        memory: Weak<MemoryGovernor>,
        to: Weak<MemoryGovernor>,
        owner: tokio::runtime::Handle,
        slots: usize,
    ) -> Arc<Self> {
        let shared = Share::new(Shared {
            queue: parking_lot::Mutex::new(Queue {
                jobs: VecDeque::with_capacity(slots),
                ended: false,
            }),
            ready: Notify::new(),
            admitted: Arc::new(Semaphore::new(slots)),
            answers: (0..slots)
                .map(|_| Slot {
                    out: parking_lot::Mutex::new(None),
                    done: Notify::new(),
                    users: AtomicUsize::new(0),
                    permit: parking_lot::Mutex::new(None),
                })
                .collect(),
            free: parking_lot::Mutex::new((0..slots).rev().collect()),
            closed: Notify::new(),
            owed: AtomicU64::new(0),
            to,
        });
        owner.spawn(sentinel_task(Sentinel {
            share: shared.clone(),
        }));
        Arc::new(Self {
            shared,
            memory,
            owner,
            slots,
            tasks: parking_lot::Mutex::new(0),
        })
    }

    /// Run the work `make` builds, `bytes` being what it allocates, to its
    /// end: admitted first (a caller gone before that starts nothing), its
    /// credit taken before `make` runs, then on a pool task. The caller waits
    /// for the answer; dropping it does not stop the work. `Unavailable` once
    /// the scope has ended.
    pub(super) async fn submit(
        &self,
        bytes: usize,
        make: impl FnOnce() -> Result<W, ShardError>,
    ) -> Result<W::Out, ShardError> {
        let shared = &*self.shared;
        if shared.queue.lock().ended {
            return Err(ShardError::Unavailable);
        }
        let permit = shared
            .admitted
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| ShardError::Unavailable)?;
        let memory = self.memory.upgrade().ok_or(ShardError::Unavailable)?;
        let credit = memory.try_reserve(bytes as u64).map_err(refused)?;
        drop(memory);
        self.task_for_each_admitted()?;
        let work = make()?;
        // A free slot per admission: a slot comes free before its permit.
        let slot = shared.free.lock().pop().ok_or(ShardError::Unavailable)?;
        let s = &shared.answers[slot];
        s.users.store(2, Ordering::SeqCst);
        *s.permit.lock() = Some(permit);
        let caller = Caller {
            answers: &shared.answers,
            free: &shared.free,
            slot,
        };
        let job = Job {
            work,
            _credit: credit,
            slot,
        };
        let late = {
            let mut queue = shared.queue.lock();
            if queue.ended {
                Some(job)
            } else {
                // Never past its buffer, the queue holding a job per
                // admission.
                queue.jobs.push_back(job);
                None
            }
        };
        if let Some(job) = late {
            // The scope ended after this work was made: it goes, buffers
            // before credit, and its side of the slot with it.
            drop(job);
            leave(&shared.answers, &shared.free, slot);
            return Err(ShardError::Unavailable);
        }
        shared.ready.notify_one();
        loop {
            let done = s.done.notified();
            let mut done = std::pin::pin!(done);
            done.as_mut().enable();
            let answered = s.out.lock().take();
            if let Some(out) = answered {
                drop(caller);
                return out.ok_or(ShardError::Unavailable);
            }
            done.await;
        }
    }

    /// A task for every work admitted, made on the owner runtime if one is
    /// missing: its cell is part of the standing charge.
    fn task_for_each_admitted(&self) -> Result<(), ShardError> {
        let in_flight = self.slots - self.shared.admitted.available_permits();
        let mut tasks = self.tasks.lock();
        if *tasks >= in_flight {
            return Ok(());
        }
        let task = run_jobs(self.shared.clone());
        if std::mem::size_of_val(&task) > W::CELL_FUTURE {
            return Err(ShardError::Storage(format!(
                "a pool task's future is {} bytes, past its bound of {}",
                std::mem::size_of_val(&task),
                W::CELL_FUTURE
            )));
        }
        self.owner.spawn(task);
        *tasks += 1;
        Ok(())
    }
}

#[cfg(test)]
impl<W: Work> Sentinel<W> {
    /// A sentinel of `slots` on state of its own.
    fn alone(slots: usize) -> Self {
        let shared = Share::new(Shared {
            queue: parking_lot::Mutex::new(Queue {
                jobs: VecDeque::with_capacity(slots),
                ended: false,
            }),
            ready: Notify::new(),
            admitted: Arc::new(Semaphore::new(slots)),
            answers: (0..slots)
                .map(|_| Slot {
                    out: parking_lot::Mutex::new(None),
                    done: Notify::new(),
                    users: AtomicUsize::new(0),
                    permit: parking_lot::Mutex::new(None),
                })
                .collect(),
            free: parking_lot::Mutex::new((0..slots).rev().collect()),
            closed: Notify::new(),
            owed: AtomicU64::new(0),
            to: Weak::new(),
        });
        Self { share: shared }
    }
}

impl<W: Work> Drop for Pool<W> {
    fn drop(&mut self) {
        self.shared.closed.notify_one();
    }
}

/// A pool task: one job at a time, until the scope ends.
async fn run_jobs<W: Work>(shared: Share<W>) {
    loop {
        let woken = shared.ready.notified();
        let mut woken = std::pin::pin!(woken);
        woken.as_mut().enable();
        let job = {
            let mut queue = shared.queue.lock();
            if queue.ended {
                return;
            }
            queue.jobs.pop_front()
        };
        let Some(Job {
            work,
            _credit,
            slot,
        }) = job
        else {
            woken.await;
            continue;
        };
        // A panicking work loses its answer, not the task. The work's
        // buffers are gone with its future, before its credit.
        let out = std::panic::AssertUnwindSafe(work.run())
            .catch_unwind()
            .await
            .ok();
        drop(_credit);
        *shared.answers[slot].out.lock() = Some(out);
        shared.answers[slot].done.notify_one();
        leave(&shared.answers, &shared.free, slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Work that makes one buffer.
    struct Buffer(Vec<u8>);

    impl Work for Buffer {
        type Out = usize;
        const CELL_FUTURE: usize = 512;
        fn run(self) -> impl std::future::Future<Output = usize> + Send {
            async move { self.0.len() }
        }
    }

    /// Work that never ends.
    struct Forever;

    impl Work for Forever {
        type Out = ();
        const CELL_FUTURE: usize = 512;
        fn run(self) -> impl std::future::Future<Output = ()> + Send {
            std::future::pending()
        }
    }

    /// Work that panics.
    struct Panics;

    impl Work for Panics {
        type Out = ();
        const CELL_FUTURE: usize = 512;
        fn run(self) -> impl std::future::Future<Output = ()> + Send {
            async move { panic!("a pool work panicked on purpose") }
        }
    }

    #[derive(Debug)]
    struct Room(u64);

    impl crate::memory::MemorySource for Room {
        fn headroom(&self) -> crate::memory::Headroom {
            crate::memory::Headroom::Known(self.0)
        }
    }

    fn room(bytes: u64) -> Arc<MemoryGovernor> {
        Arc::new(MemoryGovernor::new(Arc::new(Room(bytes)), None, Some(0)).unwrap())
    }

    fn current() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
    }

    fn threaded() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
    }

    /// `g`'s pool of `slots`, its owner `rt`.
    fn scope<W: Work>(
        g: &Arc<MemoryGovernor>,
        rt: &tokio::runtime::Runtime,
        slots: usize,
    ) -> Arc<Pool<W>> {
        bind_owner(g, rt.handle().clone());
        Pool::<W>::scope(g, slots).unwrap()
    }

    fn buffers(rt: &tokio::runtime::Runtime, pool: &Pool<Buffer>, at_once: usize) {
        rt.block_on(async {
            let works: Vec<_> = (0..at_once)
                .map(|_| pool.submit(64, || Ok(Buffer(vec![0; 64]))))
                .collect();
            for out in futures_util::future::join_all(works).await {
                assert_eq!(out.unwrap(), 64);
            }
        });
    }

    /// The scope's charge is its whole capacity, taken once: every later
    /// cycle - the scope asked for again, used for the first time, used with
    /// more works at once - leaves the governor at that first charge.
    #[test]
    fn every_cycle_stays_at_the_scopes_first_charge() {
        let rt = current();
        let g = MemoryGovernor::unlimited_for_tests();
        let pool = scope::<Buffer>(&g, &rt, 4);
        let first = g.reserved_bytes();
        assert_eq!(
            first,
            capacity::<Buffer>(4) as u64,
            "the scope's charge is not its whole capacity"
        );
        let mut after = Vec::new();
        for at_once in [0, 0, 1, 1, 2, 4, 4] {
            let again = Pool::<Buffer>::scope(&g, 4).unwrap();
            assert!(Arc::ptr_eq(&again, &pool), "a second pool on one governor");
            buffers(&rt, &again, at_once);
            after.push(g.reserved_bytes());
        }
        assert!(
            after.iter().all(|&a| a == first),
            "a cycle moved the governor off the scope's first charge {first}: {after:?}"
        );
        assert_eq!(
            *pool.tasks.lock(),
            4,
            "the tasks did not reach the works at once"
        );
    }

    /// Concurrent first asks for a governor's scope make one pool and one
    /// charge.
    #[test]
    fn concurrent_first_asks_make_one_scope() {
        let rt = threaded();
        let g = MemoryGovernor::unlimited_for_tests();
        bind_owner(&g, rt.handle().clone());
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let made: Vec<Arc<Pool<Buffer>>> = (0..8)
            .map(|_| {
                let (g, barrier) = (g.clone(), barrier.clone());
                std::thread::spawn(move || {
                    barrier.wait();
                    Pool::<Buffer>::scope(&g, 2).unwrap()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        assert!(
            made.iter().all(|p| Arc::ptr_eq(p, &made[0])),
            "concurrent asks made more than one pool"
        );
        assert_eq!(
            g.reserved_bytes(),
            capacity::<Buffer>(2) as u64,
            "concurrent asks charged more than once"
        );
    }

    /// A scope its governor cannot pay for is refused before anything of it
    /// is made, and leaves no charge and no scope behind.
    #[test]
    fn a_scope_past_the_budget_is_refused_unmade() {
        let rt = current();
        let g = room(capacity::<Buffer>(2) as u64 - 1);
        bind_owner(&g, rt.handle().clone());
        let mut out = None;
        let excess =
            crate::counting_allocator::excess_over(&g, || out = Some(Pool::<Buffer>::scope(&g, 2)));
        assert!(
            matches!(out, Some(Err(ShardError::Admission(_)))),
            "a scope past the budget was made"
        );
        assert_eq!(excess, 0, "a refused scope allocated {excess} bytes");
        assert_eq!(g.reserved_bytes(), 0, "a refused scope left a charge");
        assert!(g.scope().state.is_none(), "a refused scope was kept");
    }

    /// A budget of the scope's charge and one work admits every cycle: no
    /// refusal for a charge the governor already holds.
    #[test]
    fn a_budget_that_admits_one_cycle_admits_them_all() {
        let rt = current();
        let g = room(capacity::<Buffer>(2) as u64 + 64);
        let pool = scope::<Buffer>(&g, &rt, 2);
        for cycle in 0..6 {
            let out = Pool::<Buffer>::scope(&g, 2)
                .and_then(|again| rt.block_on(again.submit(64, || Ok(Buffer(vec![0; 64])))));
            assert!(
                out.is_ok(),
                "a work refused at cycle {cycle} in the budget of one: {:?}",
                out.err()
            );
        }
        drop(pool);
    }

    /// Once the owner runtime is gone the scope is closed for good: a work
    /// asked from another runtime is refused, the same ended pool answers,
    /// and nothing is charged again.
    #[test]
    fn a_scope_whose_owner_runtime_ended_refuses_and_stays() {
        let owner = threaded();
        let g = MemoryGovernor::unlimited_for_tests();
        let pool = scope::<Buffer>(&g, &owner, 2);
        buffers(&owner, &pool, 1);
        let charged = g.reserved_bytes();
        owner.shutdown_timeout(std::time::Duration::from_secs(5));
        let other = threaded();
        bind_owner(&g, other.handle().clone());
        let again = Pool::<Buffer>::scope(&g, 2).unwrap();
        assert!(
            Arc::ptr_eq(&again, &pool),
            "a new pool after the owner runtime ended"
        );
        let out = other
            .block_on(async {
                tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    again.submit(64, || Ok(Buffer(vec![0; 64]))),
                )
                .await
            })
            .expect("a work asked after the owner runtime ended waited past its bound");
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a work served after the owner runtime ended: {out:?}"
        );
        assert_eq!(g.reserved_bytes(), charged, "the ended scope charged again");
    }

    /// A caller waiting on a work when the owner runtime ends is answered.
    #[test]
    fn a_caller_waiting_when_the_owner_runtime_ends_is_answered() {
        let owner = threaded();
        let g = MemoryGovernor::unlimited_for_tests();
        let pool = scope::<Forever>(&g, &owner, 2);
        let caller = threaded();
        let out = caller.block_on(async {
            let waiting = tokio::spawn({
                let pool = pool.clone();
                async move { pool.submit(0, || Ok(Forever)).await }
            });
            while *pool.tasks.lock() == 0 {
                tokio::task::yield_now().await;
            }
            tokio::task::spawn_blocking(move || {
                owner.shutdown_timeout(std::time::Duration::from_secs(5))
            })
            .await
            .unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(10), waiting).await
        });
        let out = out.expect("a caller waited past its scope's end").unwrap();
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a pending work's caller got {out:?}"
        );
    }

    /// Every byte a work and its pool task allocate - the work's buffer, the
    /// task's cell - stays inside a credit from before it is made until after
    /// it is freed, for callers that wait and one that goes away. A
    /// current-thread runtime runs every task on the watched thread.
    #[test]
    fn a_pool_task_is_paid_for_until_its_memory_is_freed() {
        let rt = current();
        let g = MemoryGovernor::unlimited_for_tests();
        rt.block_on(async {
            for _ in 0..4 {
                tokio::spawn(async {}).await.unwrap();
            }
        });
        let excess = crate::counting_allocator::excess_over(&g, || {
            let pool = scope::<Buffer>(&g, &rt, 2);
            rt.block_on(async {
                for _ in 0..3 {
                    assert_eq!(
                        pool.submit(4096, || Ok(Buffer(vec![0; 4096])))
                            .await
                            .unwrap(),
                        4096
                    );
                }
                {
                    let mut gone = std::pin::pin!(pool.submit(4096, || Ok(Buffer(vec![0; 4096]))));
                    assert!(futures_util::poll!(gone.as_mut()).is_pending());
                }
                assert_eq!(
                    pool.submit(4096, || Ok(Buffer(vec![0; 4096])))
                        .await
                        .unwrap(),
                    4096
                );
            });
        });
        assert_eq!(
            excess, 0,
            "a pool task held memory past its credit: {excess} bytes"
        );
    }

    /// A work's credit, on a governor of its own, outlasts its buffer, for a
    /// caller that waits and for one that goes away: no other credit is there
    /// to cover a release that comes too early.
    #[test]
    fn a_works_credit_outlasts_its_buffer() {
        let rt = current();
        let (works, held) = (
            MemoryGovernor::unlimited_for_tests(),
            MemoryGovernor::unlimited_for_tests(),
        );
        bind_owner(&held, rt.handle().clone());
        let pool = Pool::<Buffer>::scope_charged(&held, &works, 2).unwrap();
        buffers(&rt, &pool, 2);
        let excess = crate::counting_allocator::excess_over(&works, || {
            rt.block_on(async {
                for _ in 0..3 {
                    assert_eq!(
                        pool.submit(4096, || Ok(Buffer(vec![0; 4096])))
                            .await
                            .unwrap(),
                        4096
                    );
                }
                {
                    let mut gone = std::pin::pin!(pool.submit(4096, || Ok(Buffer(vec![0; 4096]))));
                    assert!(futures_util::poll!(gone.as_mut()).is_pending());
                }
                // Queued behind the abandoned work, so that one has ended
                // when this answers; no yield, whose waker list the runtime
                // makes afresh on every `block_on`.
                assert_eq!(
                    pool.submit(4096, || Ok(Buffer(vec![0; 4096])))
                        .await
                        .unwrap(),
                    4096
                );
            });
        });
        assert_eq!(
            excess, 0,
            "a work's credit was given back before what it pays for: {excess} bytes"
        );
        assert_eq!(
            works.reserved_bytes(),
            0,
            "a work kept its credit after it ended"
        );
    }

    /// Work past the room is refused before anything of it is made.
    #[test]
    fn a_work_past_the_room_is_refused_unmade() {
        let rt = current();
        let g = room(capacity::<Buffer>(2) as u64 + 1024);
        let pool = scope::<Buffer>(&g, &rt, 2);
        let mut made = false;
        let out = rt.block_on(pool.submit(128 * 1024, || {
            made = true;
            Ok(Buffer(vec![0; 128 * 1024]))
        }));
        assert!(
            matches!(out, Err(ShardError::Admission(_))),
            "a work past the room was admitted"
        );
        assert!(!made, "a refused work was made");
    }

    /// The tasks never pass the slots, and a work that panics loses its
    /// answer, not its task.
    #[test]
    fn the_tasks_never_pass_the_slots() {
        let rt = current();
        let g = MemoryGovernor::unlimited_for_tests();
        let pool = scope::<Buffer>(&g, &rt, 2);
        for _ in 0..8 {
            buffers(&rt, &pool, 3);
        }
        assert_eq!(*pool.tasks.lock(), 2, "tasks made past the slots");
        let gp = MemoryGovernor::unlimited_for_tests();
        let panics = scope::<Panics>(&gp, &rt, 1);
        rt.block_on(async {
            assert!(matches!(
                panics.submit(0, || Ok(Panics)).await,
                Err(ShardError::Unavailable)
            ));
            assert!(
                matches!(
                    panics.submit(0, || Ok(Panics)).await,
                    Err(ShardError::Unavailable)
                ),
                "the task died with its work"
            );
        });
        assert_eq!(*panics.tasks.lock(), 1, "a task remade after a panic");
    }

    const WAIT: std::time::Duration = std::time::Duration::from_secs(10);

    fn timed() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    /// Work that marks, as it goes, the credit its governor still holds.
    struct Witness {
        seen: Arc<std::sync::atomic::AtomicU64>,
        works: Arc<MemoryGovernor>,
    }

    impl Drop for Witness {
        fn drop(&mut self) {
            self.seen
                .store(self.works.reserved_bytes(), Ordering::SeqCst);
        }
    }

    impl Work for Witness {
        type Out = ();
        const CELL_FUTURE: usize = 512;
        fn run(self) -> impl std::future::Future<Output = ()> + Send {
            async move { drop(self) }
        }
    }

    /// A work made while its owner runtime ends is answered `Unavailable`
    /// and kept by nothing: once its caller and its pool are gone, so is its
    /// governor.
    #[test]
    fn a_work_made_as_its_owner_runtime_ends_is_answered_and_kept_by_nothing() {
        let g = MemoryGovernor::unlimited_for_tests();
        let owner = threaded();
        let pool = scope::<Buffer>(&g, &owner, 2);
        let caller = timed();
        let out = caller.block_on(async {
            tokio::time::timeout(
                WAIT,
                pool.submit(64, move || {
                    std::thread::spawn(move || owner.shutdown_timeout(WAIT))
                        .join()
                        .unwrap();
                    Ok(Buffer(vec![0; 64]))
                }),
            )
            .await
        });
        let out = out.expect("a work made as its owner runtime ended waited past its bound");
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a work made as its owner runtime ended got {out:?}"
        );
        let weak = Arc::downgrade(&g);
        drop((caller, pool, g));
        assert!(
            weak.upgrade().is_none(),
            "a work made as its owner runtime ended keeps its governor"
        );
    }

    /// A work still queued when its owner runtime ends goes, its buffers
    /// before its credit, and its caller is answered.
    #[test]
    fn a_work_queued_when_its_owner_runtime_ends_goes_before_its_credit() {
        let (works, held) = (
            MemoryGovernor::unlimited_for_tests(),
            MemoryGovernor::unlimited_for_tests(),
        );
        // Never driven: the work stays queued.
        let owner = current();
        bind_owner(&held, owner.handle().clone());
        let pool = Pool::<Witness>::scope_charged(&held, &works, 2).unwrap();
        let seen = Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX));
        let caller = timed();
        let mut waiting = Box::pin(pool.submit(64, || {
            Ok(Witness {
                seen: seen.clone(),
                works: works.clone(),
            })
        }));
        caller.block_on(async {
            assert!(
                futures_util::poll!(waiting.as_mut()).is_pending(),
                "fixture: the work was answered on a runtime nobody drives"
            );
        });
        drop(owner);
        assert_eq!(
            seen.load(Ordering::SeqCst),
            64,
            "a queued work was kept, or went after its credit, when its scope ended"
        );
        assert_eq!(
            works.reserved_bytes(),
            0,
            "a queued work's credit was kept after its scope ended"
        );
        let out = caller
            .block_on(async { tokio::time::timeout(WAIT, waiting).await })
            .expect("a queued work's caller waited past its scope's end");
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a queued work's caller got {out:?}"
        );
    }

    /// An owner runtime that ended before its governor's first pool leaves
    /// that governor no scope: every ask is refused, nothing is kept, and
    /// the charge left is the sentinel's cell, exactly.
    #[test]
    fn a_first_scope_after_its_owner_runtime_ended_is_refused_uncharged() {
        for flavour in ["current", "threaded"] {
            let g = MemoryGovernor::unlimited_for_tests();
            let owner = if flavour == "current" {
                current()
            } else {
                threaded()
            };
            bind_owner(&g, owner.handle().clone());
            owner.shutdown_timeout(WAIT);
            let other = threaded();
            bind_owner(&g, other.handle().clone());
            for ask in 0..2 {
                let out = Pool::<Buffer>::scope(&g, 2);
                assert!(
                    matches!(out, Err(ShardError::Unavailable)),
                    "{flavour} ask {ask}: a scope was made after its owner runtime ended"
                );
                assert_eq!(
                    g.reserved_bytes(),
                    sentinel_cell::<Buffer>() as u64,
                    "{flavour} ask {ask}: a refused scope kept more or less than its sentinel's cell"
                );
                assert!(
                    g.scope().state.is_none(),
                    "{flavour} ask {ask}: a scope was kept after its owner runtime ended"
                );
            }
        }
    }

    /// A first ask that finds its owner runtime gone gives back exactly that
    /// construction's charge but its sentinel's cell, beside other
    /// reservations, and closes the scope: a later ask is refused with
    /// nothing charged, even with no room left for one.
    #[test]
    fn a_scope_found_gone_gives_its_charge_back_once_and_stays_closed() {
        let (cap, cell) = (
            capacity::<Buffer>(2) as u64,
            sentinel_cell::<Buffer>() as u64,
        );
        let g = room(cap + 64);
        let owner = threaded();
        bind_owner(&g, owner.handle().clone());
        owner.shutdown_timeout(WAIT);
        let other = g.try_reserve(64).unwrap();
        let out = Pool::<Buffer>::scope(&g, 2);
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a scope was made after its owner runtime ended"
        );
        assert_eq!(
            g.reserved_bytes(),
            64 + cell,
            "the refused scope did not give back exactly its own charge"
        );
        let full = g.try_reserve(cap - cell).unwrap();
        let out = Pool::<Buffer>::scope(&g, 2);
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a closed scope was asked to charge again: {:?}",
            out.err()
        );
        assert_eq!(
            g.reserved_bytes(),
            cap + 64,
            "a closed scope moved other reservations"
        );
        drop((other, full));
        assert_eq!(
            g.reserved_bytes(),
            cell,
            "a closed scope left more than its sentinel's cell"
        );
    }

    /// A first ask that finds its owner runtime gone gives nothing back while
    /// its sentinel, past the end, still holds the scope's state: what goes
    /// back follows the freeing of what it pays for, and only then.
    #[test]
    fn a_scope_found_gone_gives_nothing_back_while_its_state_is_held() {
        let cap = capacity::<Buffer>(2) as u64;
        let g = room(cap);
        let owner = current();
        bind_owner(&g, owner.handle().clone());
        drop(owner);
        HOLD_AT_END.with(|hold| *hold.borrow_mut() = Some(None));
        let out = Pool::<Buffer>::scope(&g, 2);
        let held = HOLD_AT_END.with(|hold| hold.borrow_mut().take()).flatten();
        assert!(
            held.is_some(),
            "fixture: the sentinel did not end on the asking thread"
        );
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a scope was made after its owner runtime ended"
        );
        assert_eq!(
            g.reserved_bytes(),
            cap,
            "a refused scope gave back memory its sentinel still holds"
        );
        drop(held);
        let kept = g.reserved_bytes();
        assert!(
            kept < cap,
            "the scope's state was freed and nothing was given back"
        );
        let out = Pool::<Buffer>::scope(&g, 2);
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a closed scope was asked again: {:?}",
            out.err()
        );
        assert_eq!(g.reserved_bytes(), kept, "a closed scope moved its charge");
    }

    /// The sentinel's cell, as charged, holds its task: what the runtime
    /// allocates to spawn it fits in it.
    #[test]
    fn the_sentinel_cell_holds_its_task() {
        let rt = current();
        let g = MemoryGovernor::unlimited_for_tests();
        rt.block_on(async {
            for _ in 0..4 {
                tokio::spawn(async {}).await.unwrap();
            }
        });
        let sentinel = Sentinel::<Buffer>::alone(2);
        let cover = g.try_reserve(sentinel_cell::<Buffer>() as u64).unwrap();
        let mut task = None;
        let excess = crate::counting_allocator::excess_over(&g, || {
            task = Some(rt.spawn(sentinel_task(sentinel)))
        });
        assert_eq!(
            excess,
            0,
            "the sentinel's task took {excess} bytes past its cell of {}",
            sentinel_cell::<Buffer>()
        );
        drop((task, cover));
    }

    /// Its builder the last to hold it: a first ask that finds its owner
    /// runtime gone gives back what it paid for once that is freed, all but
    /// its sentinel's cell, and the scope stays closed with no room left.
    #[test]
    fn a_scope_found_gone_by_its_builder_gives_back_all_but_its_sentinel_cell() {
        let (cap, cell) = (capacity::<Buffer>(2) as u64, sentinel_cell::<Buffer>());
        let g = room(cap);
        let owner = current();
        bind_owner(&g, owner.handle().clone());
        drop(owner);
        let mut out = None;
        let excess = crate::counting_allocator::excess_over_beside(&g, cell as isize, || {
            out = Some(Pool::<Buffer>::scope(&g, 2))
        });
        assert!(
            matches!(out, Some(Err(ShardError::Unavailable))),
            "a scope was made after its owner runtime ended"
        );
        assert_eq!(
            g.reserved_bytes(),
            cell as u64,
            "a refused scope kept more or less than its sentinel's cell"
        );
        assert_eq!(
            excess, 0,
            "a refund went before what it pays for was freed: {excess} bytes"
        );
        let out = Pool::<Buffer>::scope(&g, 2);
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a closed scope was asked to charge again: {:?}",
            out.err()
        );
        assert_eq!(
            g.reserved_bytes(),
            cell as u64,
            "a closed scope moved its charge"
        );
    }

    /// Its sentinel the last to hold it: nothing goes back while the
    /// sentinel, past the end, holds the scope's state; once it lets go, all
    /// but its cell goes back, after what it pays for is freed.
    #[test]
    fn a_scope_found_gone_while_its_sentinel_holds_it_gives_back_once_it_lets_go() {
        let (cap, cell) = (capacity::<Buffer>(2) as u64, sentinel_cell::<Buffer>());
        let g = room(cap);
        let owner = current();
        bind_owner(&g, owner.handle().clone());
        drop(owner);
        HOLD_AT_END.with(|hold| *hold.borrow_mut() = Some(Some(Box::new(None::<Held<Buffer>>))));
        let (mut out, mut while_held, mut fixture) = (None, 0, false);
        let excess = crate::counting_allocator::excess_over_beside(&g, cell as isize, || {
            out = Some(Pool::<Buffer>::scope(&g, 2));
            while_held = g.reserved_bytes();
            let held = HOLD_AT_END.with(|hold| {
                let mut hold = hold.borrow_mut();
                hold.as_mut()
                    .and_then(|slot| slot.as_mut())
                    .and_then(|slot| slot.downcast_mut::<Option<Held<Buffer>>>())
                    .and_then(Option::take)
            });
            fixture = held.is_some();
            drop(held);
        });
        HOLD_AT_END.with(|hold| hold.borrow_mut().take());
        assert!(
            fixture,
            "fixture: the sentinel did not end on the asking thread"
        );
        assert!(
            matches!(out, Some(Err(ShardError::Unavailable))),
            "a scope was made after its owner runtime ended"
        );
        assert_eq!(
            while_held, cap,
            "a refused scope gave back memory its sentinel still holds"
        );
        assert_eq!(
            g.reserved_bytes(),
            cell as u64,
            "a refused scope kept more or less than its sentinel's cell"
        );
        assert_eq!(
            excess, 0,
            "a refund went before what it pays for was freed: {excess} bytes"
        );
        let out = Pool::<Buffer>::scope(&g, 2);
        assert!(
            matches!(out, Err(ShardError::Unavailable)),
            "a closed scope was asked to charge again: {:?}",
            out.err()
        );
        assert_eq!(
            g.reserved_bytes(),
            cell as u64,
            "a closed scope moved its charge"
        );
    }

    /// Guard: a first ask racing its owner runtime's end is either refused
    /// with nothing charged or kept, or makes the scope that end then closes.
    #[test]
    fn a_first_scope_racing_its_owner_runtimes_end_is_refused_or_ends() {
        for round in 0..32 {
            let g = MemoryGovernor::unlimited_for_tests();
            let owner = threaded();
            bind_owner(&g, owner.handle().clone());
            let ending = std::thread::spawn(move || owner.shutdown_timeout(WAIT));
            let out = Pool::<Buffer>::scope(&g, 2);
            ending.join().unwrap();
            match out {
                Err(ShardError::Unavailable) => {
                    assert_eq!(
                        g.reserved_bytes(),
                        sentinel_cell::<Buffer>() as u64,
                        "round {round}: a refused scope left more or less than its sentinel's cell"
                    );
                    assert!(
                        g.scope().state.is_none(),
                        "round {round}: a refused scope was kept"
                    );
                }
                Ok(pool) => {
                    assert_eq!(
                        g.reserved_bytes(),
                        capacity::<Buffer>(2) as u64,
                        "round {round}: the scope's charge is not its capacity"
                    );
                    let again = Pool::<Buffer>::scope(&g, 2).expect("the made scope stays");
                    assert!(
                        Arc::ptr_eq(&again, &pool),
                        "round {round}: a second pool after the owner runtime ended"
                    );
                    let out = timed()
                        .block_on(async {
                            tokio::time::timeout(WAIT, pool.submit(64, || Ok(Buffer(vec![0; 64]))))
                                .await
                        })
                        .expect("a work on an ended scope waited past its bound");
                    assert!(
                        matches!(out, Err(ShardError::Unavailable)),
                        "round {round}: a work served after the owner runtime ended: {out:?}"
                    );
                }
                Err(e) => {
                    panic!("round {round}: a first ask racing the owner runtime's end got {e:?}")
                }
            }
        }
    }

    /// A governor whose stores and callers are gone is not held by its pool.
    #[test]
    fn a_pool_does_not_hold_its_governor() {
        let rt = current();
        let g = MemoryGovernor::unlimited_for_tests();
        let pool = scope::<Buffer>(&g, &rt, 2);
        buffers(&rt, &pool, 2);
        drop(pool);
        assert_eq!(Arc::strong_count(&g), 1, "the pool holds its governor");
    }
}
