// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The password waiting room: who runs the next password check.
//!
//! A fixed number of slots run password checks. A login that finds them all
//! busy waits in a bounded queue: FIFO inside its source, round robin across
//! sources, one slot per turn. A slot freed by a finished check passes to the
//! next waiter under the same lock that frees it, so a free slot and a
//! non-empty queue never coexist: a newcomer never takes a slot granted to a
//! waiter. Round robin does let a newcomer's source be served before waiters
//! queued earlier at another source; inside one source the order is arrival.
//!
//! No waker is woken or dropped under the lock: one that re-enters the queue
//! from its `wake` or its destructor finds it free.
//!
//! Dependency-free: the deadlines and the Argon2 job live in
//! `auth_admission`. Under `cfg(loom)` the lock and `Arc` are loom's.

#[cfg(loom)]
use loom::sync::{Arc, Mutex};
#[cfg(not(any(loom, kani)))]
use std::sync::{Arc, Mutex};
// The bounded proofs are single-threaded: their harness supplies the lock.
#[cfg(kani)]
use {crate::kani_lock::Mutex, std::sync::Arc};

use std::collections::VecDeque;
use std::task::{Context, Poll, Waker};

/// A password slot, held until dropped: the check that runs on it owns it.
pub(crate) struct Slot<S: Copy + Eq> {
    queue: Arc<Queue<S>>,
}

/// A login's wait for its turn. Dropped before the turn is handed over (a
/// deadline, the connection gone), it cancels: a slot already granted to it
/// passes to the next waiter.
pub(crate) struct WaitTurn<S: Copy + Eq> {
    queue: Arc<Queue<S>>,
    ticket: Ticket,
    finished: bool,
}

/// What [`Queue::admit`] gives a login.
pub(crate) enum Admit<S: Copy + Eq> {
    Run(Slot<S>),
    Wait(WaitTurn<S>),
    /// Busy, a cap, or closed: never `Run` or `Wait`.
    Refused(Entry),
}

impl<S: Copy + Eq> Queue<S> {
    pub(crate) fn admit(queue: &Arc<Self>, source: S, may_wait: bool) -> Admit<S> {
        match queue.enter(source, may_wait) {
            Entry::Run => Admit::Run(Slot {
                queue: Arc::clone(queue),
            }),
            Entry::Wait(ticket) => Admit::Wait(WaitTurn {
                queue: Arc::clone(queue),
                ticket,
                finished: false,
            }),
            refused => Admit::Refused(refused),
        }
    }
}

impl<S: Copy + Eq> Drop for Slot<S> {
    fn drop(&mut self) {
        self.queue.release();
    }
}

impl<S: Copy + Eq> std::future::Future for WaitTurn<S> {
    type Output = Option<Slot<S>>;
    fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let turn = match self.queue.poll_turn(self.ticket, cx.waker()) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(turn) => turn,
        };
        self.finished = true;
        Poll::Ready((turn == Turn::Run).then(|| Slot {
            queue: Arc::clone(&self.queue),
        }))
    }
}

impl<S: Copy + Eq> Drop for WaitTurn<S> {
    fn drop(&mut self) {
        if !self.finished {
            self.queue.cancel(self.ticket);
        }
    }
}

/// One waiter's place in the queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ticket(u64);

/// The queue's bounds: password slots, waiters in all, waiters per source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Caps {
    pub(crate) slots: usize,
    pub(crate) waiters: usize,
    pub(crate) per_source: usize,
}

/// What a login gets when it arrives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Entry {
    /// A slot is the caller's now; it gives it back with [`Queue::release`].
    Run,
    /// Queued; [`Queue::take`] tells when its turn has come.
    Wait(Ticket),
    /// No slot free and the caller may not wait.
    Busy,
    /// Every waiter place is taken.
    FullGlobal,
    /// This source's waiter places are taken.
    FullSource,
    /// The queue is closed: the server is shutting down.
    Closed,
}

/// What [`Queue::take`] finds for a ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Turn {
    /// Still waiting.
    Waiting,
    /// The slot is the caller's now.
    Run,
    /// Not in the queue: taken already, cancelled, or refused at close.
    Gone,
}

/// Fixed-cardinality counters: no source, user or tenant in them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Waiters queued now.
    pub(crate) waiters: usize,
    /// Slots held by running checks (granted and taken, not yet released).
    pub(crate) running: usize,
    /// Slots granted to a waiter that has not taken its turn yet.
    pub(crate) granted: usize,
    /// Slots free.
    pub(crate) free: usize,
    /// Sources with a waiter queued.
    pub(crate) sources: usize,
    pub(crate) refused_global: u64,
    pub(crate) refused_source: u64,
    pub(crate) busy: u64,
    pub(crate) cancelled: u64,
}

pub(crate) struct Queue<S> {
    caps: Caps,
    state: Mutex<State<S>>,
}

struct State<S> {
    free: usize,
    queued: usize,
    /// Sources with a waiter, in turn order; each with its waiters in order.
    // Linear scans, bounded by `caps.waiters`; a map if the cap grows past a few thousand.
    ring: VecDeque<(S, VecDeque<Ticket>)>,
    /// Granted, not yet taken: each holds a slot.
    granted: Vec<Ticket>,
    /// The waker of each waiter that has polled, queued or granted.
    wakers: Vec<(Ticket, Waker)>,
    next: u64,
    closed: bool,
    counts: Counts,
}

impl<S: Copy + Eq> State<S> {
    /// A freed slot: to the front source's first waiter, that source then
    /// going to the back of the ring; or to the free slots.
    fn pass_on(&mut self) -> Option<Ticket> {
        let Some((source, mut line)) = self.ring.pop_front() else {
            self.free += 1;
            return None;
        };
        let ticket = line.pop_front().expect("a source in the ring has a waiter");
        if !line.is_empty() {
            self.ring.push_back((source, line));
        }
        self.queued -= 1;
        self.granted.push(ticket);
        Some(ticket)
    }

    fn waker_of(&mut self, ticket: Ticket) -> Option<Waker> {
        let i = self.wakers.iter().position(|(t, _)| *t == ticket)?;
        Some(self.wakers.swap_remove(i).1)
    }

    /// `ticket` out of the ring, if it is queued there.
    fn unqueue(&mut self, ticket: Ticket) -> bool {
        let Some(i) = self
            .ring
            .iter()
            .position(|(_, line)| line.contains(&ticket))
        else {
            return false;
        };
        let line = &mut self.ring[i].1;
        line.retain(|t| *t != ticket);
        if line.is_empty() {
            self.ring.remove(i);
        }
        self.queued -= 1;
        true
    }
}

impl<S: Copy + Eq> Queue<S> {
    pub(crate) fn new(caps: Caps) -> Self {
        let state = State {
            free: caps.slots,
            queued: 0,
            ring: VecDeque::new(),
            granted: Vec::new(),
            wakers: Vec::new(),
            next: 0,
            closed: false,
            counts: Counts::default(),
        };
        Self {
            caps,
            state: Mutex::new(state),
        }
    }

    fn lock(&self) -> impl std::ops::DerefMut<Target = State<S>> + '_ {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A login from `source` arriving. `may_wait` false: it runs now or is busy.
    pub(crate) fn enter(&self, source: S, may_wait: bool) -> Entry {
        let mut s = self.lock();
        if s.closed {
            return Entry::Closed;
        }
        // A free slot implies an empty queue (see `pass_on`): no one is overtaken.
        if s.free > 0 {
            s.free -= 1;
            return Entry::Run;
        }
        if !may_wait {
            s.counts.busy += 1;
            return Entry::Busy;
        }
        if s.queued >= self.caps.waiters {
            s.counts.refused_global += 1;
            return Entry::FullGlobal;
        }
        let i = s.ring.iter().position(|(src, _)| *src == source);
        if i.is_some_and(|i| s.ring[i].1.len() >= self.caps.per_source) {
            s.counts.refused_source += 1;
            return Entry::FullSource;
        }
        let ticket = Ticket(s.next);
        // A ticket number comes back only after 2^64 admissions, while at most
        // `waiters + slots` tickets are alive at once.
        s.next = s.next.wrapping_add(1);
        match i {
            Some(i) => s.ring[i].1.push_back(ticket),
            None => s.ring.push_back((source, VecDeque::from([ticket]))),
        }
        s.queued += 1;
        Entry::Wait(ticket)
    }

    /// Whether `ticket`'s turn has come; a `Run` answer hands the slot over.
    pub(crate) fn take(&self, ticket: Ticket) -> Turn {
        self.turn(ticket, None)
    }

    /// [`Self::take`], keeping `waker` to wake while the ticket waits.
    fn turn(&self, ticket: Ticket, waker: Option<&Waker>) -> Turn {
        let mut s = self.lock();
        let (turn, old) = if let Some(i) = s.granted.iter().position(|t| *t == ticket) {
            s.granted.swap_remove(i);
            (Turn::Run, s.waker_of(ticket))
        } else if !s.ring.iter().any(|(_, line)| line.contains(&ticket)) {
            (Turn::Gone, s.waker_of(ticket))
        } else {
            let old = match (waker, s.wakers.iter_mut().find(|(t, _)| *t == ticket)) {
                (Some(w), Some((_, kept))) => Some(std::mem::replace(kept, w.clone())),
                (Some(w), None) => {
                    s.wakers.push((ticket, w.clone()));
                    None
                }
                (None, _) => None,
            };
            (Turn::Waiting, old)
        };
        drop(s);
        drop(old);
        turn
    }

    fn poll_turn(&self, ticket: Ticket, waker: &Waker) -> Poll<Turn> {
        match self.turn(ticket, Some(waker)) {
            Turn::Waiting => Poll::Pending,
            done => Poll::Ready(done),
        }
    }

    /// The waiter of `ticket` has gone (deadline, cancellation, connection
    /// closed). A slot already granted to it passes on; the ticket that slot
    /// was granted to is returned, and its waiter woken.
    pub(crate) fn cancel(&self, ticket: Ticket) -> Option<Ticket> {
        let mut s = self.lock();
        let own = s.waker_of(ticket);
        let next = if s.unqueue(ticket) {
            s.counts.cancelled += 1;
            drop(s);
            None
        } else if let Some(i) = s.granted.iter().position(|t| *t == ticket) {
            s.granted.swap_remove(i);
            s.counts.cancelled += 1;
            Self::hand_over(s)
        } else {
            drop(s);
            None
        };
        drop(own);
        next
    }

    /// A running check ended: its slot passes to the next waiter, whose
    /// ticket is returned and who is woken, or back to the free slots.
    pub(crate) fn release(&self) -> Option<Ticket> {
        let s = self.lock();
        debug_assert!(
            s.free + s.granted.len() < self.caps.slots,
            "a slot released that was not running"
        );
        Self::hand_over(s)
    }

    /// A freed slot passed on; the waiter it went to woken once the lock is gone.
    fn hand_over(mut s: impl std::ops::DerefMut<Target = State<S>>) -> Option<Ticket> {
        let ticket = s.pass_on()?;
        let waker = s.waker_of(ticket);
        drop(s);
        if let Some(w) = waker {
            w.wake();
        }
        Some(ticket)
    }

    /// Shutdown: every queued waiter is refused (their tickets returned, and
    /// they are woken) and new logins get [`Entry::Closed`]. Running checks
    /// and granted slots end on their own.
    pub(crate) fn close(&self) -> Vec<Ticket> {
        let mut s = self.lock();
        s.closed = true;
        s.queued = 0;
        let refused: Vec<Ticket> = s.ring.drain(..).flat_map(|(_, line)| line).collect();
        let wakers: Vec<Waker> = refused.iter().filter_map(|t| s.waker_of(*t)).collect();
        drop(s);
        wakers.into_iter().for_each(Waker::wake);
        refused
    }

    pub(crate) fn counts(&self) -> Counts {
        let s = self.lock();
        let granted = s.granted.len();
        Counts {
            waiters: s.queued,
            running: self.caps.slots - s.free - granted,
            granted,
            free: s.free,
            sources: s.ring.len(),
            ..s.counts
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    const ONE: Caps = Caps {
        slots: 1,
        waiters: 8,
        per_source: 4,
    };

    fn wait(e: Entry) -> Ticket {
        match e {
            Entry::Wait(t) => t,
            other => panic!("expected to wait, got {other:?}"),
        }
    }

    /// Slots, waiters and sources add up, whatever happened.
    fn balanced<S: Copy + Eq>(q: &Queue<S>, caps: Caps) {
        let c = q.counts();
        assert_eq!(
            c.running + c.granted + c.free,
            caps.slots,
            "slots lost or made: {c:?}"
        );
        assert!(c.waiters <= caps.waiters, "{c:?}");
        assert!(
            c.free == 0 || c.waiters == 0,
            "a free slot beside a waiter: {c:?}"
        );
    }

    #[test]
    fn a_free_slot_runs_at_once() {
        let q = Queue::new(ONE);
        assert_eq!(q.enter('a', true), Entry::Run);
        assert_eq!(q.counts().running, 1);
        balanced(&q, ONE);
        assert_eq!(q.release(), None);
        assert_eq!(q.counts().free, 1);
    }

    #[test]
    fn a_released_slot_goes_to_the_waiter() {
        let q = Queue::new(ONE);
        assert_eq!(q.enter('a', true), Entry::Run);
        let t = wait(q.enter('b', true));
        assert_eq!(q.take(t), Turn::Waiting);
        assert_eq!(q.release(), Some(t));
        balanced(&q, ONE);
        assert_eq!(q.counts().granted, 1);
        assert_eq!(q.take(t), Turn::Run);
        assert_eq!(q.take(t), Turn::Gone, "a turn taken twice");
        assert_eq!(q.counts().running, 1);
        assert_eq!(q.release(), None);
        balanced(&q, ONE);
    }

    /// Round robin across sources, FIFO inside one; a source that keeps
    /// arriving does not starve another.
    #[test]
    fn sources_take_turns_and_each_keeps_its_order() {
        let caps = Caps {
            slots: 1,
            waiters: 16,
            per_source: 8,
        };
        let q = Queue::new(caps);
        assert_eq!(q.enter('a', true), Entry::Run);
        let (a1, a2, a3) = (
            wait(q.enter('a', true)),
            wait(q.enter('a', true)),
            wait(q.enter('a', true)),
        );
        let b1 = wait(q.enter('b', true));
        let mut order = Vec::new();
        let next = |q: &Queue<char>, order: &mut Vec<Ticket>| {
            let t = q.release().expect("a waiter was skipped");
            assert_eq!(q.take(t), Turn::Run);
            order.push(t);
        };
        next(&q, &mut order);
        // A newcomer from the busy source goes behind its own source's line.
        let a4 = wait(q.enter('a', true));
        let b2 = wait(q.enter('b', true));
        for _ in 0..5 {
            next(&q, &mut order);
        }
        assert_eq!(order, vec![a1, b1, a2, b2, a3, a4]);
        assert_eq!(q.release(), None);
        balanced(&q, caps);
        assert_eq!(q.counts().sources, 0, "a drained source kept its place");
    }

    /// A slot granted but not yet taken is not free: a newcomer waits.
    #[test]
    fn a_newcomer_does_not_overtake_a_granted_waiter() {
        let q = Queue::new(ONE);
        assert_eq!(q.enter('a', true), Entry::Run);
        let t = wait(q.enter('b', true));
        assert_eq!(q.release(), Some(t));
        assert!(
            matches!(q.enter('c', true), Entry::Wait(_)),
            "a newcomer took a granted slot"
        );
        assert_eq!(
            q.enter('d', false),
            Entry::Busy,
            "an immediate try took a granted slot"
        );
        balanced(&q, ONE);
    }

    /// No wait allowed: a free slot runs, else busy, and nothing is queued.
    #[test]
    fn a_login_that_may_not_wait_is_busy_and_queues_nothing() {
        let q = Queue::new(ONE);
        assert_eq!(q.enter('a', false), Entry::Run);
        assert_eq!(q.enter('a', false), Entry::Busy);
        let c = q.counts();
        assert_eq!((c.waiters, c.busy), (0, 1));
        balanced(&q, ONE);
    }

    #[test]
    fn the_caps_refuse_and_count() {
        let caps = Caps {
            slots: 1,
            waiters: 3,
            per_source: 2,
        };
        let q = Queue::new(caps);
        assert_eq!(q.enter('a', true), Entry::Run);
        wait(q.enter('a', true));
        wait(q.enter('a', true));
        assert_eq!(q.enter('a', true), Entry::FullSource);
        // Another source still gets in while the global cap allows it.
        wait(q.enter('b', true));
        assert_eq!(q.enter('c', true), Entry::FullGlobal);
        let c = q.counts();
        assert_eq!((c.waiters, c.refused_source, c.refused_global), (3, 1, 1));
        balanced(&q, caps);
    }

    #[test]
    fn a_cancelled_waiter_leaves_nothing_behind() {
        let q = Queue::new(ONE);
        assert_eq!(q.enter('a', true), Entry::Run);
        let t = wait(q.enter('b', true));
        assert_eq!(q.cancel(t), None);
        assert_eq!(q.take(t), Turn::Gone);
        let c = q.counts();
        assert_eq!((c.waiters, c.sources, c.cancelled), (0, 0, 1));
        assert_eq!(q.release(), None);
        balanced(&q, ONE);
        assert_eq!(q.counts().free, 1);
    }

    /// Cancelled after its turn came, before taking it: the slot passes on.
    #[test]
    fn a_granted_slot_cancelled_passes_to_the_next() {
        let q = Queue::new(ONE);
        assert_eq!(q.enter('a', true), Entry::Run);
        let (t1, t2) = (wait(q.enter('b', true)), wait(q.enter('c', true)));
        assert_eq!(q.release(), Some(t1));
        assert_eq!(q.cancel(t1), Some(t2), "the granted slot did not pass on");
        assert_eq!(q.take(t1), Turn::Gone);
        assert_eq!(q.take(t2), Turn::Run);
        assert_eq!(q.release(), None);
        balanced(&q, ONE);
        assert_eq!(q.counts().free, 1);
    }

    #[test]
    fn a_granted_slot_cancelled_with_no_one_left_is_free() {
        let q = Queue::new(ONE);
        assert_eq!(q.enter('a', true), Entry::Run);
        let t = wait(q.enter('b', true));
        assert_eq!(q.release(), Some(t));
        assert_eq!(q.cancel(t), None);
        assert_eq!(q.counts().free, 1);
        balanced(&q, ONE);
    }

    /// Cancelling a turn already taken, or twice, changes nothing.
    #[test]
    fn a_late_or_second_cancel_changes_nothing() {
        let q = Queue::new(ONE);
        assert_eq!(q.enter('a', true), Entry::Run);
        let t = wait(q.enter('b', true));
        assert_eq!(q.release(), Some(t));
        assert_eq!(q.take(t), Turn::Run);
        assert_eq!(q.cancel(t), None);
        assert_eq!(q.cancel(t), None);
        let c = q.counts();
        assert_eq!((c.running, c.free, c.cancelled), (1, 0, 0));
        balanced(&q, ONE);
    }

    #[test]
    fn close_refuses_the_waiters_and_the_newcomers() {
        let q = Queue::new(Caps {
            slots: 1,
            waiters: 8,
            per_source: 4,
        });
        assert_eq!(q.enter('a', true), Entry::Run);
        let (t1, t2) = (wait(q.enter('b', true)), wait(q.enter('c', true)));
        let mut refused = q.close();
        refused.sort_by_key(|t| t.0);
        assert_eq!(refused, vec![t1, t2]);
        assert_eq!((q.take(t1), q.take(t2)), (Turn::Gone, Turn::Gone));
        assert_eq!(q.enter('d', true), Entry::Closed);
        assert_eq!(q.enter('d', false), Entry::Closed);
        // The running check ends on its own; its slot is not handed to anyone.
        assert_eq!(q.release(), None);
        let c = q.counts();
        assert_eq!((c.waiters, c.sources, c.free), (0, 0, 1));
    }

    #[test]
    fn several_slots_run_side_by_side() {
        let caps = Caps {
            slots: 2,
            waiters: 4,
            per_source: 4,
        };
        let q = Queue::new(caps);
        assert_eq!(
            (q.enter('a', true), q.enter('a', true)),
            (Entry::Run, Entry::Run)
        );
        let t = wait(q.enter('b', true));
        assert_eq!(q.release(), Some(t));
        assert_eq!(q.take(t), Turn::Run);
        assert_eq!((q.release(), q.release()), (None, None));
        balanced(&q, caps);
        assert_eq!(q.counts().free, 2);
    }

    // ---- the owned side: slots, waits, wakers ----

    struct Count(std::sync::atomic::AtomicUsize);
    impl std::task::Wake for Count {
        fn wake(self: std::sync::Arc<Self>) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    fn waker() -> (std::sync::Arc<Count>, std::task::Waker) {
        let c = std::sync::Arc::new(Count(std::sync::atomic::AtomicUsize::new(0)));
        (c.clone(), std::task::Waker::from(c))
    }
    fn woken(c: &Count) -> usize {
        c.0.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn poll<S: Copy + Eq>(
        w: &mut WaitTurn<S>,
        k: &std::task::Waker,
    ) -> std::task::Poll<Option<Slot<S>>> {
        std::future::Future::poll(
            std::pin::Pin::new(w),
            &mut std::task::Context::from_waker(k),
        )
    }
    fn admitted<S: Copy + Eq>(a: Admit<S>) -> Slot<S> {
        match a {
            Admit::Run(s) => s,
            _ => panic!("expected to run"),
        }
    }
    fn waiting<S: Copy + Eq>(a: Admit<S>) -> WaitTurn<S> {
        match a {
            Admit::Wait(w) => w,
            _ => panic!("expected to wait"),
        }
    }

    #[test]
    fn a_dropped_slot_is_released() {
        let q = Arc::new(Queue::new(ONE));
        let slot = admitted(Queue::admit(&q, 'a', true));
        assert_eq!(q.counts().running, 1);
        drop(slot);
        assert_eq!(q.counts().free, 1);
    }

    #[test]
    fn a_waiter_is_woken_when_its_turn_comes() {
        let q = Arc::new(Queue::new(ONE));
        let slot = admitted(Queue::admit(&q, 'a', true));
        let mut w = waiting(Queue::admit(&q, 'b', true));
        let (c, k) = waker();
        assert!(poll(&mut w, &k).is_pending());
        assert_eq!(woken(&c), 0);
        drop(slot);
        assert_eq!(woken(&c), 1, "the waiter was not woken");
        let std::task::Poll::Ready(Some(slot)) = poll(&mut w, &k) else {
            panic!("the turn was not handed over")
        };
        assert_eq!(q.counts().running, 1);
        drop((w, slot));
        assert_eq!(q.counts().free, 1);
    }

    /// Re-polled with another waker: only the latest one is woken.
    #[test]
    fn the_latest_waker_is_the_one_woken() {
        let q = Arc::new(Queue::new(ONE));
        let slot = admitted(Queue::admit(&q, 'a', true));
        let mut w = waiting(Queue::admit(&q, 'b', true));
        let ((old, k1), (new, k2)) = (waker(), waker());
        assert!(poll(&mut w, &k1).is_pending());
        assert!(poll(&mut w, &k2).is_pending());
        drop(slot);
        assert_eq!((woken(&old), woken(&new)), (0, 1));
    }

    /// A wait dropped after its turn came, before it was polled again: the
    /// slot passes to the next waiter, who is woken.
    #[test]
    fn a_wait_dropped_after_its_turn_wakes_the_next() {
        let q = Arc::new(Queue::new(ONE));
        let slot = admitted(Queue::admit(&q, 'a', true));
        let mut first = waiting(Queue::admit(&q, 'b', true));
        let mut second = waiting(Queue::admit(&q, 'c', true));
        let ((_, k1), (c2, k2)) = (waker(), waker());
        assert!(poll(&mut first, &k1).is_pending() && poll(&mut second, &k2).is_pending());
        drop(slot);
        drop(first);
        assert_eq!(woken(&c2), 1, "the next waiter was not woken");
        assert!(matches!(
            poll(&mut second, &k2),
            std::task::Poll::Ready(Some(_))
        ));
        assert_eq!(q.counts().free, 1);
    }

    /// A wait dropped before its turn leaves nothing, and a finished wait's
    /// drop does not cancel the slot it handed over.
    #[test]
    fn dropping_a_wait_cancels_only_what_it_still_holds() {
        let q = Arc::new(Queue::new(ONE));
        let slot = admitted(Queue::admit(&q, 'a', true));
        drop(waiting(Queue::admit(&q, 'b', true)));
        assert_eq!((q.counts().waiters, q.counts().cancelled), (0, 1));
        let mut w = waiting(Queue::admit(&q, 'c', true));
        let (_, k) = waker();
        drop(slot);
        let std::task::Poll::Ready(Some(slot)) = poll(&mut w, &k) else {
            panic!()
        };
        drop(w);
        let c = q.counts();
        assert_eq!(
            (c.running, c.cancelled),
            (1, 1),
            "a finished wait cancelled its slot"
        );
        drop(slot);
    }

    #[test]
    fn close_wakes_the_waiters_with_no_turn() {
        let q = Arc::new(Queue::new(ONE));
        let slot = admitted(Queue::admit(&q, 'a', true));
        let mut w = waiting(Queue::admit(&q, 'b', true));
        let (c, k) = waker();
        assert!(poll(&mut w, &k).is_pending());
        q.close();
        assert_eq!(woken(&c), 1);
        assert!(matches!(poll(&mut w, &k), std::task::Poll::Ready(None)));
        assert!(matches!(
            Queue::admit(&q, 'c', true),
            Admit::Refused(Entry::Closed)
        ));
        drop(slot);
        assert_eq!(q.counts().free, 1);
    }

    /// A waker whose destructor reads the queue's counts: dropped under the
    /// queue's lock, it would wait on that lock forever.
    struct Reenter(std::sync::Arc<Queue<char>>);
    #[allow(clippy::manual_noop_waker)] // the point of this waker is its `Drop`
    impl std::task::Wake for Reenter {
        fn wake(self: std::sync::Arc<Self>) {}
    }
    impl Drop for Reenter {
        fn drop(&mut self) {
            let _ = self.0.counts();
        }
    }

    /// `f` ends within two seconds; a lock taken twice on one thread does not.
    fn ends(what: &str, f: impl FnOnce() + Send + 'static) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            f();
            let _ = tx.send(());
        });
        assert!(
            rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok(),
            "{what}: a waker was dropped under the lock"
        );
    }

    #[test]
    fn a_waker_that_reenters_on_drop_finds_the_queue_free() {
        // Removed by a cancel.
        ends("cancel", || {
            let q = Arc::new(Queue::new(ONE));
            let slot = admitted(Queue::admit(&q, 'a', true));
            let mut w = waiting(Queue::admit(&q, 'b', true));
            assert!(
                poll(
                    &mut w,
                    &std::task::Waker::from(std::sync::Arc::new(Reenter(q.clone())))
                )
                .is_pending()
            );
            drop(w);
            drop(slot);
        });
        // Replaced by a later poll with another waker.
        ends("replace", || {
            let q = Arc::new(Queue::new(ONE));
            let slot = admitted(Queue::admit(&q, 'a', true));
            let mut w = waiting(Queue::admit(&q, 'b', true));
            assert!(
                poll(
                    &mut w,
                    &std::task::Waker::from(std::sync::Arc::new(Reenter(q.clone())))
                )
                .is_pending()
            );
            let (_, k) = waker();
            assert!(poll(&mut w, &k).is_pending());
            drop((w, slot));
        });
        // Removed when the ticket is found gone after a close.
        ends("gone", || {
            let q = Arc::new(Queue::new(ONE));
            let slot = admitted(Queue::admit(&q, 'a', true));
            let mut w = waiting(Queue::admit(&q, 'b', true));
            let k = std::task::Waker::from(std::sync::Arc::new(Reenter(q.clone())));
            assert!(poll(&mut w, &k).is_pending());
            drop(k);
            q.close();
            assert!(matches!(
                poll(&mut w, &waker().1),
                std::task::Poll::Ready(None)
            ));
            drop(slot);
        });
        // Woken and dropped by a hand-over.
        ends("hand-over", || {
            let q = Arc::new(Queue::new(ONE));
            let slot = admitted(Queue::admit(&q, 'a', true));
            let mut w = waiting(Queue::admit(&q, 'b', true));
            let k = std::task::Waker::from(std::sync::Arc::new(Reenter(q.clone())));
            assert!(poll(&mut w, &k).is_pending());
            drop(k);
            drop(slot);
            drop(w);
        });
    }

    /// Every sequence of up to five operations on small queues, run on the
    /// real code against a model the test keeps: the queued tickets (each
    /// leaves by a grant, a cancel or a close), and the checks running.
    /// Bounded and exhaustive within the bounds; no claim past them.
    #[test]
    fn every_short_sequence_keeps_slots_caps_and_order() {
        #[derive(Clone, Copy, Debug)]
        enum Op {
            Enter(u8, bool),
            Release,
            Cancel(usize),
            Take(usize),
            Close,
        }
        let mut alphabet = vec![Op::Release, Op::Close];
        for s in 0..3 {
            alphabet.extend([Op::Enter(s, true), Op::Enter(s, false)]);
        }
        for i in 0..3 {
            alphabet.extend([Op::Cancel(i), Op::Take(i)]);
        }
        let configs = [
            Caps {
                slots: 1,
                waiters: 2,
                per_source: 1,
            },
            Caps {
                slots: 2,
                waiters: 2,
                per_source: 2,
            },
            Caps {
                slots: 1,
                waiters: 3,
                per_source: 2,
            },
        ];
        let mut sequences = 0u64;
        for caps in configs {
            let n = alphabet.len();
            for code in 0..n.pow(5) {
                let ops: Vec<Op> = (0..5).map(|k| alphabet[code / n.pow(k) % n]).collect();
                sequences += 1;
                let q = Queue::new(caps);
                let mut issued: Vec<Ticket> = Vec::new();
                let mut queued: Vec<(Ticket, u8)> = Vec::new();
                let mut granted: Vec<Ticket> = Vec::new();
                let mut running = 0usize;
                let grant = |t: Option<Ticket>,
                             queued: &mut Vec<(Ticket, u8)>,
                             granted: &mut Vec<Ticket>| {
                    if let Some(t) = t {
                        let i = queued
                            .iter()
                            .position(|(q, _)| *q == t)
                            .unwrap_or_else(|| panic!("{ops:?}: granted a ticket not queued"));
                        let source = queued[i].1;
                        assert!(
                            queued[..i].iter().all(|(_, s)| *s != source),
                            "{ops:?}: a source served out of its order"
                        );
                        queued.remove(i);
                        granted.push(t);
                    }
                };
                for op in &ops {
                    let before = q.counts();
                    match *op {
                        Op::Enter(s, w) => match q.enter(s, w) {
                            Entry::Run => {
                                assert!(before.free > 0, "{ops:?}: ran with no free slot");
                                running += 1;
                            }
                            Entry::Wait(t) => {
                                assert!(
                                    w && before.free == 0 && before.waiters < caps.waiters,
                                    "{ops:?}: queued wrongly"
                                );
                                issued.push(t);
                                queued.push((t, s));
                            }
                            Entry::FullGlobal => assert_eq!(
                                before.waiters, caps.waiters,
                                "{ops:?}: global refusal under the cap"
                            ),
                            Entry::FullSource => assert_eq!(
                                queued.iter().filter(|(_, x)| *x == s).count(),
                                caps.per_source,
                                "{ops:?}: source refusal under its cap"
                            ),
                            Entry::Busy => assert!(!w && before.free == 0, "{ops:?}: busy wrongly"),
                            Entry::Closed => {}
                        },
                        Op::Release if running > 0 => {
                            running -= 1;
                            let t = q.release();
                            grant(t, &mut queued, &mut granted);
                        }
                        Op::Release => {}
                        Op::Cancel(i) => {
                            if let Some(&t) = issued.get(i) {
                                let was_granted = granted.contains(&t);
                                queued.retain(|(q, _)| *q != t);
                                granted.retain(|g| *g != t);
                                let next = q.cancel(t);
                                assert!(
                                    next.is_none() || was_granted,
                                    "{ops:?}: a cancel passed on a slot it did not hold"
                                );
                                grant(next, &mut queued, &mut granted);
                            }
                        }
                        Op::Take(i) => {
                            if let Some(&t) = issued.get(i) {
                                let turn = q.take(t);
                                let expect = if granted.contains(&t) {
                                    Turn::Run
                                } else if queued.iter().any(|(q, _)| *q == t) {
                                    Turn::Waiting
                                } else {
                                    Turn::Gone
                                };
                                assert_eq!(turn, expect, "{ops:?}");
                                if turn == Turn::Run {
                                    granted.retain(|g| *g != t);
                                    running += 1;
                                }
                            }
                        }
                        Op::Close => {
                            let mut refused = q.close();
                            refused.sort_by_key(|t| t.0);
                            let mut want: Vec<Ticket> = queued.drain(..).map(|(t, _)| t).collect();
                            want.sort_by_key(|t| t.0);
                            assert_eq!(refused, want, "{ops:?}");
                        }
                    }
                    let c = q.counts();
                    assert_eq!(
                        (c.running, c.granted, c.waiters),
                        (running, granted.len(), queued.len()),
                        "{ops:?}: counts differ from the model"
                    );
                    assert_eq!(
                        c.running + c.granted + c.free,
                        caps.slots,
                        "{ops:?}: slots lost or made"
                    );
                    assert!(
                        c.free == 0 || c.waiters == 0,
                        "{ops:?}: a free slot beside a waiter"
                    );
                    assert!(c.waiters <= caps.waiters, "{ops:?}");
                    for s in 0..3 {
                        assert!(
                            queued.iter().filter(|(_, x)| *x == s).count() <= caps.per_source,
                            "{ops:?}: source cap"
                        );
                    }
                }
            }
        }
        assert_eq!(sequences, 3 * 14u64.pow(5));
    }

    /// Many sources each under their own cap: the global cap still holds.
    #[test]
    fn many_sources_stay_under_the_global_cap() {
        let caps = Caps {
            slots: 1,
            waiters: 5,
            per_source: 2,
        };
        let q = Queue::new(caps);
        assert_eq!(q.enter(0u8, true), Entry::Run);
        let entries: Vec<Entry> = (1u8..=10).map(|s| q.enter(s, true)).collect();
        assert_eq!(
            entries
                .iter()
                .filter(|e| matches!(e, Entry::Wait(_)))
                .count(),
            5
        );
        assert_eq!(q.counts().waiters, 5);
        balanced(&q, caps);
    }
}
