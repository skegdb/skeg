// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! First come, first served in front of an index's `RwLock`, for every way
//! of taking it: blocking or asynchronous, read or write.
//!
//! A newcomer takes the lock at once only when nobody waits. Otherwise it
//! queues, and only the queue's head tries the lock: no later arrival, of
//! either kind, overtakes a waiter. Readers in a row still share: the head
//! reader enters while others hold the read lock, leaves the queue, and the
//! next head tries at once. A waiter waits for the ones ahead of it to enter
//! and for the holders it conflicts with to release; it assumes every
//! holder releases and every asynchronous waiter's task is polled when
//! woken (a head that is not polled holds the queue behind it).
//!
//! The lock itself is not here: callers pass the attempt (`try_read` or
//! `try_write`) and call [`Queue::released`] after each release. The module
//! builds under `--cfg loom` with Loom's mutex and condvar.

use std::collections::VecDeque;

#[cfg(loom)]
use loom::sync::{Condvar, Mutex, MutexGuard};
#[cfg(not(loom))]
use std::sync::{Condvar, Mutex, MutexGuard};

pub(super) struct Queue {
    state: Mutex<State>,
    /// Where blocking waiters sleep; notified under `state`'s mutex.
    turn: Condvar,
    /// Where asynchronous waiters wait: posted wherever `turn` is.
    #[cfg(not(loom))]
    changed: tokio::sync::Notify,
}

#[derive(Default)]
struct State {
    next: u64,
    waiting: VecDeque<u64>,
}

/// A waiter's place: none until its first try fails, then a ticket in the
/// queue, given up on drop if it never entered.
pub(super) struct Place<'a> {
    queue: &'a Queue,
    ticket: Option<u64>,
}

impl Queue {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(State::default()),
            turn: Condvar::new(),
            #[cfg(not(loom))]
            changed: tokio::sync::Notify::new(),
        }
    }

    pub(super) fn place(&self) -> Place<'_> {
        Place {
            queue: self,
            ticket: None,
        }
    }

    /// `attempt` in this thread's turn, sleeping until it succeeds.
    pub(super) fn blocking<T>(&self, attempt: impl Fn() -> Option<T>) -> T {
        let mut place = self.place();
        let mut state = self.lock();
        loop {
            if let Some(entered) = place.enter(&mut state, &attempt) {
                return entered;
            }
            state = self.turn.wait(state).expect("lock queue mutex poisoned");
        }
    }

    /// The lock was released: the head tries again.
    pub(super) fn released(&self) {
        let _state = self.lock();
        self.wake();
    }

    /// Posted on every change an asynchronous waiter waits for, with
    /// `notify_waiters`: it reaches the `Notified`s created before the post.
    /// Create it before trying, so a change between the try and the wait is
    /// not lost.
    #[cfg(not(loom))]
    pub(super) fn changed(&self) -> tokio::sync::futures::Notified<'_> {
        self.changed.notified()
    }

    /// Waiters queued now.
    #[cfg(any(test, loom))]
    pub(super) fn waiting(&self) -> usize {
        self.lock().waiting.len()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("lock queue mutex poisoned")
    }

    /// Called with `state` held.
    fn wake(&self) {
        self.turn.notify_all();
        #[cfg(not(loom))]
        self.changed.notify_waiters();
    }
}

impl Place<'_> {
    /// One try in turn: the lock's guard if this waiter entered, `None` if
    /// it is (now) queued behind others or the lock is held against it.
    pub(super) fn try_enter<T>(&mut self, attempt: impl Fn() -> Option<T>) -> Option<T> {
        let mut state = self.queue.lock();
        self.enter(&mut state, &attempt)
    }

    fn enter<T>(&mut self, state: &mut State, attempt: &impl Fn() -> Option<T>) -> Option<T> {
        match self.ticket {
            None if state.waiting.is_empty() => {
                if let Some(entered) = attempt() {
                    return Some(entered);
                }
            }
            Some(ticket) if state.waiting.front() == Some(&ticket) => {
                let entered = attempt()?;
                state.waiting.pop_front();
                self.ticket = None;
                // The next head may enter now: a reader behind a reader.
                self.queue.wake();
                return Some(entered);
            }
            Some(_) => return None,
            None => {}
        }
        let ticket = state.next;
        state.next += 1;
        state.waiting.push_back(ticket);
        self.ticket = Some(ticket);
        None
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        let Some(ticket) = self.ticket.take() else {
            return;
        };
        let mut state = self.queue.lock();
        if let Some(at) = state.waiting.iter().position(|t| *t == ticket) {
            state.waiting.remove(at);
        }
        // A waiter behind it may now be the head.
        self.queue.wake();
    }
}
