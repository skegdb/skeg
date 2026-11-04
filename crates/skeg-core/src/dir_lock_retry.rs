// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Waiting for a directory lock that is on its way out.
//!
//! A rotation's blocking preparation holds the store's directory and outlives
//! the store that started it, so a close followed at once by an open can meet
//! a lock about to be released. This waits for that - and no more than that.
//!
//! It is a retry policy on a lock, not a diagnosis: it cannot tell a
//! preparation that is about to finish from a store genuinely open elsewhere,
//! and it does not try. What it promises is narrow and testable: the first
//! attempt is immediate, every later attempt happens before the deadline, and
//! anything that is not contention comes back at once.

use std::future::Future;
use std::io;
use std::time::{Duration, Instant};

/// Take the lock, waiting until `wait` has passed.
///
/// `acquire` is tried immediately; on contention it is retried every `poll`
/// until the deadline, and the last contention error is what comes back.
///
/// # Errors
///
/// The last `WouldBlock` if the deadline passes, or the first error that is
/// not contention, unretried.
pub(crate) async fn acquire_before<T, A, S, F, C>(
    mut acquire: A,
    mut sleep: S,
    now: C,
    wait: Duration,
    poll: Duration,
) -> io::Result<T>
where
    A: FnMut() -> io::Result<T>,
    S: FnMut(Duration) -> F,
    F: Future<Output = ()>,
    C: Fn() -> Instant,
{
    let deadline = now() + wait;
    loop {
        match acquire() {
            Ok(taken) => return Ok(taken),
            // Not contention: waiting cannot fix it, and retrying would only
            // delay the report.
            Err(why) if why.kind() != io::ErrorKind::WouldBlock => return Err(why),
            Err(contended) => {
                let remaining = deadline.saturating_duration_since(now());
                if remaining.is_zero() {
                    return Err(contended);
                }
                sleep(poll.min(remaining)).await;
                // Checked again here, after the wait and BEFORE the next
                // attempt: a late wake-up must not buy another try. The clock
                // decides, not the number of naps asked for.
                if now() >= deadline {
                    return Err(contended);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn contended() -> io::Error {
        io::Error::new(io::ErrorKind::WouldBlock, "held")
    }

    /// A clock the test moves, and a sleep that moves it.
    struct Fake {
        now: Cell<Instant>,
        slept: Cell<u32>,
        attempts: Cell<u32>,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                now: Cell::new(Instant::now()),
                slept: Cell::new(0),
                attempts: Cell::new(0),
            }
        }
    }

    #[tokio::test]
    async fn a_lock_released_before_the_deadline_is_taken() {
        let fake = Fake::new();
        let taken = acquire_before(
            || {
                let attempt = fake.attempts.get();
                fake.attempts.set(attempt + 1);
                if attempt == 0 {
                    Err(contended())
                } else {
                    Ok(())
                }
            },
            |by| {
                fake.slept.set(fake.slept.get() + 1);
                fake.now.set(fake.now.get() + by);
                std::future::ready(())
            },
            || fake.now.get(),
            Duration::from_millis(500),
            Duration::from_millis(2),
        )
        .await;
        assert!(taken.is_ok());
        assert_eq!(fake.attempts.get(), 2, "one contended try, then the lock");
        assert_eq!(fake.slept.get(), 1);
    }

    /// A wake-up that arrives after the deadline does not buy another try.
    /// Summing the naps it asked for, instead of reading the clock, would take
    /// 250 of them however long each one really lasted.
    #[tokio::test]
    async fn a_late_wake_up_does_not_buy_another_attempt() {
        let fake = Fake::new();
        let refused = acquire_before(
            || {
                fake.attempts.set(fake.attempts.get() + 1);
                Err::<(), _>(contended())
            },
            |_| {
                fake.slept.set(fake.slept.get() + 1);
                // The executor was busy: this nap lasted a whole second.
                fake.now.set(fake.now.get() + Duration::from_secs(1));
                std::future::ready(())
            },
            || fake.now.get(),
            Duration::from_millis(500),
            Duration::from_millis(2),
        )
        .await;
        assert_eq!(
            refused.unwrap_err().kind(),
            io::ErrorKind::WouldBlock,
            "the last contention is what comes back"
        );
        assert_eq!(
            fake.attempts.get(),
            1,
            "it tried again after its deadline had passed"
        );
        assert_eq!(fake.slept.get(), 1);
    }

    /// Anything that is not contention is returned without waiting at all.
    #[tokio::test]
    async fn a_failure_that_is_not_contention_is_returned_at_once() {
        let fake = Fake::new();
        let refused = acquire_before(
            || {
                fake.attempts.set(fake.attempts.get() + 1);
                Err::<(), _>(io::Error::from(io::ErrorKind::PermissionDenied))
            },
            |_| {
                fake.slept.set(fake.slept.get() + 1);
                std::future::ready(())
            },
            || fake.now.get(),
            Duration::from_millis(500),
            Duration::from_millis(2),
        )
        .await;
        assert_eq!(refused.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fake.attempts.get(), 1);
        assert_eq!(
            fake.slept.get(),
            0,
            "it waited on something waiting cannot fix"
        );
    }
}
