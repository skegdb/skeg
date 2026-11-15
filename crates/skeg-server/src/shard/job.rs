// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A placement job's one decision between being cancelled and publishing.
//! Pure, apart from the job it decides for: both requests take the same
//! lock, so exactly one wins and the loser sees the winner.
//!
//! Cancelling before the decision forbids every effect after it; publishing
//! first obliges the job to finish its commit or report its failure, and a
//! later cancel changes nothing - it does not undo what was published.

#[cfg(loom)]
use loom::sync::Mutex;
#[cfg(not(loom))]
use std::sync::Mutex;

/// Where a job's decision stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Nothing decided: the job may still publish, or be cancelled.
    Pending,
    /// Cancelled first: the job publishes nothing.
    CancelWon,
    /// Publication claimed first: the job commits, whatever comes after.
    PublishWon,
}

/// The decision of one job.
#[derive(Debug)]
pub(crate) struct Arbiter {
    state: Mutex<Decision>,
}

impl Arbiter {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(Decision::Pending),
        }
    }

    /// Ask to cancel. Wins if nothing is decided yet; answers the decision
    /// that stands either way.
    pub(crate) fn cancel(&self) -> Decision {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *state == Decision::Pending {
            *state = Decision::CancelWon;
        }
        *state
    }

    /// Claim the right to publish: true only if nothing was decided before.
    pub(crate) fn claim_publish(&self) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *state == Decision::Pending {
            *state = Decision::PublishWon;
            return true;
        }
        false
    }

    #[cfg(any(test, loom))]
    pub(crate) fn decision(&self) -> Decision {
        *self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn the_first_request_decides_and_the_second_sees_it() {
        let a = Arbiter::new();
        assert_eq!(a.decision(), Decision::Pending);
        assert_eq!(a.cancel(), Decision::CancelWon);
        assert!(!a.claim_publish(), "a cancelled job claimed publication");
        assert_eq!(a.decision(), Decision::CancelWon);

        let b = Arbiter::new();
        assert!(b.claim_publish());
        assert_eq!(
            b.cancel(),
            Decision::PublishWon,
            "a cancel after publication changed it"
        );
        assert!(!b.claim_publish(), "publication claimed twice");
        assert_eq!(b.decision(), Decision::PublishWon);
    }
}
