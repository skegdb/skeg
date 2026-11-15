// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! One budget for every query cache in the process.
//!
//! A cache reserves its bytes here before it allocates them and holds the
//! [`Credit`] for as long as the bytes exist; dropping the credit returns
//! them. A reservation that does not fit is refused, and the caller goes on
//! without caching: what a query returns never depends on the outcome.
//!
//! The unit is bytes asked of the allocator for structures the caches own,
//! not resident memory: size classes and fragmentation are not counted.

#[cfg(loom)]
use loom::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
#[cfg(not(loom))]
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// The budget when nobody configured one.
pub const DEFAULT_QUERY_CACHE_BYTES: u64 = 64 << 20;

/// The shared budget: a limit and the bytes reserved against it.
#[derive(Debug)]
pub struct QueryCacheGovernor {
    limit: u64,
    used: AtomicU64,
    skipped_tables: AtomicU64,
    skipped_rows: AtomicU64,
    overwrites: AtomicU64,
}

/// Bytes reserved from a governor, returned when this is dropped.
#[derive(Debug)]
pub struct Credit {
    governor: Arc<QueryCacheGovernor>,
    bytes: u64,
    #[cfg(all(any(test, feature = "failpoints"), not(loom)))]
    id: u64,
}

impl Drop for Credit {
    fn drop(&mut self) {
        #[cfg(all(any(test, feature = "failpoints"), not(loom)))]
        if let Some(mut log) = probe::logging(&self.governor) {
            let before = self.governor.used.fetch_sub(self.bytes, Ordering::AcqRel);
            log.push(probe::Event::Release {
                credit: self.id,
                bytes: self.bytes,
                used: before - self.bytes,
            });
            return;
        }
        // Only reserved bytes are ever returned, so this cannot underflow.
        self.governor.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// What a governor reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryCacheStats {
    pub limit: u64,
    pub used: u64,
    pub skipped_tables: u64,
    pub skipped_rows: u64,
    pub overwrites: u64,
}

impl QueryCacheGovernor {
    #[must_use]
    pub fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self {
            limit,
            used: AtomicU64::new(0),
            skipped_tables: AtomicU64::new(0),
            skipped_rows: AtomicU64::new(0),
            overwrites: AtomicU64::new(0),
        })
    }

    /// `bytes` more from `governor`, if they fit under its limit with
    /// everything already reserved; `None` otherwise, and nothing is
    /// reserved. An associated function, as `Arc::clone` is: the credit keeps
    /// the `Arc`, and Loom's `Arc` is not a method receiver.
    pub fn try_reserve(governor: &Arc<Self>, bytes: u64) -> Option<Credit> {
        #[cfg(all(any(test, feature = "failpoints"), not(loom)))]
        if let Some(mut log) = probe::logging(governor) {
            let this = &**governor;
            let used = this.used.load(Ordering::Acquire);
            let next = used.checked_add(bytes).filter(|&n| n <= this.limit);
            let id = probe::next_id();
            log.push(probe::Event::Reserve {
                credit: id,
                bytes,
                used: next.unwrap_or(used),
                granted: next.is_some(),
            });
            // The log's lock orders every reservation and release of this
            // governor while it is armed.
            this.used.store(next?, Ordering::Release);
            return Some(Credit {
                governor: Arc::clone(governor),
                bytes,
                id,
            });
        }
        let this = &**governor;
        let mut used = this.used.load(Ordering::Acquire);
        loop {
            let next = used.checked_add(bytes).filter(|&n| n <= this.limit)?;
            match this
                .used
                .compare_exchange_weak(used, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    return Some(Credit {
                        governor: Arc::clone(governor),
                        bytes,
                        #[cfg(all(any(test, feature = "failpoints"), not(loom)))]
                        id: probe::next_id(),
                    });
                }
                Err(now) => used = now,
            }
        }
    }

    pub(crate) fn skipped_table(&self) {
        self.skipped_tables.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn skipped_row(&self) {
        self.skipped_rows.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn overwrite(&self) {
        self.overwrites.fetch_add(1, Ordering::Relaxed);
    }

    #[must_use]
    pub fn stats(&self) -> QueryCacheStats {
        QueryCacheStats {
            limit: self.limit,
            used: self.used.load(Ordering::Acquire),
            skipped_tables: self.skipped_tables.load(Ordering::Relaxed),
            skipped_rows: self.skipped_rows.load(Ordering::Relaxed),
            overwrites: self.overwrites.load(Ordering::Relaxed),
        }
    }
}

impl Credit {
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[cfg(not(loom))]
static PROCESS: std::sync::OnceLock<Arc<QueryCacheGovernor>> = std::sync::OnceLock::new();

/// Set the process budget. Once, before any index opens: a cache already
/// open holds credit from the budget it found.
///
/// # Errors
///
/// The budget already in force, when one was set or used before.
#[cfg(not(loom))]
pub fn install_query_cache_budget(limit: u64) -> Result<(), u64> {
    PROCESS
        .set(QueryCacheGovernor::new(limit))
        .map_err(|_| process_query_cache().limit)
}

/// The process budget: the installed one, or [`DEFAULT_QUERY_CACHE_BYTES`].
#[cfg(not(loom))]
#[must_use]
pub fn process_query_cache() -> &'static Arc<QueryCacheGovernor> {
    PROCESS.get_or_init(|| QueryCacheGovernor::new(DEFAULT_QUERY_CACHE_BYTES))
}

/// Every reservation and release on the process governor, in the order the
/// governor saw them, with what each credit is for: the tests that attribute
/// the process's query-cache credit read it. Armed while the process is
/// quiet; then every reservation and release of the process governor takes
/// the log's lock.
#[cfg(all(any(test, feature = "failpoints"), not(loom)))]
pub mod probe {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard};

    use super::QueryCacheGovernor;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Event {
        /// `used` is the governor's total after it, or unchanged if refused.
        Reserve {
            credit: u64,
            bytes: u64,
            used: u64,
            granted: bool,
        },
        Release {
            credit: u64,
            bytes: u64,
            used: u64,
        },
        /// What a granted credit is for.
        Label {
            credit: u64,
            what: String,
        },
        /// A point in the caller's run, with the governor's total then.
        Mark {
            what: String,
            used: u64,
        },
    }

    static ARMED: AtomicBool = AtomicBool::new(false);
    static NEXT: AtomicU64 = AtomicU64::new(1);
    static LOG: Mutex<Vec<Event>> = Mutex::new(Vec::new());

    pub(super) fn next_id() -> u64 {
        NEXT.fetch_add(1, Ordering::Relaxed)
    }

    fn lock() -> MutexGuard<'static, Vec<Event>> {
        LOG.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The log, when it is armed and `governor` is the process's.
    pub(super) fn logging(
        governor: &Arc<QueryCacheGovernor>,
    ) -> Option<MutexGuard<'static, Vec<Event>>> {
        if !ARMED.load(Ordering::Acquire) || !Arc::ptr_eq(governor, super::process_query_cache()) {
            return None;
        }
        Some(lock())
    }

    /// Start logging, the log empty.
    pub fn arm() {
        lock().clear();
        ARMED.store(true, Ordering::Release);
    }

    /// Stop logging and take the log.
    pub fn take() -> Vec<Event> {
        ARMED.store(false, Ordering::Release);
        std::mem::take(&mut *lock())
    }

    pub fn label(credit: &super::Credit, what: impl Into<String>) {
        if ARMED.load(Ordering::Acquire) {
            lock().push(Event::Label {
                credit: credit.id,
                what: what.into(),
            });
        }
    }

    pub fn id(credit: &super::Credit) -> u64 {
        credit.id
    }

    pub fn mark(what: impl Into<String>) {
        if ARMED.load(Ordering::Acquire) {
            let mut log = lock();
            let used = super::process_query_cache().stats().used;
            log.push(Event::Mark {
                what: what.into(),
                used,
            });
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn credit_fits_the_limit_exactly_and_returns_on_drop() {
        let g = QueryCacheGovernor::new(100);
        let a = QueryCacheGovernor::try_reserve(&g, 60).expect("fits");
        assert!(
            QueryCacheGovernor::try_reserve(&g, 41).is_none(),
            "one byte over"
        );
        let b = QueryCacheGovernor::try_reserve(&g, 40).expect("exactly the rest");
        assert_eq!(g.stats().used, 100);
        drop(a);
        assert_eq!(g.stats().used, 40);
        drop(b);
        assert_eq!(g.stats().used, 0);
    }

    #[test]
    fn zero_budget_admits_nothing_but_empty_credit() {
        let g = QueryCacheGovernor::new(0);
        assert!(QueryCacheGovernor::try_reserve(&g, 1).is_none());
        assert!(QueryCacheGovernor::try_reserve(&g, 0).is_some());
    }

    #[test]
    fn a_reservation_past_u64_is_refused_not_wrapped() {
        let g = QueryCacheGovernor::new(u64::MAX);
        let _a = QueryCacheGovernor::try_reserve(&g, u64::MAX - 1).expect("fits");
        assert!(QueryCacheGovernor::try_reserve(&g, 2).is_none());
        assert_eq!(g.stats().used, u64::MAX - 1);
    }
}
