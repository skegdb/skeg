// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The server's side of a fold's threads: the CPU its searches take, and
//! the cap `skeg_vector::fold_load` turns it into when a fold's build
//! starts. An explicit `VINDEX.CONSOLIDATE` passes its writes as quiet: an
//! operator asked for the fold, usually right after the load it folds.

use skeg_vector::fold_load::{SearchWindow, threads, within};

static SEARCH_CPU: SearchWindow = SearchWindow::new();

/// Seconds since the process first asked.
fn now_secs() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs()
}

/// The CPU a shard's search walk takes on its thread, added to the window
/// when the walk ends, however it ends. A search does not spread its walk
/// over other threads, so its thread's clock is all of it.
/// Where the thread clock is not supported it reads 0 and nothing is added.
pub(crate) struct SearchCpu(u64);

impl SearchCpu {
    pub(crate) fn start() -> Self {
        Self(skeg_platform::thread_cpu_ns())
    }
}

impl Drop for SearchCpu {
    fn drop(&mut self) {
        let spent = skeg_platform::thread_cpu_ns().saturating_sub(self.0);
        #[cfg(test)]
        SPENT.fetch_add(spent, std::sync::atomic::Ordering::Relaxed);
        SEARCH_CPU.add_at(now_secs(), spent);
    }
}

#[cfg(test)]
static SPENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every nanosecond of search CPU counted since the process started: it only
/// grows, where the window forgets.
#[cfg(test)]
pub(crate) fn search_cpu_spent() -> u64 {
    SPENT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The operator's limit on one fold: `consolidate_threads`, and its even
/// share of `max_threads` between the folds that may run at once, so the
/// first does not leave the others one thread each.
pub(super) fn limit(count: Option<usize>, max: Option<usize>, folds: usize) -> Option<usize> {
    within(count, max.map(|m| (m / folds.max(1)).max(1)))
}

/// The thread cap of a fold of the index in `vdir` starting now, never past
/// the operator's limits.
pub(crate) fn fold_threads(vdir: &std::path::Path, writes_quiet: bool) -> Option<usize> {
    let machine = || {
        (
            std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get),
            SEARCH_CPU.peak_at(now_secs()),
            skeg_vector::serving_threads(),
            super::fold_concurrency(),
            limit(
                skeg_vector::configured_thread_cap(),
                skeg_vector::max_maintenance_threads(),
                super::fold_concurrency(),
            ),
        )
    };
    #[cfg(test)]
    let (cores, peak, serving, folds, limit) = held::held_for(vdir).map_or_else(machine, |h| {
        (h.cores, h.peak_nanos, h.serving, h.folds, h.limit)
    });
    #[cfg(not(test))]
    let (cores, peak, serving, folds, limit) = {
        let _ = vdir;
        machine()
    };
    within(threads(cores, peak, writes_quiet, serving, folds), limit)
}

/// A machine and the busiest second of its window, held for the indexes
/// under a path: the process's searches are every test's in the test
/// binary, and a test's sizes must not hang on the cores of the machine it
/// runs on. A rayon pool takes the threads it is given, cores or not. The
/// writes stay the caller's.
#[cfg(test)]
pub(crate) mod held {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    #[derive(Clone, Copy)]
    pub(crate) struct Load {
        pub(crate) cores: usize,
        pub(crate) serving: Option<usize>,
        pub(crate) folds: usize,
        pub(crate) peak_nanos: u64,
        /// The operator's limit on one fold.
        pub(crate) limit: Option<usize>,
    }

    static HELD: Mutex<Vec<(u64, PathBuf, Load)>> = Mutex::new(Vec::new());
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Folds under `prefix` see `load` until the guard is dropped.
    pub(crate) fn hold(prefix: &Path, load: Load) -> Held {
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        HELD.lock().unwrap().push((id, prefix.to_path_buf(), load));
        Held(id)
    }

    pub(crate) struct Held(u64);

    impl Drop for Held {
        fn drop(&mut self) {
            HELD.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|(id, ..)| *id != self.0);
        }
    }

    pub(super) fn held_for(path: &Path) -> Option<Load> {
        HELD.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|(_, p, _)| path.starts_with(p))
            .map(|(_, _, n)| *n)
    }
}
