// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The server's side of a fold's threads: the CPU its searches take,
//! counted into the window `skeg_vector::fold_load` reads.

use skeg_vector::fold_load::SearchWindow;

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
