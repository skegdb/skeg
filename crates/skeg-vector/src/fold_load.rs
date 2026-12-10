// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! How many threads a fold's graph build takes, from the searches and writes
//! it competes with when it starts.
//!
//! The build runs on a rayon pool fixed for its whole duration. Its size is
//! what the searches leave:
//!
//! | at the fold's start                   | threads                                         |
//! |---------------------------------------|-------------------------------------------------|
//! | writes not quiet                      | the serving cap                                 |
//! | no search CPU in the window           | every core                                      |
//! | searches took `c` cores at their peak | the other cores over the folds that may run at once, never fewer than the serving cap |
//!
//! The searches are their CPU time, counted per second over the last
//! [`WINDOW_SECS`] seconds; the load is the busiest of those seconds, so it
//! rises with the first busy second and falls only once that second has left
//! the window: folds that start close together see the same load. The caller
//! counts the CPU and says whether its writes are quiet.
//!
//! Under searches the folds that may run at once
//! (`maintenance.fold_concurrency`) take together no more than the cores the
//! searches leave. With no search each takes every core: there is nothing
//! for them to crowd.

/// Seconds of search CPU a load is judged on.
pub const WINDOW_SECS: u64 = 10;

const NANOS_PER_SEC: u64 = 1_000_000_000;

/// The cores a second of `peak_nanos` search CPU took, rounded up.
pub fn search_cores(peak_nanos: u64) -> usize {
    let cores = peak_nanos / NANOS_PER_SEC + u64::from(peak_nanos % NANOS_PER_SEC != 0);
    usize::try_from(cores).unwrap_or(usize::MAX)
}

/// The thread cap of a fold on `avail` cores whose window's busiest second
/// held `peak_nanos` of search CPU, `serving` being the cap a serving fold
/// takes and `folds` how many may run at once; `None` is every core. A cap
/// is at least one thread and fewer than the cores: rayon reads a pool of
/// zero as every core.
pub fn threads(
    avail: usize,
    peak_nanos: u64,
    writes_quiet: bool,
    serving: Option<usize>,
    folds: usize,
) -> Option<usize> {
    // What a busy fold takes; no serving cap is every core.
    let busy = serving.unwrap_or(avail).max(1);
    let n = if !writes_quiet {
        busy
    } else if peak_nanos == 0 {
        avail
    } else {
        (avail.saturating_sub(search_cores(peak_nanos)) / folds.max(1)).max(busy)
    };
    (n < avail).then_some(n)
}

/// A fold's thread cap `threads` ([`threads`]; `None` is every core) held
/// to the operator's `limit`, if one is set.
pub fn within(threads: Option<usize>, limit: Option<usize>) -> Option<usize> {
    match (threads, limit) {
        (Some(t), Some(l)) => Some(t.min(l)),
        (None, l) => l,
        (t, None) => t,
    }
}

#[cfg(shuttle)]
use shuttle::sync::atomic::AtomicU64;
#[cfg(not(shuttle))]
use std::sync::atomic::AtomicU64;

const SLOTS: usize = WINDOW_SECS as usize;
const NEVER: u64 = u64::MAX;

/// Search CPU per second over the last [`WINDOW_SECS`] seconds, one slot
/// per second, a slot reused when its second has left the window.
///
/// Lossy at a second's boundary, by one add at most: CPU added between
/// another thread's claim of the slot and its reset is lost, and an add for
/// the old second that read the slot before the claim lands in the new one.
/// A load judged on the busiest of ten seconds does not move for that.
pub struct SearchWindow {
    nanos: [AtomicU64; SLOTS],
    seconds: [AtomicU64; SLOTS],
}

impl Default for SearchWindow {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchWindow {
    #[cfg(not(shuttle))]
    pub const fn new() -> Self {
        Self {
            nanos: [const { AtomicU64::new(0) }; SLOTS],
            seconds: [const { AtomicU64::new(NEVER) }; SLOTS],
        }
    }

    /// Shuttle's atomics have no const constructor.
    #[cfg(shuttle)]
    pub fn new() -> Self {
        Self {
            nanos: std::array::from_fn(|_| AtomicU64::new(0)),
            seconds: std::array::from_fn(|_| AtomicU64::new(NEVER)),
        }
    }

    /// `nanos` of search CPU spent at second `now`. The slot is claimed
    /// only from an older second; an add for a second older than the slot's
    /// is dropped, since its second has left the window.
    pub fn add_at(&self, now: u64, nanos: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let i = (now % WINDOW_SECS) as usize;
        let mut held = self.seconds[i].load(Relaxed);
        while held != now {
            if held != NEVER && held > now {
                return;
            }
            match self.seconds[i].compare_exchange_weak(held, now, Relaxed, Relaxed) {
                Ok(_) => {
                    self.nanos[i].store(0, Relaxed);
                    break;
                }
                Err(seen) => held = seen,
            }
        }
        let _ = self.nanos[i].fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_add(nanos)));
    }

    /// The busiest second of the window that ends at second `now`.
    pub fn peak_at(&self, now: u64) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        (0..SLOTS)
            .filter(|&i| {
                let s = self.seconds[i].load(Relaxed);
                s != NEVER && s <= now && now - s < WINDOW_SECS
            })
            .map(|i| self.nanos[i].load(Relaxed))
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = NANOS_PER_SEC;

    #[test]
    fn the_window_keeps_its_busiest_second_and_forgets_older_ones() {
        let w = SearchWindow::new();
        assert_eq!(w.peak_at(0), 0, "nothing spent is no load");
        w.add_at(100, S);
        w.add_at(100, S);
        w.add_at(105, S / 2);
        assert_eq!(w.peak_at(105), 2 * S, "second 100 holds two cores' worth");
        assert_eq!(
            w.peak_at(109),
            2 * S,
            "second 100 is the window's first at 109"
        );
        assert_eq!(w.peak_at(110), S / 2, "second 100 left the window at 110");
        assert_eq!(w.peak_at(115), 0);
        // Second 110 reuses 100's slot: the old CPU is not carried.
        w.add_at(110, S / 4);
        assert_eq!(w.peak_at(110), S / 2);
        // A window ending before a spent second does not see it.
        assert_eq!(w.peak_at(104), 0);
        // A late add for a second whose slot a newer second holds is
        // dropped: it neither wipes the newer second nor takes the slot back.
        w.add_at(300, S);
        w.add_at(290, 5 * S);
        assert_eq!(w.peak_at(300), S, "the late add left second 300 as it was");
        assert_eq!(w.peak_at(299), 0, "second 290 never took the slot back");
        // CPU past u64 saturates the second, never wraps it to idle.
        w.add_at(401, u64::MAX);
        w.add_at(401, S);
        assert_eq!(w.peak_at(401), u64::MAX);
    }

    #[test]
    fn search_cores_round_up() {
        assert_eq!(search_cores(0), 0);
        assert_eq!(search_cores(1), 1);
        assert_eq!(search_cores(S), 1);
        assert_eq!(search_cores(S + 1), 2);
        assert_eq!(search_cores(u64::MAX), (u64::MAX / S + 1) as usize);
    }

    /// Every row of the table, at its boundaries.
    #[test]
    fn a_fold_takes_what_the_searches_leave() {
        // No search: every core.
        assert_eq!(threads(10, 0, true, Some(2), 2), None);
        // What searches leave, split between the folds, rounded down.
        assert_eq!(threads(10, S, true, Some(2), 1), Some(9));
        assert_eq!(threads(10, S, true, Some(2), 3), Some(3));
        assert_eq!(threads(10, S, true, Some(2), 0), Some(9), "no folds is one");
        assert_eq!(threads(10, S, true, Some(2), usize::MAX), Some(2));
        // Two folds: half of what one core of searches leaves.
        assert_eq!(threads(10, 1, true, Some(2), 2), Some(4));
        assert_eq!(threads(10, S, true, Some(2), 2), Some(4));
        assert_eq!(threads(11, S, true, Some(2), 2), Some(5));
        // Three cores of searches.
        assert_eq!(threads(10, 3 * S, true, Some(2), 2), Some(3));
        // Searches past what is left: the serving cap, never fewer.
        assert_eq!(threads(10, 5 * S, true, Some(2), 2), Some(2));
        assert_eq!(threads(10, 7 * S, true, Some(2), 2), Some(2));
        assert_eq!(threads(10, u64::MAX, true, Some(2), 2), Some(2));
        // Writes not quiet: the serving cap, searches or not.
        assert_eq!(threads(10, 0, false, Some(2), 2), Some(2));
        assert_eq!(threads(10, 3 * S, false, Some(2), 2), Some(2));
        // A serving cap of every core holds every core under any load: on a
        // machine too small to cap a serving fold, none is capped.
        assert_eq!(threads(10, 3 * S, true, None, 2), None);
        assert_eq!(threads(2, 0, false, None, 2), None);
        // One core: a cap cannot leave what is not there.
        assert_eq!(threads(1, S, true, None, 2), None);
        assert_eq!(
            threads(1, S, true, Some(5), 2),
            None,
            "a cap past the cores is no cap, never more threads than cores"
        );
    }
}

#[cfg(test)]
mod limit_tests {
    use super::within;

    /// An operator's thread count caps every fold, sized by its searches or
    /// not; with none set, the size stands.
    #[test]
    fn an_operator_s_count_caps_the_fold() {
        assert_eq!(within(Some(7), Some(2)), Some(2));
        assert_eq!(
            within(None, Some(2)),
            Some(2),
            "every core is past any count"
        );
        assert_eq!(within(Some(2), Some(7)), Some(2));
        assert_eq!(within(Some(3), Some(3)), Some(3));
        assert_eq!(within(Some(7), None), Some(7));
        assert_eq!(within(None, None), None);
    }
}

/// The table over every input a machine can give, where the tests above take
/// its rows: up to 1024 cores, and a busiest second of up to what they can
/// spend in it. Past that the cap is already the serving one, and the tests
/// take the saturation.
#[cfg(kani)]
mod proofs {
    use super::*;

    const MAX_CORES: usize = 1024;

    fn cores() -> usize {
        let avail: usize = kani::any();
        kani::assume((1..=MAX_CORES).contains(&avail));
        avail
    }

    fn peak() -> u64 {
        let p: u64 = kani::any();
        kani::assume(p <= MAX_CORES as u64 * NANOS_PER_SEC);
        p
    }

    /// A cap is one thread at least and fewer than the cores, whatever the
    /// searches, the writes and the serving cap: rayon reads a pool of zero
    /// as every core.
    #[kani::proof]
    fn a_fold_cap_is_one_thread_at_least_and_fewer_than_the_cores() {
        let avail = cores();
        if let Some(n) = threads(avail, peak(), kani::any(), kani::any(), kani::any()) {
            assert!(n >= 1 && n < avail);
        }
    }

    /// More search CPU or more folds never give a fold more threads, and
    /// writes not quiet never more than quiet ones.
    #[kani::proof]
    fn more_load_never_takes_more_threads() {
        let avail = cores();
        let serving: Option<usize> = kani::any();
        let (a, b) = (peak(), peak());
        kani::assume(a <= b);
        let quiet: bool = kani::any();
        let (f, g): (usize, usize) = (kani::any(), kani::any());
        kani::assume(f <= g);
        let take =
            |peak, quiet, folds| threads(avail, peak, quiet, serving, folds).unwrap_or(avail);
        assert!(take(b, quiet, f) <= take(a, quiet, f));
        assert!(take(a, false, f) <= take(a, true, f));
        assert!(take(a, quiet, g) <= take(a, quiet, f));
    }

    /// No search and quiet writes leave a fold every core.
    #[kani::proof]
    fn no_load_is_every_core() {
        assert_eq!(threads(cores(), 0, true, kani::any(), kani::any()), None);
    }

    /// CPU spent at `t` is the window's peak at `now` exactly while `now` is
    /// less than WINDOW_SECS past it.
    #[kani::proof]
    #[kani::unwind(11)]
    fn spent_cpu_stays_in_the_window_for_its_seconds() {
        let w = SearchWindow::new();
        let (t, now, spent): (u64, u64, u64) = (kani::any(), kani::any(), kani::any());
        kani::assume(t != NEVER && now != NEVER);
        w.add_at(t, spent);
        let inside = t <= now && now - t < WINDOW_SECS;
        assert_eq!(w.peak_at(now), if inside { spent } else { 0 });
    }
}
