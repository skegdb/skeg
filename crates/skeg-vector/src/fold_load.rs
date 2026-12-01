// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The CPU searches spent over the last [`WINDOW_SECS`] seconds, and the
//! cores the busiest of those seconds took.

/// Seconds of search CPU a load is judged on.
pub const WINDOW_SECS: u64 = 10;

const NANOS_PER_SEC: u64 = 1_000_000_000;

/// The cores a second of `peak_nanos` search CPU took, rounded up.
pub fn search_cores(peak_nanos: u64) -> usize {
    let cores = peak_nanos / NANOS_PER_SEC + u64::from(peak_nanos % NANOS_PER_SEC != 0);
    usize::try_from(cores).unwrap_or(usize::MAX)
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
}
