//! A conversion's phases, measured at their edges and nowhere else: when
//! `SKEG_CONVERT_TRACE` is set, each phase leaves one line on stderr as it
//! ends,
//!
//! ```text
//! convert-phase name=<phase> start_ms=<unix ms> end_ms=<unix ms> ms=<took>
//!     reserved=<credit held at the end> peak=<most held in the phase>
//!     outcome=<ok|error|refused> [<counter>=<value> ...]
//! ```
//!
//! and a refusal of the budget leaves one `convert-refused` line with its
//! numbers. Wall-clock milliseconds, so a sampler outside the process (RSS,
//! footprint, a cgroup's memory) can put its samples in the phase they fell
//! in instead of guessing phases from the samples. Counters are totals a
//! phase adds up as it goes - rows, bytes, jobs - never a record per row.
//!
//! Phases nest: the peak of an inner phase is its own window, and the outer
//! one reports the most held across all of it. Under `cargo test` a line also
//! carries `heap_peak=`, the most the process's heap grew past what was live
//! when the phase began, in the same nested windows.

use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::memory::MemoryGovernor;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SKEG_CONVERT_TRACE").is_some_and(|v| !v.is_empty() && v != "0"))
}

fn unix_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis())
}

/// One phase, open until dropped.
pub(crate) struct Phase<'a> {
    name: &'static str,
    governor: Option<&'a MemoryGovernor>,
    start_ms: u128,
    started: Instant,
    /// The peak of the enclosing window when this one began, restored into
    /// the governor at the end so an outer phase still sees it.
    outer_peak: u64,
    counters: Vec<(&'static str, u64)>,
    outcome: &'static str,
    /// What was live when the phase began, and the enclosing window's heap
    /// peak then.
    #[cfg(test)]
    heap: (isize, isize),
    /// Whether this phase opened the per-site heap trace.
    #[cfg(test)]
    sites: bool,
}

/// The phase whose heap is traced by site, named in `SKEG_SITE_TRACE`:
/// diagnosis only.
#[cfg(test)]
fn traced(name: &str) -> bool {
    on() && std::env::var("SKEG_SITE_TRACE").is_ok_and(|v| v == name)
}

/// Open a phase, with the run's authority when it has one.
pub(crate) fn phase<'a>(name: &'static str, governor: Option<&'a MemoryGovernor>) -> Phase<'a> {
    let outer_peak = governor.map_or(0, MemoryGovernor::peak_reserved_bytes);
    if on() {
        if let Some(g) = governor {
            g.reset_peak();
        }
    }
    #[cfg(test)]
    let heap = {
        use crate::counting_allocator::{process_live_bytes, process_peak_bytes, process_reset_peak};
        let outer = process_peak_bytes();
        if on() {
            process_reset_peak();
        }
        (process_live_bytes(), outer)
    };
    #[cfg(test)]
    let sites = traced(name);
    #[cfg(test)]
    if sites {
        crate::counting_allocator::site_trace::open();
    }
    Phase {
        name,
        governor,
        start_ms: unix_ms(),
        started: Instant::now(),
        outer_peak,
        counters: Vec::new(),
        outcome: "error",
        #[cfg(test)]
        heap,
        #[cfg(test)]
        sites,
    }
}

impl Phase<'_> {
    /// Add `by` to a counter of this phase.
    pub(crate) fn add(&mut self, counter: &'static str, by: u64) {
        if !on() {
            return;
        }
        match self.counters.iter_mut().find(|(c, _)| *c == counter) {
            Some((_, v)) => *v = v.saturating_add(by),
            None => self.counters.push((counter, by)),
        }
    }

    /// The phase ended as it should; without this it reports `error`.
    pub(crate) fn ok(&mut self) {
        self.outcome = "ok";
    }

    pub(crate) fn refused(&mut self) {
        self.outcome = "refused";
    }
}

impl Drop for Phase<'_> {
    fn drop(&mut self) {
        if !on() {
            return;
        }
        let (reserved, peak) = self.governor.map_or((0, 0), |g| (g.reserved_bytes(), g.peak_reserved_bytes()));
        let mut line = format!(
            "convert-phase name={} start_ms={} end_ms={} ms={} reserved={reserved} peak={peak} outcome={}",
            self.name,
            self.start_ms,
            unix_ms(),
            self.started.elapsed().as_millis(),
            self.outcome
        );
        for (c, v) in &self.counters {
            line.push_str(&format!(" {c}={v}"));
        }
        #[cfg(test)]
        {
            use crate::counting_allocator::{process_peak_bytes, process_raise_peak};
            let peak = process_peak_bytes();
            line.push_str(&format!(" heap_peak={}", peak - self.heap.0));
            process_raise_peak(self.heap.1.max(peak));
        }
        // After the phase's peak is read: printing the sites allocates, which
        // an enclosing window still sees - a traced run is a diagnosis.
        #[cfg(test)]
        if self.sites {
            crate::counting_allocator::site_trace::close(self.name);
        }
        eprintln!("{line}");
        if let Some(g) = self.governor {
            g.raise_peak(self.outer_peak.max(peak));
        }
    }
}

/// A refusal of the budget, with its numbers.
pub(crate) fn refused(refusal: &super::budget::Refusal) {
    if on() {
        eprintln!("convert-refused at_ms={} {refusal}", unix_ms());
    }
}
