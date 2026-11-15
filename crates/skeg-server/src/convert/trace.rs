// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Conversion phases, measured at their edges only. With
//! `SKEG_CONVERT_TRACE` set, each phase writes one stderr line as it ends:
//!
//! ```text
//! convert-phase name=<phase> start_ms=<unix ms> end_ms=<unix ms> ms=<took>
//!     reserved=<credit held at the end> peak=<most held in the phase>
//!     outcome=<ok|error|refused> [<counter>=<value> ...]
//! ```
//!
//! A budget refusal writes one `convert-refused` line with its numbers.
//! Times are wall-clock milliseconds, so an outside sampler (RSS, footprint,
//! cgroup memory) can place its samples in a phase. Counters are per-phase
//! totals (rows, bytes, jobs), never a record per row.
//!
//! Phases nest: an inner phase's peak is its own window; the outer reports
//! the most held across all of it. Under `cargo test` a line also carries
//! `heap_peak=`: how far the process heap grew past what was live at phase
//! start, in the same nested windows, and `heap_start=`: what was live then.

use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::memory::MemoryGovernor;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SKEG_CONVERT_TRACE").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// Once a phase's writes have returned, wait for the shards to reap their
/// tasks: each gives its credit back then, and what the destination keeps
/// stays. `budget` is settled once its reservations hold still across
/// consecutive reads. The point a phase's heap is read at is then the same in
/// a run and in a reference built by the engine.
#[cfg(test)]
pub(crate) async fn drained(budget: &super::budget::Budget) {
    const STILL: u32 = 5;
    let deadline = Instant::now() + std::time::Duration::from_secs(10);
    let (mut last, mut still) = (budget.reserved(), 0);
    while still < STILL {
        assert!(
            Instant::now() < deadline,
            "the phase's reservations never settled: {} reserved",
            budget.reserved()
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        let now = budget.reserved();
        still = if now == last { still + 1 } else { 0 };
        last = now;
    }
}

/// Whether phases are traced.
#[cfg(test)]
pub(crate) fn traced_run() -> bool {
    on()
}

fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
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
    #[cfg(test)]
    skeg_vector::query_cache::probe::mark(format!("phase {name} start"));
    let outer_peak = governor.map_or(0, MemoryGovernor::peak_reserved_bytes);
    if on()
        && let Some(g) = governor
    {
        g.reset_peak();
    }
    #[cfg(test)]
    let heap = {
        use crate::counting_allocator::{
            process_live_bytes, process_peak_bytes, process_reset_peak,
        };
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
        #[cfg(test)]
        skeg_vector::query_cache::probe::mark(format!("phase {} end {}", self.name, self.outcome));
        if !on() {
            return;
        }
        let (reserved, peak) = self
            .governor
            .map_or((0, 0), |g| (g.reserved_bytes(), g.peak_reserved_bytes()));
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
        {
            use std::sync::atomic::Ordering::Relaxed;
            // Cumulative: a phase's own are the difference from the last line.
            line.push_str(&format!(
                " source_opens={} source_bytes_read={}",
                super::source_kv::SOURCE_OPENS.load(Relaxed),
                super::source_kv::SOURCE_BYTES_READ.load(Relaxed)
            ));
        }
        #[cfg(test)]
        {
            use crate::counting_allocator::{process_peak_bytes, process_raise_peak};
            let peak = process_peak_bytes();
            line.push_str(&format!(
                " heap_peak={} heap_start={}",
                peak - self.heap.0,
                self.heap.0
            ));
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
