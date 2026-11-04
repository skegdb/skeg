// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The one instrumentation of a search. Every probe a search takes lands
//! in a [`SearchStats`]; [`SearchStats::record`] publishes the telemetry
//! counters from it, and a caller that asks for the stats (the server's
//! `EXPLAIN`) reads the same struct, so the two surfaces cannot disagree.
//! The cost of filling it is the cost the counters already paid.

use skeg_telemetry::{Counter, add_counter, tick_counter};

/// Which path a search took.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchPlan {
    /// The graph walk over the base and the runs, then a bounded re-rank;
    /// the unfiltered path and the predicate-filtered walk.
    #[default]
    Walk,
    /// An exact quantized scan of the whole match set: the filtered path
    /// below the crossover, or when a match sits outside the base.
    ExactScan,
    /// The IVF router narrowed the match set to a shortlist, then scored it:
    /// the filtered path above the crossover.
    IvfRoute,
    /// A brute-force scan of every row (or of the match set) in RAM: the
    /// flat backend. No walk and no counters of its own. It does re-rank
    /// on the quantized tiers: an exact `f32` cosine per survivor of the
    /// proxy scan, in RAM, never off disk. The exact `f32` tier and the id
    /// scan score once and have no re-rank at all.
    FlatScan,
}

/// Whether the base segment's entry cache was consulted, and what it said.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EntryCache {
    /// No walk over the base, or the cache is disabled.
    #[default]
    NotConsulted,
    Hit,
    Miss,
}

/// What one search did. Counts are exact; times are the same `Instant`
/// spans the counters publish. A field a plan does not use stays at its
/// default: a scan has no `visited`, a walk has no `route_ns`.
///
/// A value handed out by `search_with_l_stats` or
/// `search_filtered_hybrid_stats` is already published to the counters;
/// nothing outside this crate can publish it again:
///
/// ```compile_fail
/// let stats = skeg_vector::SearchStats::default();
/// stats.record();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SearchStats {
    pub plan: SearchPlan,
    /// The walk carried a predicate filter (oversampled frontier).
    pub filtered: bool,
    /// The list length the base walk used: the request's, or the index's
    /// own when the request passed `0`.
    pub l_effective: usize,
    /// Segments walked (base plus runs with rows).
    pub segments: u32,
    /// Candidate rows the walks visited, summed over the segments.
    pub visited: u64,
    pub entry_cache: EntryCache,
    /// Runs scanned instead of walked because maintenance was behind.
    pub run_scan_fallbacks: u32,
    /// Walk: candidates the walks handed to the re-rank. Scan and route:
    /// rows scored on the quantized proxy.
    pub candidates: u64,
    /// The re-rank's width: on disk, f32 rows it was allowed to read; on
    /// the quantized flat paths, where the rows are already in RAM, exact
    /// cosines it was allowed to compute. Zero where the plan has no
    /// re-rank: the exact f32 flat tier, the flat id scan.
    pub rerank_budget: u64,
    /// What the re-rank spent of that width: f32 rows read from disk, or
    /// exact cosines computed in RAM - the survivors of the proxy scan -
    /// on the quantized flat paths. Zero where there is no re-rank.
    pub rerank_reads: u64,
    /// Candidates the adaptive re-rank skipped on the proxy bound.
    pub adaptive_skips: u64,
    pub walk_ns: u64,
    /// The re-rank pass, wherever it read from: the disk reads and their
    /// exact scoring, or the in-RAM exact cosines of the quantized flat
    /// paths. Zero where the plan has no re-rank.
    pub rerank_ns: u64,
    /// Flat scan of the delta and the in-flight flush.
    pub delta_ns: u64,
    /// Route only: external ids mapped to base rows.
    pub map_ns: u64,
    /// Route only: the router's probe.
    pub route_ns: u64,
    /// Scan and route: the quantized scoring pass. Flat: the scan itself -
    /// the proxy pass on a quantized tier (whose survivors `rerank_ns`
    /// then re-scores), the whole exact pass on f32.
    pub score_ns: u64,
    /// Scan and route, per matching id resolved: the current copy found in
    /// memory (the delta, or the rows of an in-flight flush), in a run, in
    /// the base, or nowhere.
    pub resolved_mem: u64,
    pub resolved_run: u64,
    pub resolved_base: u64,
    pub resolved_none: u64,
    /// Scan and route: run maps probed while resolving, newest first until
    /// one holds the id; the run that holds it counts.
    pub run_lookups: u64,
    /// Scan and route: exact cosines on copies already in memory, which
    /// skip the proxy and the re-rank. `candidates` minus these is the
    /// proxy scoring.
    pub mem_scored: u64,
    /// One-time preparation this search happened to pay, outside the
    /// scan's own time: a flat index quantising its rows or laying out its
    /// blocks after an insert. Zero for every search after that one.
    pub prepare_ns: u64,
}

impl SearchStats {
    /// Publish this search to the telemetry counters. Called once per
    /// search, inside this crate, where the scattered `add_counter` calls
    /// used to be; a consumer gets the stats already published.
    pub(crate) fn record(&self) {
        match self.plan {
            SearchPlan::Walk => {
                tick_counter(Counter::VsearchInner);
                if self.filtered {
                    tick_counter(Counter::VsearchFiltered);
                }
                match self.entry_cache {
                    EntryCache::Hit => tick_counter(Counter::EntryCacheHits),
                    EntryCache::Miss => tick_counter(Counter::EntryCacheMisses),
                    EntryCache::NotConsulted => {}
                }
                add_counter(Counter::RunScanFallback, u64::from(self.run_scan_fallbacks));
                add_counter(Counter::VsearchWalkHops, self.visited);
                add_counter(Counter::VsearchWalkNanos, self.walk_ns);
                add_counter(Counter::RerankAdaptiveSkips, self.adaptive_skips);
                add_counter(Counter::VsearchRerankNanos, self.rerank_ns);
                add_counter(Counter::VsearchRerankReads, self.rerank_reads);
                add_counter(Counter::VsearchDeltaNanos, self.delta_ns);
            }
            SearchPlan::FlatScan => {}
            SearchPlan::ExactScan | SearchPlan::IvfRoute => {
                tick_counter(Counter::VsearchHybrid);
                add_counter(Counter::VsearchHybridMapNanos, self.map_ns);
                add_counter(Counter::VsearchHybridRouteNanos, self.route_ns);
                add_counter(Counter::VsearchHybridScored, self.candidates);
                add_counter(Counter::VsearchHybridScoreNanos, self.score_ns);
                add_counter(Counter::VsearchHybridRerankNanos, self.rerank_ns);
                add_counter(Counter::VsearchHybridReads, self.rerank_reads);
            }
        }
    }
}
