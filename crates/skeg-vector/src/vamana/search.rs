// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The read path: the graph walk, its filtered and adaptive variants, the
//! range query and the traces that explain a search after the fact.
//!
//! Split out of the `DiskVamanaIndex` impl. An inherent impl may span several
//! modules of the same crate, so these are the same methods on the same type,
//! in a file that holds one subject.

use std::io;
use std::time::Instant;

use super::stats::{EntryCache, SearchPlan, SearchStats};

use ahash::AHashSet;
use ordered_float::OrderedFloat;
use smallvec::SmallVec;

use crate::QuantKind;
use crate::visited::VisitedBitset;

use super::build::greedy_search;
use super::{
    DiskVamanaIndex, EarlyTerm, MAX_R, RUN_DEBT_FALLBACK, Segment, Tq1ProxyController,
    Tq1ProxyMode, VecId, adaptive_rr, adaptive_rr_tq24, cosine_f32, nav_f32_enabled, no_rerank,
    normalized, query_sketch, rerank_floor, rerank_mult, speed_enabled, speed_window,
};

/// Candidate budget the router narrows `s` down to before scoring.
///
/// A count of CANDIDATES, deliberately not scaled by the embedding
/// dimension: how many candidates a given recall needs is a property
/// of the corpus and of how correlated the filter is, while `d` only
/// decides what each candidate costs to score. A budget on the work
/// would be a different quantity and would belong beside this one,
/// not folded into it.
///
/// 4.096 was chosen while the budget was not enforced - the probe
/// took a whole cell past it - so the value in force was this plus a
/// cell. Overridable while it is re-measured against a corpus, the
/// same way `scan_max` is: on 100k mxbai vectors with held-out
/// queries, enforcing it cost 0,011 recall on a correlated filter
/// and 0,001 on an uncorrelated one.
pub(super) fn shortlist() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("SKEG_HYBRID_SHORTLIST")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(4_096)
    })
}

impl DiskVamanaIndex {
    /// Approximate top-`k` `(id, cosine)` for `query`. A `k` above the live row
    /// count is clamped before any beam or re-rank budget is sized. A graph walk over the
    /// main index (int8 tier in RAM) plus a flat scan of the delta; survivors
    /// are re-ranked with exact f32 cosine - main vectors from disk, delta
    /// vectors from RAM. Tombstoned and delta-shadowed ids are filtered out.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a re-rank read from `vectors.bin` fails.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    pub fn search(&self, query: &[f32], k: usize) -> io::Result<Vec<(u64, f32)>> {
        self.search_with_l(query, k, 0)
    }

    /// Like [`search`](Self::search) but with an explicit search-list size.
    /// `l_search == 0` uses the index default; a non-zero value overrides it -
    /// the query-time effort knob (bigger = higher recall, slower walk).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a re-rank read from `vectors.bin` fails.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    pub fn search_with_l(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
    ) -> io::Result<Vec<(u64, f32)>> {
        self.search_with_l_stats(query, k, l_search).map(|(h, _)| h)
    }

    /// [`search_with_l`](Self::search_with_l) with what the search did: the
    /// same walk, the same hits, and the [`SearchStats`] the telemetry
    /// counters were published from. `None` when nothing ran: an index with
    /// no rows, or a `k` of zero.
    ///
    /// # Errors
    /// `InvalidInput` for a query of the wrong dimension or an `l_search`
    /// past [`MAX_L_SEARCH`](crate::MAX_L_SEARCH); I/O error if a re-rank
    /// read fails.
    pub fn search_with_l_stats(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
    ) -> io::Result<(Vec<(u64, f32)>, Option<SearchStats>)> {
        self.search_with_l_stats_excluding(query, k, l_search, None)
    }

    /// [`search_with_l_stats`](Self::search_with_l_stats) without the rows
    /// `exclude` rules out (see [`Exclude`](crate::Exclude)), wherever a row
    /// can answer: the base and the runs, walked or scanned under run debt,
    /// the delta and the flush staging.
    ///
    /// # Errors
    /// As [`search_with_l_stats`](Self::search_with_l_stats).
    pub fn search_with_l_stats_excluding(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
        exclude: Option<crate::Exclude<'_>>,
    ) -> io::Result<(Vec<(u64, f32)>, Option<SearchStats>)> {
        self.search_inner(query, k, l_search, None, &[], 1.0, None, None, exclude)
    }

    /// Like [`search_with_l`](Self::search_with_l) but also overrides the re-rank
    /// budget - the number of candidates read from disk and scored with exact
    /// f32 (the recall/disk-read knob). `0` uses the default (`k*4`). Higher =
    /// more disk reads, higher recall; with the tq1 hybrid the candidates are
    /// asym-ordered so each extra read is well spent. Query-time only: does not
    /// touch the write path.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a re-rank read from `vectors.bin` fails.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    pub fn search_with_params(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
        rerank: usize,
    ) -> io::Result<Vec<(u64, f32)>> {
        let rr = (rerank != 0).then_some(rerank);
        self.search_inner(query, k, l_search, None, &[], 1.0, rr, None, None)
            .map(|(h, _)| h)
    }

    /// Enable the online tq1 proxy controller (no-op unless the tier is tq1).
    /// Seeds it from the dim prior; [`search_adaptive`](Self::search_adaptive)
    /// then picks the proxy per query and learns from shadow A/B samples.
    pub fn enable_tq1_controller(&self) {
        if matches!(self.tier, QuantKind::TurboQuant { bits: 1 }) {
            let prior = crate::quant::tq1_proxy_mode_for(self.dim, 1);
            // Agreement (hybrid-vs-asym top-k overlap) is a coarse k-step signal,
            // so a looser tolerance than the pure-recall controller default.
            *self.tq1.ctl.lock().expect("tq1 ctl") =
                Some(Tq1ProxyController::new(prior).with_policy(0.1, 10, 3));
        }
    }

    /// The controller's current proxy mode, if enabled. Observability.
    #[must_use]
    pub fn tq1_controller_mode(&self) -> Option<Tq1ProxyMode> {
        self.tq1
            .ctl
            .lock()
            .expect("tq1 ctl")
            .as_ref()
            .map(Tq1ProxyController::mode)
    }

    /// Adaptive search. With the controller enabled it serves the query with the
    /// learned proxy mode (one full walk). On ~1/`SHADOW_EVERY` queries it ALSO
    /// runs a cheap shadow A/B - two SHORT walks (`l_search = SHADOW_L`) of
    /// hybrid vs asym - to measure their top-k agreement and feed the controller.
    /// The served result is always the full-quality current-mode walk, so a
    /// shadow query costs ~1 full walk + 2 short walks (~1.3x), not 2x: the
    /// user's "keep the 2x cheap" constraint. The controller's EMA averages the
    /// samples (the evaluation window), so it never reacts to one noisy query.
    /// Falls back to plain `search` when the controller is disabled / not tq1.
    ///
    /// # Errors
    ///
    /// I/O error if a re-rank read fails.
    pub fn search_adaptive(&self, query: &[f32], k: usize) -> io::Result<Vec<(u64, f32)>> {
        /// Short walk size for the shadow measurement - cheap so the A/B does not
        /// double query latency; still discriminative for the proxy comparison.
        const SHADOW_L: usize = 64;
        let decision = {
            let guard = self.tq1.ctl.lock().expect("tq1 ctl");
            guard.as_ref().map(|c| {
                let ctr = self
                    .tq1
                    .ctr
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (c.mode(), c.should_shadow(ctr))
            })
        };
        let Some((mode, shadow)) = decision else {
            return self.search(query, k);
        };
        // Serve the query at full quality in the current mode (one walk).
        let (served, _) = self.search_inner(query, k, 0, None, &[], 1.0, None, Some(mode), None)?;
        if shadow && k > 0 {
            // Cheap measurement: two short walks, compared, fed to the controller.
            let (sh, _) = self.search_inner(
                query,
                k,
                SHADOW_L,
                None,
                &[],
                1.0,
                None,
                Some(Tq1ProxyMode::Hybrid),
                None,
            )?;
            let (sa, _) = self.search_inner(
                query,
                k,
                SHADOW_L,
                None,
                &[],
                1.0,
                None,
                Some(Tq1ProxyMode::Asymmetric),
                None,
            )?;
            let set_a: AHashSet<u64> = sa.iter().map(|(id, _)| *id).collect();
            let agree = sh.iter().filter(|(id, _)| set_a.contains(id)).count() as f32 / k as f32;
            if let Some(c) = self.tq1.ctl.lock().expect("tq1 ctl").as_mut() {
                c.record_shadow(agree, 1.0);
            }
        }
        Ok(served)
    }

    /// Filtered search: only ids for which `matches` returns true enter the
    /// result. Oversamples the frontier and reranks all of it so enough matching
    /// candidates survive the post-filter. `seeds` are external ids drawn from
    /// the matching set; the walk also starts from them (mapped to graph rows)
    /// so it begins inside the matching region rather than only at the medoid -
    /// the fix for filters whose matches cluster away from the query.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if a re-rank read from `vectors.bin` fails.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
        matches: &dyn Fn(u64) -> bool,
        seeds: &[u64],
        selectivity: f32,
    ) -> io::Result<Vec<(u64, f32)>> {
        self.search_inner(
            query,
            k,
            l_search,
            Some(matches),
            seeds,
            selectivity,
            None,
            None,
            None,
        )
        .map(|(h, _)| h)
    }

    /// The filtered walk with its [`SearchStats`] and an explicit re-rank
    /// budget, so a comparison against the routed path can hold the budget
    /// equal instead of letting the walk's planner pick its own. Test-only:
    /// nothing in the shipped crate calls it.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn search_filtered_stats(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
        matches: &dyn Fn(u64) -> bool,
        seeds: &[u64],
        selectivity: f32,
        rerank: usize,
    ) -> io::Result<(Vec<(u64, f32)>, Option<SearchStats>)> {
        self.search_inner(query, k, l_search, Some(matches), seeds, selectivity, Some(rerank), None, None)
    }

    /// Shared search core. `matches == None` is the plain ANN search; `Some`
    /// keeps only matching ids. `selectivity` = |matching| / live is the walk
    /// planner's input: a DENSE filter (matches everywhere) needs only a single
    /// navigate-all walk + filter-at-rerank (~plain-search cost), while a SPARSE
    /// one needs the oversampled admit-gated + navigate-all two-walk.
    #[allow(clippy::cast_precision_loss)] // proxy is an ordering key, exact value irrelevant
    fn search_inner(
        &self,
        query: &[f32],
        k: usize,
        l_search: usize,
        matches: Option<&dyn Fn(u64) -> bool>,
        seeds: &[u64],
        selectivity: f32,
        rerank_override: Option<usize>,
        tq1_mode: Option<Tq1ProxyMode>,
        exclude: Option<crate::Exclude<'_>>,
    ) -> io::Result<(Vec<(u64, f32)>, Option<SearchStats>)> {
        // A row `exclude` rules out goes where a tombstone goes, at each
        // place a tombstone is dropped before it costs a slot: the run scan's
        // shortlist, the re-rank budget, the delta and the flush staging.
        let excluded = |id: u64| exclude.is_some_and(|e| e(id, self.version_of(id)));
        /// Frontier blow-up for a SPARSE filtered walk, so the post-filter still
        /// leaves enough matching candidates. Capped at the main graph size.
        const FILTER_OVERSAMPLE: usize = 4;
        /// At or above this matching fraction, the filter is "dense": matches sit
        /// near the query, so one navigate-all walk + filter-at-rerank suffices.
        const DENSE_SELECTIVITY: f32 = 0.10;
        let dense = matches.is_some() && selectivity >= DENSE_SELECTIVITY;
        if query.len() != self.dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("query has {} dims, index has {}", query.len(), self.dim),
            ));
        }
        // Before the empty-index return and before any list is sized: an
        // override past the ceiling is refused whatever the index holds.
        super::check_l_search(l_search, true)?;
        let filtered = matches.is_some();
        let mut stats = SearchStats {
            plan: SearchPlan::Walk,
            filtered,
            l_effective: self.effective_l_search(l_search),
            ..SearchStats::default()
        };
        if self.live_count == 0 || k == 0 {
            // Nothing ran: nothing to publish, and no stats to claim it.
            return Ok((Vec::new(), None));
        }
        let k = k.min(self.live_count);
        let mut scored: Vec<(OrderedFloat<f32>, u64)> = Vec::new();

        // Graph walk over every segment (the base plus any LSM runs); each
        // contributes candidates that merge into `scored`. An empty segment is
        // skipped. The delta is brute-forced once below.
        // Per-segment WALK (in-RAM, cheap) collects proxy-ranked candidate rows
        // tagged with their segment; one GLOBAL re-rank below bounds the disk
        // reads regardless of how many segments (base + runs) there are. This is
        // what keeps query latency flat as the LSM accumulates runs.
        let segs: Vec<&Segment> = std::iter::once(&self.base)
            .chain(self.runs.iter())
            .collect();
        // Global re-rank budget (disk reads). Bounded so latency tracks `k`, not
        // the corpus size or the segment count.
        let rerank = if let Some(r) = rerank_override {
            r.max(k)
        } else if filtered {
            if dense {
                ((k as f32 / selectivity).ceil() as usize)
                    .saturating_mul(2)
                    .clamp(64, 1024)
            } else {
                k.saturating_mul(rerank_mult()).max(rerank_floor())
            }
        } else {
            // Default disk-rerank budget. k*8 (not k*4): the rerank budget, not
            // L_search or l_build, was the recall ceiling - across every
            // embedding set, k*4=40 capped recall at ~0.94-0.98 while k*8=80
            // lifts it to 0.99+ for +10-30% latency (it saturates by ~k*16), and
            // it is query-time only so writes and RAM are untouched. Override
            // per query with `search_with_params`.
            //
            // CAVEAT, measured 2026-08-31: that gate was run on ONE index. A
            // sharded set gives EVERY shard the same full budget, so a k=10
            // query across 8 shards issues 640 f32 reads to return 10 rows -
            // a cost that does not shrink with the match set and shows up as
            // tail under concurrency. SKEG_RERANK_MULT exists to re-run the
            // gate with the fan-out in the picture; the default stays 8 until
            // a measurement moves it.
            k.saturating_mul(rerank_mult()).max(rerank_floor())
        }
        .min(self.live_count);
        stats.rerank_budget = rerank as u64;
        let sketch = query_sketch(query);
        let phase_t0 = Instant::now();
        let mut all_cand: Vec<(f32, usize, VecId)> = Vec::new();
        // One normalize per search, not one per segment plus one for the IVF
        // seeds (dim-sized alloc + sqrt each).
        let qn = normalized(query);
        for (seg_idx, seg) in segs.iter().enumerate() {
            if seg.main_n == 0 {
                continue;
            }
            stats.segments += 1;
            let code = seg.quant.quantize_query_with_mode(&qn, tq1_mode);
            // The base (segment 0) carries the deep beam. Runs are small and only
            // feed the global re-rank, so they walk a shallow list - this keeps
            // query latency flat as runs accumulate, instead of paying a full
            // l_search beam per run.
            let walk_base = if seg_idx == 0 {
                self.effective_l_search(l_search)
            } else {
                k.saturating_mul(4).max(16)
            };
            // A sparse filtered walk oversamples the frontier so the post-filter
            // still leaves enough matches; a dense or plain walk does not.
            let list_size = if filtered && !dense {
                walk_base
                    .max(k)
                    .saturating_mul(FILTER_OVERSAMPLE)
                    .min(seg.main_n as usize)
            } else {
                walk_base.max(k)
            };
            let early = (!filtered && speed_enabled()).then_some(EarlyTerm {
                k: rerank,
                window: speed_window(),
            });
            let mut visited = VisitedBitset::new(seg.main_n as usize);
            let mut seen = VisitedBitset::new(seg.main_n as usize);
            // Medoid plus, for a filtered walk, matching seed rows so the walk can
            // start inside a matching cluster that sits away from the query.
            let mut seed_rows: Vec<VecId> = vec![seg.medoid];
            for &id in seeds {
                if let Some(&r) = seg.id_to_main_row.get(&id)
                    && !self.tombstones.contains_key(&id)
                {
                    seed_rows.push(r);
                }
            }
            // Semantic entry seeds (base segment only): where similar queries
            // landed before. Extra seeds only add candidates.
            if seg_idx == 0
                && let Some(cache) = &self.entry_cache
            {
                match cache.lock().expect("entry cache poisoned").get(sketch, self.base_epoch) {
                    Some(rows) => {
                        stats.entry_cache = EntryCache::Hit;
                        seed_rows.extend(rows.iter().copied().filter(|&r| r < seg.main_n));
                    }
                    None => stats.entry_cache = EntryCache::Miss,
                }
            }
            // Prototype nav: exact f32 (read from disk) steers the walk when
            // enabled; otherwise the cheap tq1 proxy. Storage is tq1 either way.
            let nav_f32 = nav_f32_enabled();
            let dist = |id: VecId| -> f32 {
                if nav_f32 {
                    match self.read_vector(seg, id) {
                        Ok(v) => -cosine_f32(query, &v),
                        Err(_) => -(seg.quant.proxy(id as usize, &code) as f32),
                    }
                } else {
                    -(seg.quant.proxy(id as usize, &code) as f32)
                }
            };
            let nbrs = |id: VecId| -> SmallVec<[VecId; MAX_R]> {
                seg.nodes[id as usize].slice().iter().copied().collect()
            };
            let mut cand: Vec<(f32, VecId)> = Vec::new();
            // Once the runs hold a large SHARE of the live set, a graphed run
            // is scanned, not walked: maintenance is behind and the short beam
            // is losing rows that the index really holds.
            let debt_fallback = seg_idx > 0 && self.run_debt_ratio() >= RUN_DEBT_FALLBACK;
            if debt_fallback {
                stats.run_scan_fallbacks += 1;
            }
            if debt_fallback {
                // L0 flat run: exact proxy scan of every row - no graph to
                // walk. Downstream already handles unfiltered candidates
                // (the navigate-all walk feeds it the same way), so admit
                // gating is unnecessary here.
                // Liveness BEFORE the local top-N, not after. The scan is
                // exact on the proxy but that is not the same as exact on the
                // LIVE set: with run debt at 2x the live count, most rows in
                // a run are dead or superseded, and taking the top-N first
                // lets them fill the shortlist and evict live candidates that
                // would have made it. The global re-rank then discards them,
                // having already lost the rows they displaced.
                let mut all: Vec<(f32, VecId)> = (0..seg.main_n)
                    .filter(|&r| {
                        let id = seg.ids[r as usize];
                        !self.tombstones.contains_key(&id)
                            && !self.delta.contains_key(&id)
                            && !self.flushing.contains_key(&id)
                            && !excluded(id)
                            // Superseded by a newer run: physically present,
                            // logically gone.
                            && self
                                .newest_location(id)
                                .is_none_or(|(s, _)| s == seg_idx)
                    })
                    .map(|r| (-(seg.quant.proxy(r as usize, &code) as f32), r))
                    .collect();
                let keep = list_size.min(all.len());
                if keep < all.len() {
                    all.select_nth_unstable_by(keep, |a, b| a.0.total_cmp(&b.0));
                    all.truncate(keep);
                }
                cand.extend(all);
                all_cand.extend(cand.iter().map(|&(d, r)| (d, seg_idx, r)));
                continue;
            }
            let mut walk = |seeds: &[VecId],
                            admit: Option<&dyn Fn(VecId) -> bool>,
                            early: Option<EarlyTerm>| {
                greedy_search(
                    seeds,
                    list_size,
                    early,
                    dist,
                    nbrs,
                    admit,
                    &mut visited,
                    &mut seen,
                    None,
                )
            };
            if filtered && !dense {
                // Two walks unioned (see history): an admit-gated walk recovers
                // clustered matches, a navigate-all walk recovers scattered ones.
                let admit = |row: VecId| -> bool {
                    let id = seg.ids[row as usize];
                    !self.tombstones.contains_key(&id)
                        && !self.delta.contains_key(&id)
                        && !self.flushing.contains_key(&id)
                        && matches.is_none_or(|m| m(id))
                };
                cand.extend(walk(&seed_rows, Some(&admit), None).iter());
                cand.extend(walk(&[seg.medoid], None, None).iter());
            } else {
                let walk_early = if dense { None } else { early };
                cand.extend(walk(&seed_rows, None, walk_early).iter());
            }
            // tq1 hybrid: the walk navigated with the cheap popcount proxy, but
            // the candidate ordering here gates the bounded disk-read rerank
            // budget below. Re-score the survivors with the asymmetric proxy
            // (in-RAM, no disk) so the reads land on the best candidates. Other
            // modes keep the walk's proxy value at zero extra cost.
            stats.visited += visited.count_set() as u64;
            let hybrid = code.is_tq1_hybrid();
            for (proxy, row) in cand {
                let score = if hybrid {
                    -(seg.quant.proxy_rescore(row as usize, &code) as f32)
                } else {
                    proxy
                };
                all_cand.push((score, seg_idx, row));
            }
        }
        stats.walk_ns = phase_t0.elapsed().as_nanos() as u64;
        stats.candidates = all_cand.len() as u64;
        let phase_t0 = Instant::now();
        // Global re-rank: best-by-proxy first across every segment, bounded disk
        // reads, dedup by id (a later segment can re-surface the same id).
        all_cand.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        // The query's norm once, not per row: the same bits (`cosine_f32_normed`).
        let q_norm = skeg_simd::norm_f32(query);
        let rerank_span = tracing::info_span!(
            "vsearch.rerank",
            candidates = all_cand.len(),
            disk_reads = tracing::field::Empty,
        );
        let _rg = rerank_span.enter();
        let mut disk_reads: usize = 0;
        let mut reranked_ids: AHashSet<u64> = AHashSet::new();
        // Adaptive rerank (prototype): min-heap of the k best exact cosines gives
        // the current k-th threshold; a candidate whose proxy-estimated cosine +
        // margin can't reach it (and, in best-first order, neither can the rest)
        // stops the disk reads early. Off => read the full `rerank` budget.
        // Adaptive only when the pscore is cosine-scaled: tq1 asym-family
        // (bit-plane / asym / hybrid-rescore). Popcount is Hamming, and int8/PQ/
        // tq2/tq4 report no tq1 mode - for those the bound would compare a
        // wrong-scale estimate to the k-th cosine and skip every candidate.
        // tq1 asym family: per-vector reconstruction-quality bound (opt-in).
        // tq2/tq4: cosine-scaled proxy with a flat conservative margin
        // (default on). Other tiers report neither and never skip.
        let adaptive = if matches!(self.base.quant.tq1_proxy_mode(), Some(m) if m != Tq1ProxyMode::Popcount)
        {
            adaptive_rr()
        } else if self.base.quant.turboquant_cos_scaled_bits().is_some() {
            adaptive_rr_tq24()
        } else {
            None
        };
        let mut topk: std::collections::BinaryHeap<std::cmp::Reverse<OrderedFloat<f32>>> =
            std::collections::BinaryHeap::new();
        for (pscore, seg_idx, row) in all_cand {
            if disk_reads >= rerank {
                break;
            }
            let seg = segs[seg_idx];
            let id = seg.ids[row as usize];
            if self.tombstones.contains_key(&id)
                || self.delta.contains_key(&id)
                || self.flushing.contains_key(&id)
                || excluded(id)
            {
                continue;
            }
            // Re-point to the NEWEST copy before reading anything. Candidates
            // are ranked by proxy ACROSS segments and deduplicated by
            // first-encountered, so an id whose old vector happens to score
            // better than its new one is re-ranked against a vector its row
            // no longer has - and reported with that score. Measured: a query
            // placed on a row's OLD vector got that row back at cosine 1.000
            // when its current vector scores -0.043.
            //
            // The liveness check above cannot see this: it knows tombstones,
            // the delta and the flush staging, but not "a newer RUN also
            // holds this id". Skipped entirely when there are no runs, which
            // is the folded steady state.
            let (seg_idx, row) = if self.runs.is_empty() {
                (seg_idx, row)
            } else {
                match self.newest_location(id) {
                    Some(loc) => loc,
                    None => continue,
                }
            };
            let seg = segs[seg_idx];
            if let Some(m) = matches
                && !m(id)
            {
                continue;
            }
            if !reranked_ids.insert(id) {
                continue;
            }
            // No-rerank mode = rank by the proxy estimate alone, zero
            // disk reads. For apples-to-apples vs the TurboQuant blog (pure
            // quantized recall, no f32 rerank). pscore = -(proxy i32).
            if no_rerank() {
                disk_reads += 1; // counts as "candidate considered", bounds by rerank
                scored.push((OrderedFloat(-pscore / 1.0e7), id));
                continue;
            }
            if let Some(c) = adaptive
                && topk.len() >= k
            {
                // Per-vector RaBitQ-style bound: err = C*sqrt(1-g^2), g = code
                // reconstruction quality (1/scale). Good code => tight => stop
                // sooner; poor code => loose => keep reading. pscore = -(proxy i32).
                let cos_est = -pscore / 1.0e7;
                // tq1 asym: per-vector bound from the code's reconstruction
                // quality. tq2/tq4 (no g): flat margin normalised by
                // sqrt(1024/dim) - the ADC estimate's noise scales like
                // 1/sqrt(dim), so one margin value holds across dimensions
                // (calibrated at dim 1024; at dim 16 it widens 8x and the
                // skip goes quiet instead of eating recall).
                let tau = topk.peek().map(|r| r.0.0).unwrap_or(f32::MIN);
                match seg.quant.tq1_recon_g(row as usize) {
                    // Per-vector bound: a poor code further down may still
                    // pass, so only this candidate is skipped.
                    Some(g) => {
                        let margin = c * (1.0 - g * g).max(0.0).sqrt();
                        if cos_est + margin < tau {
                            stats.adaptive_skips += 1;
                            continue;
                        }
                    }
                    // Flat margin (tq2/tq4), normalised by sqrt(1024/dim):
                    // candidates arrive best-proxy-first, so once one fails
                    // the bound every later one fails it too - stop, don't
                    // wander the rest of the pool.
                    None => {
                        let margin = c * (1024.0 / self.dim as f32).sqrt();
                        if cos_est + margin < tau {
                            stats.adaptive_skips += 1;
                            break;
                        }
                    }
                }
            }
            let v = self.read_vector(seg, row)?;
            disk_reads += 1;
            let c = skeg_simd::cosine_f32_normed(query, q_norm, &v);
            if adaptive.is_some() {
                topk.push(std::cmp::Reverse(OrderedFloat(c)));
                if topk.len() > k {
                    topk.pop();
                }
            }
            scored.push((OrderedFloat(c), id));
        }
        rerank_span.record("disk_reads", disk_reads);
        stats.rerank_ns = phase_t0.elapsed().as_nanos() as u64;
        stats.rerank_reads = disk_reads as u64;
        let phase_t0 = Instant::now();

        // Flat scan of the delta (small, in RAM). Delta entries are always live.
        for (&id, v) in &self.delta {
            if matches.is_none_or(|m| m(id)) && !excluded(id) {
                scored.push((OrderedFloat(skeg_simd::cosine_f32_normed(query, q_norm, v)), id));
            }
        }
        // Flat scan the in-flight flush staging too, skipping ids the delta
        // already covers (delta wins). Empty except during an off-thread flush.
        for (&id, v) in &self.flushing {
            if !self.delta.contains_key(&id) && matches.is_none_or(|m| m(id)) && !excluded(id) {
                scored.push((OrderedFloat(skeg_simd::cosine_f32_normed(query, q_norm, v)), id));
            }
        }

        stats.delta_ns = phase_t0.elapsed().as_nanos() as u64;
        scored.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
        scored.truncate(k);
        // Remember where this query landed: its base-row winners become the
        // walk seeds of the next query with the same sketch.
        if let Some(cache) = &self.entry_cache {
            let rows: SmallVec<[VecId; 8]> = scored
                .iter()
                .filter_map(|&(_, id)| self.base.id_to_main_row.get(&id).copied())
                .take(8)
                .collect();
            if !rows.is_empty() {
                cache
                    .lock()
                    .expect("entry cache poisoned")
                    .put(sketch, rows, self.base_epoch);
            }
        }
        stats.record();
        Ok((
            scored
                .into_iter()
                .map(|(s, id)| (id, s.into_inner()))
                .collect(),
            Some(stats),
        ))
    }

    /// A uniform sample of the base graph for visual exploration: up to
    /// `count` seed rows (stride-picked) plus their out-neighbours, as
    /// `(id, degree)` nodes and `(from_id, to_id)` edges. Read-only, RAM
    /// only (adjacency + ids), no distances.
    #[must_use]
    pub fn graph_sample(&self, count: usize) -> (Vec<(u64, u32)>, Vec<(u64, u64)>) {
        let n = self.base.main_n as usize;
        if n == 0 || count == 0 {
            return (Vec::new(), Vec::new());
        }
        // CONNECTED patches instead of scattered stars: a stride sample with
        // one hop kept ~0.1% of edges (both endpoints rarely sampled) and drew
        // dust. A few seeds per call expand breadth-first until the budget is
        // spent, so the local edge structure comes out whole.
        let n_seeds = (count / 40).clamp(2, 16);
        let stride = (n / n_seeds).max(1);
        let mut rows: Vec<u32> = Vec::with_capacity(count);
        let mut in_sample: AHashSet<u32> = AHashSet::new();
        let mut queue: std::collections::VecDeque<u32> = (0..n)
            .step_by(stride)
            .take(n_seeds)
            .map(|r| r as u32)
            .collect();
        for &s in &queue {
            in_sample.insert(s);
        }
        while let Some(r) = queue.pop_front() {
            rows.push(r);
            if rows.len() + queue.len() >= count {
                continue; // drain what is queued, expand no further
            }
            for &nb in self.base.nodes[r as usize].slice() {
                if in_sample.insert(nb) {
                    queue.push_back(nb);
                }
            }
        }
        rows.extend(queue);
        let mut edges: Vec<(u64, u64)> = Vec::new();
        for &r in &rows {
            for &nb in self.base.nodes[r as usize].slice() {
                if in_sample.contains(&nb) {
                    edges.push((self.base.ids[r as usize], self.base.ids[nb as usize]));
                }
            }
        }
        let nodes = rows
            .into_iter()
            .map(|r| {
                (
                    self.base.ids[r as usize],
                    self.base.nodes[r as usize].degree,
                )
            })
            .collect();
        (nodes, edges)
    }

    /// Run the main-graph greedy walk for `query` and return the ordered
    /// sequence of graph node rows it expands - the on-disk access pattern a
    /// paged graph store would see. For cache-locality analysis (the gate
    /// before paged storage); not part of a normal search.
    ///
    /// # Errors
    ///
    /// Returns an I/O error only for signature parity with [`search`](Self::search);
    /// the walk itself is in-RAM.
    ///
    /// # Panics
    ///
    /// Panics if `query.len()` does not equal the index dimension.
    #[allow(clippy::cast_precision_loss)] // proxy is an ordering key, exact value irrelevant
    pub fn search_node_trace(&self, query: &[f32]) -> io::Result<Vec<VecId>> {
        assert_eq!(query.len(), self.dim, "query dim mismatch");
        let mut trace = Vec::new();
        if self.base.main_n > 0 {
            let code = self.base.quant.quantize_query(&normalized(query));
            let mut visited = VisitedBitset::new(self.base.main_n as usize);
            let mut seen = VisitedBitset::new(self.base.main_n as usize);
            greedy_search(
                &[self.base.medoid],
                self.l_search,
                None, // trace: want the full walk, no early termination
                |id| -(self.base.quant.proxy(id as usize, &code) as f32),
                |id| {
                    self.base.nodes[id as usize]
                        .slice()
                        .iter()
                        .copied()
                        .collect()
                },
                None, // trace: no filter admission
                &mut visited,
                &mut seen,
                Some(&mut trace),
            );
        }
        Ok(trace)
    }

    /// BFS node ordering from the medoid: `result[k]` is the original node row
    /// a page-aware layout would place at position `k`. Graph-adjacent nodes
    /// land at adjacent positions, so a paged store co-locates them. For the
    /// cache-locality reorder experiment; not used by a normal search.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)] // node count is a u32
    pub fn bfs_order(&self) -> Vec<VecId> {
        let n = self.base.main_n as usize;
        let mut order = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut queue = std::collections::VecDeque::new();
        if n > 0 {
            seen[self.base.medoid as usize] = true;
            queue.push_back(self.base.medoid);
        }
        while let Some(cur) = queue.pop_front() {
            order.push(cur);
            for &nbr in self.base.nodes[cur as usize].slice() {
                if !seen[nbr as usize] {
                    seen[nbr as usize] = true;
                    queue.push_back(nbr);
                }
            }
        }
        // A node unreachable from the medoid (should not happen after
        // patch_connectivity) is appended so the permutation stays total.
        for (id, &s) in seen.iter().enumerate() {
            if !s {
                order.push(id as VecId);
            }
        }
        order
    }

    /// Hybrid filtered search over the base. `s` = the filter's SORTED matching
    /// external ids. Planner by |s|: tiny -> exact quantized scan of `s`; larger
    /// -> IVF-routed shortlist (query-nearest S-cells) then quantized scan +
    /// f32 rerank. Falls back to a plain quantized scan of `s` if the router is
    /// not built. `rerank` = disk-read budget (e.g. k*8).
    ///
    /// # Errors
    /// I/O error if a re-rank read fails.
    pub fn search_filtered_hybrid(
        &self,
        query: &[f32],
        s: &[u64],
        k: usize,
        rerank: usize,
    ) -> io::Result<Vec<(u64, f32)>> {
        self.search_filtered_hybrid_stats(query, s, k, rerank)
            .map(|(h, _)| h)
    }

    /// Score a routed shortlist of BASE ROWS. The half of the routed plan
    /// that does not depend on how the shortlist was gathered, so the probe
    /// can be replaced without the scoring being replaced with it - and so a
    /// test can drive the old probe through the same tail and compare
    /// sequences rather than sets.
    fn score_routed_shortlist(
        &self,
        query: &[f32],
        short_rows: &[u64],
        k: usize,
        rerank: usize,
    ) -> io::Result<(Vec<(u64, f32)>, Option<SearchStats>)> {
        // In the folded steady state score the rows straight: the
        // row -> id -> hash -> row round trip cost more than the
        // kernel it fed.
        if self.folded() {
            #[allow(clippy::cast_possible_truncation)] // rows come from base, < u32::MAX
            let mut rows: Vec<VecId> = short_rows.iter().map(|&r| r as VecId).collect();
            // Ascending row order before scoring. The probe gathers by
            // cell, which scrambles rows; the codes array is 256 B per
            // row at dim 1024, so a scrambled 10k-row pass is 10k
            // random walks through 12 MB. Scoring measured 147ns/row
            // against a 40ns kernel - the cost is the memory walk, not
            // the arithmetic, and a sort is the cheapest way to ask
            // for it back.
            rows.sort_unstable();
            // An empty shortlist still mapped and probed: the route
            // ran, and reports zero candidates.
            return self
                .score_base_rows_quantized(query, &rows, k, rerank)
                .map(|(h, st)| (h, Some(st)));
        }
        let shortlist: Vec<u64> = short_rows
            .iter()
            .map(|&r| self.base.ids[r as usize])
            .collect();
        self.score_ids_quantized_stats(query, &shortlist, k, rerank)
    }

    /// The routed plan as it was before the marked probe: `s` materialised as
    /// rows and re-bucketed per query by [`IvfRouter::probe`].
    ///
    /// The reference the marked probe is checked against, kept as CODE and
    /// not as a recorded expectation: what has to agree is a SEQUENCE that a
    /// budget cuts, and a recorded one would only say the two agreed on the
    /// corpus it was recorded from.
    ///
    /// # Panics
    /// Panics without a router, or on a match set the base does not fully
    /// hold - neither is a routed plan, and a reference that quietly scanned
    /// instead would agree with anything.
    #[cfg(test)]
    pub(crate) fn search_filtered_routed_reference(
        &self,
        query: &[f32],
        s: &[u64],
        k: usize,
        rerank: usize,
    ) -> io::Result<Vec<(u64, f32)>> {
        let router = self.ivf.as_ref().expect("routed reference without a router");
        let s_rows: Vec<u64> = s
            .iter()
            .filter_map(|id| self.base.id_to_main_row.get(id).map(|&r| u64::from(r)))
            .collect();
        assert_eq!(s_rows.len(), s.len(), "reference: match set outside the base");
        let q = normalized(query);
        let short_rows = router.probe(&q, &s_rows, shortlist().max(rerank));
        self.score_routed_shortlist(query, &short_rows, k, rerank)
            .map(|(h, _)| h)
    }

    /// [`search_filtered_hybrid`](Self::search_filtered_hybrid) with what
    /// the planner did: the plan it chose ([`SearchPlan::ExactScan`] or
    /// [`SearchPlan::IvfRoute`]), the rows it scored, the f32 rows it read,
    /// and the phase times, the same [`SearchStats`] the telemetry counters
    /// were published from. `None` only when there was nothing to do: a
    /// `k` of zero, an empty match set, an index with no rows; a match set
    /// the index does not hold is looked up and reports zero candidates.
    ///
    /// # Errors
    /// I/O error if a re-rank read fails.
    pub fn search_filtered_hybrid_stats(
        &self,
        query: &[f32],
        s: &[u64],
        k: usize,
        rerank: usize,
    ) -> io::Result<(Vec<(u64, f32)>, Option<SearchStats>)> {
        /// Below this many matches, an exact scan of `s` is cheaper than the
        /// IVF route. The compiled default was measured BEFORE the sdot
        /// kernels made scanning 3,6x cheaper, and the demo's default filter
        /// lands at ~12,3k ids per shard - exactly on this edge, so the
        /// router never engaged and every filtered query paid the full scan.
        /// `SKEG_HYBRID_SCAN_MAX` overrides while the crossover is
        /// re-measured on current kernels.
        fn scan_max() -> usize {
            static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *V.get_or_init(|| {
                std::env::var("SKEG_HYBRID_SCAN_MAX")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(12_288)
            })
        }
        let shortlist = shortlist();
        if k == 0 || s.is_empty() || self.live_count == 0 {
            return Ok((Vec::new(), None));
        }
        #[cfg(all(test, not(feature = "bench-jemalloc")))]
        super::filtered_trace::record(|t| t.matches = s.len());
        // One record per search, here, after the plan's own phases are in;
        // a scan that scored nothing has no stats and publishes nothing.
        let published = |r: io::Result<(Vec<(u64, f32)>, Option<SearchStats>)>| {
            r.map(|(h, st)| {
                if let Some(st) = &st {
                    st.record();
                }
                (h, st)
            })
        };
        match &self.ivf {
            Some(router) if s.len() > scan_max() => {
                // Map external ids -> base rows (skip ids not in the base: delta
                // ids fall through to a direct scan of the whole `s`).
                // Timed: this pass and the routing below are O(|S|) and the
                // router cuts neither, which is what the end-to-end numbers
                // could not separate.
                //
                // Above the budget the pass writes one BIT per matching base
                // row instead of a u64 per match - the same lookups, a
                // fraction of the transient memory - and the router walks its
                // own member lists testing those bits instead of re-bucketing
                // `s` cell by cell, once per query, over a grouping that does
                // not change between queries. At or below the budget `probe`
                // hands `s` back unchanged, duplicates and arrival order
                // included, and a bitmap can carry neither: that case stays
                // on the rows.
                let budget = shortlist.max(rerank);
                let marking = s.len() > budget;
                let t_map = Instant::now();
                let mut marked = if marking {
                    vec![0u64; (self.base.main_n as usize).div_ceil(64)]
                } else {
                    Vec::new()
                };
                let mut s_rows: Vec<u64> = Vec::with_capacity(if marking { 0 } else { s.len() });
                let mut found = 0usize;
                let mut sorted_unique = true;
                let mut prev = 0u64;
                for (i, &id) in s.iter().enumerate() {
                    if i > 0 && id <= prev {
                        sorted_unique = false;
                    }
                    prev = id;
                    if let Some(&r) = self.base.id_to_main_row.get(&id) {
                        found += 1;
                        if marking {
                            marked[r as usize / 64] |= 1u64 << (r % 64);
                        } else {
                            s_rows.push(u64::from(r));
                        }
                    }
                }
                let map_ns = t_map.elapsed().as_nanos() as u64;
                // Every id, including the last: a match outside the base is a
                // match this route would silently drop, and the pass above
                // reads all of `s` rather than stopping once the budget could
                // be met.
                if found < s.len() {
                    #[cfg(all(test, not(feature = "bench-jemalloc")))]
                    super::filtered_trace::record(|t| {
                        t.plan = Some(super::filtered_trace::Plan::RoutedFallbackOutsideBase);
                        t.events.push(super::filtered_trace::Event::Plan);
                    });
                    // Some matches are outside the base (delta): can't route them
                    // reliably, so scan all of `s` exactly.
                    return published(self.score_ids_quantized_stats(query, s, k, rerank).map(
                        |(h, st)| {
                            (
                                h,
                                st.map(|mut st| {
                                    st.map_ns = map_ns;
                                    st
                                }),
                            )
                        },
                    ));
                }
                // NOTE (bounded, transient): a match that IS in the base but was
                // re-inserted into a run/delta is routed here by its stale base
                // vector, so an updated id whose new vector is a true top-k hit
                // can be dropped from the shortlist (recall only - surviving ids
                // are still scored against their newest vector by
                // score_ids_quantized). Self-heals at the next consolidate, which
                // folds runs/delta and rebuilds the router.
                let q = normalized(query);
                let t_route = Instant::now();
                let short_rows = match (marking && sorted_unique)
                    .then(|| router.probe_marked(&q, &marked, budget))
                    .flatten()
                {
                    Some(rows) => rows,
                    // A repeated id, an out-of-order one, or a router with no
                    // member lists: the bitmap collapses a repeat and loses
                    // the arrival order, and `probe` keeps both. Rare enough
                    // to pay a second pass for, and `probe` is the definition
                    // of the answer either way.
                    None => {
                        if marking {
                            s_rows = s
                                .iter()
                                .filter_map(|id| {
                                    self.base.id_to_main_row.get(id).map(|&r| u64::from(r))
                                })
                                .collect();
                        }
                        router.probe(&q, &s_rows, budget)
                    }
                };
                let route_ns = t_route.elapsed().as_nanos() as u64;
                #[cfg(all(test, not(feature = "bench-jemalloc")))]
                super::filtered_trace::record(|t| {
                    t.plan = Some(super::filtered_trace::Plan::Routed);
                    t.events.extend([super::filtered_trace::Event::Plan, super::filtered_trace::Event::Shortlist]);
                    t.shortlist = Some(short_rows.iter().map(|&r| self.base.ids[r as usize]).collect());
                });
                let routed = |r: io::Result<(Vec<(u64, f32)>, Option<SearchStats>)>| {
                    published(r.map(|(h, st)| {
                        (
                            h,
                            st.map(|mut st| {
                                st.plan = SearchPlan::IvfRoute;
                                st.map_ns = map_ns;
                                st.route_ns = route_ns;
                                st
                            }),
                        )
                    }))
                };
                routed(self.score_routed_shortlist(query, &short_rows, k, rerank))
            }
            _ => {
                #[cfg(all(test, not(feature = "bench-jemalloc")))]
                super::filtered_trace::record(|t| {
                    t.plan = Some(super::filtered_trace::Plan::Exact);
                    t.events.push(super::filtered_trace::Event::Plan);
                });
                published(self.score_ids_quantized_stats(query, s, k, rerank))
            }
        }
    }

    /// Range-filtered search: top-k nearest to `query` among base rows whose
    /// attribute (set via [`set_attr`](Self::set_attr)) is in `[lo, hi]`.
    ///
    /// Self-routing on the estimated match count (O(cells), from the zone-map,
    /// no attribute scan): a WIDE range takes the zone-map path
    /// ([`probe_range`](crate::ivf_router::IvfRouter::probe_range)) that never materialises the id
    /// set; a NARROW range materialises the matching ids and reuses
    /// [`search_filtered_hybrid`](Self::search_filtered_hybrid), whose own small-
    /// set path is already cheap. Both rerank through `score_ids_quantized`, so
    /// recall matches the filtered path. Requires a zone-map (attr + IVF router);
    /// without one it falls back to a full attribute scan + the filtered path.
    ///
    /// # Errors
    /// I/O error if a re-rank read fails.
    pub fn search_range(
        &self,
        query: &[f32],
        lo: u64,
        hi: u64,
        k: usize,
        rerank: usize,
    ) -> io::Result<Vec<(u64, f32)>> {
        /// Match-count crossover: above it, avoiding the id-set materialisation
        /// wins; below it, the filtered path's small-set scan is cheaper
        /// (measured ~= SHORTLIST, the router's candidate budget).
        const RANGE_MIN: usize = 4_096;
        let shortlist = shortlist();
        if k == 0 {
            return Ok(Vec::new());
        }
        let (Some(router), Some(attr)) = (&self.ivf, &self.attr) else {
            // No zone-map: fall back to a full scan into the filtered path.
            let s = self.ids_in_range(lo, hi);
            return self.search_filtered_hybrid(query, &s, k, rerank);
        };
        if router.estimate_range_count(lo, hi) >= RANGE_MIN {
            // Wide: zone-map path, no id set built.
            let q = normalized(query);
            let short_rows = router.probe_range(&q, lo, hi, attr, shortlist.max(rerank));
            let ids: Vec<u64> = short_rows
                .iter()
                .map(|&r| self.base.ids[r as usize])
                .collect();
            self.score_ids_quantized(query, &ids, k, rerank)
        } else {
            // Narrow: materialise the matching ids, reuse the filtered path.
            let s = self.ids_in_range(lo, hi);
            self.search_filtered_hybrid(query, &s, k, rerank)
        }
    }

    /// TEST/BENCH: the range planner's estimate and whether `search_range` would
    /// take the zone-map (wide) path. Not part of the stable API.
    #[doc(hidden)]
    #[must_use]
    pub fn debug_range_plan(&self, lo: u64, hi: u64) -> (usize, bool) {
        match &self.ivf {
            Some(r) => {
                let est = r.estimate_range_count(lo, hi);
                (est, est >= 4_096)
            }
            None => (0, false),
        }
    }

    /// Sorted external ids of base rows whose attribute is in `[lo, hi]`. O(base).
    /// Empty if no attribute column is set.
    fn ids_in_range(&self, lo: u64, hi: u64) -> Vec<u64> {
        let Some(attr) = &self.attr else {
            return Vec::new();
        };
        let mut s: Vec<u64> = attr
            .iter()
            .enumerate()
            .filter(|&(_, &a)| (lo..=hi).contains(&a))
            .map(|(row, _)| self.base.ids[row])
            .collect();
        s.sort_unstable();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vamana::tests::{fill_past_flush, random_vectors, row};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use crate::vamana::tests::brute_force;
    use crate::vamana::{VamanaConfig, VamanaIndex, entry_cache_enabled};

    #[test]
    fn search_recall_at_10() {
        let dim = 64;
        let n = 1000;
        let vectors = random_vectors(n, dim, 42);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());

        let mut rng = StdRng::seed_from_u64(777);
        let mut hits = 0;
        let mut total = 0;
        for _ in 0..50 {
            let query: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let want = brute_force(&vectors, dim, &query, 10);
            let got: Vec<u64> = index
                .search(&query, 10)
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            hits += got.iter().filter(|id| want.contains(id)).count();
            total += want.len();
        }
        let recall = hits as f64 / total as f64;
        assert!(
            recall >= 0.98,
            "Vamana recall@10 = {recall:.4} (target >= 0.98)"
        );
    }

    #[test]
    fn disk_search_recall_at_10() {
        let dim = 64;
        let n = 1000;
        let vectors = random_vectors(n, dim, 42);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());

        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        let disk = DiskVamanaIndex::open(tmp.path()).unwrap();

        let mut rng = StdRng::seed_from_u64(777);
        let mut hits = 0;
        let mut total = 0;
        for _ in 0..50 {
            let query: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let want = brute_force(&vectors, dim, &query, 10);
            let got: Vec<u64> = disk
                .search(&query, 10)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            hits += got.iter().filter(|id| want.contains(id)).count();
            total += want.len();
        }
        let recall = hits as f64 / total as f64;
        assert!(
            recall >= 0.95,
            "on-disk Vamana recall@10 = {recall:.4} (target >= 0.95)"
        );
    }

    // Filtered walk recall: against the exact top-10 over the matching subset
    // (the ground truth), the oversampled filtered walk recovers >= 0.90 at a
    // low-selectivity (~50%) filter, and never returns a non-matching id.
    #[test]
    fn disk_filtered_search_recall() {
        let dim = 64;
        let n = 1000;
        let vectors = random_vectors(n, dim, 42);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        let disk = DiskVamanaIndex::open(tmp.path()).unwrap();

        let matches = |id: u64| id % 2 == 0; // even ids, ~50% selectivity
        // A handful of matching ids spread across the set, used as walk seeds.
        let seeds: Vec<u64> = (0..n as u64)
            .filter(|&id| matches(id))
            .step_by(64)
            .collect();
        let mut rng = StdRng::seed_from_u64(777);
        let mut hits = 0;
        let mut total = 0;
        for _ in 0..50 {
            let query: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            // Ground truth: exact top-10 cosine over just the matching ids.
            let mut scored: Vec<(f32, u64)> = (0..n as u64)
                .filter(|&id| matches(id))
                .map(|id| (cosine_f32(&query, row(&vectors, id as u32, dim)), id))
                .collect();
            scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            let want: Vec<u64> = scored.iter().take(10).map(|&(_, id)| id).collect();

            let got: Vec<u64> = disk
                .search_filtered(&query, 10, 0, &matches, &seeds, 0.5)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            assert!(
                got.iter().all(|&id| matches(id)),
                "filtered walk returned a non-matching id"
            );
            hits += got.iter().filter(|id| want.contains(id)).count();
            total += want.len();
        }
        let recall = hits as f64 / total as f64;
        assert!(
            recall >= 0.90,
            "filtered walk recall@10 = {recall:.4} (target >= 0.90)"
        );
    }

    #[test]
    fn disk_search_finds_exact_match() {
        let dim = 48;
        let n = 500;
        let vectors = random_vectors(n, dim, 7);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        let disk = DiskVamanaIndex::open(tmp.path()).unwrap();

        let query = row(&vectors, 222, dim).to_vec();
        let hits = disk.search(&query, 5).unwrap();
        assert_eq!(hits[0].0, 222, "exact match must rank first after re-rank");
        assert!((hits[0].1 - 1.0).abs() < 1e-4);
    }

    #[test]
    fn search_finds_exact_match() {
        let dim = 16;
        let n = 400;
        let vectors = random_vectors(n, dim, 7);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());
        // Query equal to stored vector #137 must return it at cosine ~1.
        let query = row(&vectors, 137, dim).to_vec();
        let hits = index.search(&query, 5);
        assert_eq!(hits[0].0, 137, "exact match must rank first");
        assert!(
            (hits[0].1 - 1.0).abs() < 1e-4,
            "self-cosine ~1, got {}",
            hits[0].1
        );
    }

    #[test]
    fn disk_open_with_pq_tier_searches() {
        // dim divisible by m. The PQ tier drives the walk; the f32 re-rank
        // then puts an exact-match query (a corpus vector, cosine 1.0) top-1.
        let dim = 64;
        let n = 1500;
        let vectors = random_vectors(n, dim, 7);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();

        let disk =
            DiskVamanaIndex::open_with_tier(tmp.path(), QuantKind::Pq { m: 16, k: 64 }).unwrap();
        assert_eq!(disk.len(), n);

        let probes: Vec<usize> = (0..n).step_by(50).collect();
        let hits = probes
            .iter()
            .filter(|&&q| {
                let top = disk.search(row(&vectors, q as u32, dim), 1).unwrap();
                top.first().map(|&(id, _)| id) == Some(q as u64)
            })
            .count();
        assert!(
            hits + 2 >= probes.len(),
            "PQ-tier walk found {hits}/{} exact matches",
            probes.len()
        );
    }

    #[test]
    fn disk_open_with_turboquant_tier_searches() {
        // Same shape as the PQ tier integration test, but the walk is driven
        // by the TurboQuant proxy (4-bit). Top-1 still recovers exact matches
        // for corpus vectors after the f32 re-rank.
        let dim = 64;
        let n = 1500;
        let vectors = random_vectors(n, dim, 7);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors.clone(), ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();

        for bits in [1u8, 2, 4] {
            let disk = DiskVamanaIndex::open_with_tier(tmp.path(), QuantKind::TurboQuant { bits })
                .unwrap();
            assert_eq!(disk.len(), n);
            let probes: Vec<usize> = (0..n).step_by(50).collect();
            let hits = probes
                .iter()
                .filter(|&&q| {
                    let top = disk.search(row(&vectors, q as u32, dim), 1).unwrap();
                    top.first().map(|&(id, _)| id) == Some(q as u64)
                })
                .count();
            // Allow 3 misses across 30 probes for the 1-bit tier (the
            // coarsest); 4-bit lands near-perfect.
            let allow = if bits == 1 { 3 } else { 2 };
            assert!(
                hits + allow >= probes.len(),
                "TurboQuant {bits}-bit walk found {hits}/{} exact matches",
                probes.len()
            );
        }
    }

    #[test]
    fn disk_flush_builds_a_run_and_stays_searchable() {
        let (dim, n) = (16, 5000); // > FLUSH (4096): one flush fires
        let tmp = tempfile::TempDir::new().unwrap();
        let mut disk = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        let vectors = fill_past_flush(&mut disk, n, dim);

        assert!(!disk.runs.is_empty(), "a flush must have built a run");
        assert!(disk.delta.len() < 4096, "L0 stayed bounded after flushing");
        assert_eq!(disk.len(), n, "every inserted vector is live");
        let q = &vectors[100 * dim..101 * dim];
        assert_eq!(
            disk.search(q, 1).unwrap()[0].0,
            100,
            "a flushed vector is its own NN"
        );
    }

    #[test]
    fn disk_empty_index_searches_empty() {
        let tmp = tempfile::TempDir::new().unwrap();
        let disk = DiskVamanaIndex::create_empty(tmp.path(), 8, 64).unwrap();
        assert!(disk.is_empty());
        assert_eq!(disk.len(), 0);
        assert!(disk.search(&[0.0; 8], 5).unwrap().is_empty());
        assert!(disk.get(123).unwrap().is_none());
    }

    #[test]
    fn search_k_larger_than_n_is_clamped() {
        let dim = 24;
        let vectors = random_vectors(10, dim, 4);
        let ids: Vec<u64> = (0..10u64).collect();
        let index = VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default());
        let hits = index.search(&vec![0.2f32; dim], 100);
        assert!(hits.len() <= 10, "k > n returns at most n results");
    }

    /// The seeds each slot of the entry cache names, as ids of the base the
    /// index holds now.
    fn seeded_ids(idx: &DiskVamanaIndex) -> Vec<(u16, Vec<u64>)> {
        let cache = idx.entry_cache.as_ref().expect("entry cache").lock().unwrap();
        cache
            .slots
            .iter()
            .flatten()
            .map(|(sketch, rows)| (*sketch, rows.iter().map(|&r| idx.base.ids[r as usize]).collect()))
            .collect()
    }

    /// A base swap keeps the entry cache, each slot's seeds remapped to the
    /// rows their ids have in the new base; an id deleted meanwhile is never a
    /// seed again. Through the inline fold (which reopens the index) and the
    /// off-thread one (begin, build, finish: the server's).
    #[test]
    fn the_entry_cache_follows_its_ids_across_a_base_swap() {
        if !entry_cache_enabled() {
            return;
        }
        for off_thread in [false, true] {
            entry_cache_follows_its_ids(off_thread);
        }
    }

    fn entry_cache_follows_its_ids(off_thread: bool) {
        let dim = 16;
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, QuantKind::TurboQuant { bits: 2 }).unwrap();
        for (i, v) in random_vectors(3000, dim, 81).chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        for q in random_vectors(64, dim, 82).chunks_exact(dim) {
            idx.search(q, 10).unwrap();
        }
        let before = seeded_ids(&idx);
        assert!(!before.is_empty(), "fixture: the queries filled the cache");
        let gone = before[0].1[0];
        idx.delete(gone).unwrap();
        // New rows ahead of the old ones in the new base's order shift every row.
        for (i, v) in random_vectors(500, dim, 83).chunks_exact(dim).enumerate() {
            idx.insert(10_000 + i as u64, v).unwrap();
        }
        if off_thread {
            let job = idx.consolidate_begin().unwrap().expect("rows to fold");
            let built = job.build(tmp.path()).unwrap();
            idx.consolidate_finish(built).unwrap().expect_clean();
        } else {
            idx.consolidate().unwrap().expect_clean();
        }
        let after: std::collections::HashMap<u16, Vec<u64>> = seeded_ids(&idx).into_iter().collect();
        for (sketch, ids) in &before {
            let kept: Vec<u64> = ids.iter().copied().filter(|&id| id != gone).collect();
            if kept.is_empty() {
                assert!(!after.contains_key(sketch), "slot {sketch} kept with no live seed (off-thread {off_thread})");
            } else {
                assert_eq!(after.get(sketch), Some(&kept), "slot {sketch} after the swap (off-thread {off_thread})");
            }
        }
        assert!(after.values().all(|ids| !ids.contains(&gone)), "a deleted id seeds again");
    }

    /// The recall the carried entry cache buys right after a base swap (MS80's
    /// churn: three swaps): GloVe 100k from `SKEG_B7_DATA`, two thirds built,
    /// the 200 queries run once to fill the cache, then per cycle a ninth more
    /// rows and a fold; right after each, recall@10 at L 100 with the cache
    /// carried and with it emptied, against the exact truth of the rows then
    /// live. Ignored without `SKEG_B7_DATA` and `SKEG_B7_RESULT`.
    #[test]
    #[ignore = "measurement: needs SKEG_B7_DATA and SKEG_B7_RESULT"]
    fn entry_cache_carry_recall_after_swaps() {
        let dir = std::path::PathBuf::from(std::env::var("SKEG_B7_DATA").expect("SKEG_B7_DATA"));
        let out = std::env::var("SKEG_B7_RESULT").expect("SKEG_B7_RESULT");
        if !entry_cache_enabled() {
            return;
        }
        let read = |f: &str| -> Vec<f32> {
            std::fs::read(dir.join(f)).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let (x, q) = (read("corpus.f32"), read("queries.f32"));
        let dim = 104;
        let n = x.len() / dim;
        let nq = q.len() / dim;
        let row = |i: usize| &x[i * dim..(i + 1) * dim];
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 64, QuantKind::TurboQuant { bits: 2 }).unwrap();
        let start = 2 * n / 3;
        for i in 0..start {
            idx.insert(i as u64, row(i)).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        let qrow = |j: usize| &q[j * dim..(j + 1) * dim];
        for j in 0..nq {
            idx.search_with_l(qrow(j), 10, 100).unwrap();
        }
        let mut live = start;
        let mut cycles = Vec::new();
        for c in 0..3 {
            let next = (live + (n - start) / 3).min(n);
            for i in live..next {
                idx.insert(i as u64, row(i)).unwrap();
            }
            live = next;
            idx.consolidate().unwrap().expect_clean();
            let truth: Vec<Vec<u64>> = (0..nq)
                .map(|j| {
                    let mut all: Vec<(f32, u64)> = (0..live).map(|i| (skeg_simd::cosine_f32(qrow(j), row(i)), i as u64)).collect();
                    all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                    all.into_iter().take(10).map(|(_, i)| i).collect()
                })
                .collect();
            let recall = |idx: &DiskVamanaIndex| -> f64 {
                let hit: usize = (0..nq)
                    .map(|j| idx.search_with_l(qrow(j), 10, 100).unwrap().iter().filter(|(id, _)| truth[j].contains(id)).count())
                    .sum();
                hit as f64 / (nq * 10) as f64
            };
            let carried: Vec<_> = idx.entry_cache.as_ref().unwrap().lock().unwrap().slots.clone();
            let filled = carried.iter().flatten().count();
            let with_cache = recall(&idx);
            let after_carried: Vec<_> = idx.entry_cache.as_ref().unwrap().lock().unwrap().slots.clone();
            idx.entry_cache.as_ref().unwrap().lock().unwrap().slots.iter_mut().for_each(|s| *s = None);
            let emptied = recall(&idx);
            // The next cycle continues with the carried policy's cache.
            idx.entry_cache.as_ref().unwrap().lock().unwrap().slots = after_carried;
            cycles.push(format!("{{\"cycle\": {c}, \"live\": {live}, \"carried_slots\": {filled}, \"recall_carried\": {with_cache:.4}, \"recall_emptied\": {emptied:.4}}}"));
        }
        std::fs::write(out, format!("[{}]\n", cycles.join(",\n"))).unwrap();
    }

    /// Rows put under one base epoch are not served under another.
    #[test]
    fn an_entry_cache_of_another_base_epoch_is_not_used() {
        let mut cache = super::super::EntrySlotCache::new();
        cache.put(7, SmallVec::from_slice(&[1, 2]), 3);
        assert_eq!(cache.get(7, 3).map(|r| r.to_vec()), Some(vec![1, 2]));
        assert_eq!(cache.get(7, 4), None, "rows of epoch 3 served under 4");
        cache.put(9, SmallVec::from_slice(&[5]), 4);
        assert_eq!(cache.get(7, 4), None, "a new epoch's put kept the old rows");
    }

    /// What a fold keeps across a base swap is the seeds' ids, not the base's.
    #[test]
    fn a_carried_entry_cache_keeps_only_its_seeds_ids() {
        let mut cache = super::super::EntrySlotCache::new();
        cache.put(7, SmallVec::from_slice(&[1, 998]), 3);
        let ids: Vec<u64> = (0..1000).map(|r| 5000 + r).collect();
        let seeds = super::super::ivf::entry_seed_ids(&cache, &ids, 3);
        assert_eq!(seeds.len(), 1);
        assert_eq!((seeds[0].1, seeds[0].2.to_vec()), (7, vec![5001, 5998]));
        assert!(super::super::ivf::entry_seed_ids(&cache, &ids, 4).is_empty(), "another epoch's rows read as seeds");
    }

    /// A repeated query must hit the semantic entry cache and return the
    /// same results it returned cold.
    #[test]
    fn entry_cache_seeds_repeat_queries_without_changing_results() {
        let dim = 16;
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            tmp.path(),
            dim,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        for (i, v) in random_vectors(3000, dim, 77).chunks_exact(dim).enumerate() {
            idx.insert(i as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        if !entry_cache_enabled() {
            return; // the suite also runs with SKEG_ENTRY_CACHE=0
        }
        let q: Vec<f32> = random_vectors(1, dim, 78);
        let hits0 = skeg_telemetry::counter_value(skeg_telemetry::Counter::EntryCacheHits);
        let cold = idx.search(&q, 10).unwrap();
        let warm = idx.search(&q, 10).unwrap();
        assert_eq!(
            cold.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            warm.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
            "seeded results differ from cold results"
        );
        assert!(
            skeg_telemetry::counter_value(skeg_telemetry::Counter::EntryCacheHits) > hits0,
            "the repeat query never hit the entry cache"
        );
    }
}

/// The routed plan, driven through the public planner on a base large enough
/// for the planner to choose it.
///
/// The crossover is 12,288 matches: a fixture below it measures the scan path
/// however carefully it is written, and a helper that repeats the planner's
/// own condition measures the helper. Graph quality is irrelevant here - a
/// routed plan scores a shortlist and never walks the graph - so the build is
/// as cheap as the config allows.
#[cfg(test)]
mod routed_plan {
    use super::super::{DiskVamanaIndex, SearchPlan, VamanaConfig, VamanaIndex};

    const DIM: usize = 8;

    fn vector(r: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..DIM)
            .map(|j| (((r * 131 + j * 977) % 1000) as f32) / 1000.0 - 0.5)
            .collect();
        let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        v.iter_mut().for_each(|x| *x /= nrm);
        v
    }

    /// `n` rows under ids that are NOT the row numbers, plus a router. The
    /// returned ids are sorted: the match set a filter hands the planner.
    fn routed_index(dir: &std::path::Path, n: usize) -> (DiskVamanaIndex, Vec<u64>) {
        let vectors: Vec<f32> = (0..n).flat_map(vector).collect();
        // Distinct, and in an order unrelated to the rows, so an order that
        // came from the rows instead of the ids is visible.
        let ids: Vec<u64> = (0..n as u64).map(|r| (r * 7919) % 1_000_003).collect();
        let cfg = VamanaConfig {
            r: 8,
            l_build: 16,
            ..VamanaConfig::default()
        };
        VamanaIndex::build(vectors, ids.clone(), DIM, &cfg)
            .save(dir)
            .unwrap();
        let mut idx = DiskVamanaIndex::open(dir).unwrap();
        idx.build_ivf(64, 3).unwrap().expect_clean();
        let mut sorted = ids;
        sorted.sort_unstable();
        (idx, sorted)
    }

    /// Same answers as the probe this replaced, through the real planner.
    #[test]
    fn the_routed_plan_answers_what_the_old_probe_answered() {
        let tmp = tempfile::TempDir::new().unwrap();
        // Above the 12,288 crossover, so the planner routes rather than scans.
        let (idx, s) = routed_index(tmp.path(), 13_000);
        for k in [1usize, 10, 100] {
            for query_seed in [3usize, 500_001] {
                let q = vector(query_seed);
                let (got, stats) = idx.search_filtered_hybrid_stats(&q, &s, k, k * 8).unwrap();
                assert_eq!(
                    stats.expect("a routed plan has stats").plan,
                    SearchPlan::IvfRoute,
                    "the fixture stopped measuring the routed plan"
                );
                let want = idx.search_filtered_routed_reference(&q, &s, k, k * 8).unwrap();
                assert_eq!(got, want, "k={k} seed={query_seed}");
                assert_eq!(got.len(), k.min(s.len()));
            }
        }
    }

    /// One match the base does not hold - the last one - and the whole plan
    /// changes. The membership pass therefore reads all of `s` and does not
    /// stop once the budget could be met: a delta id routed by a base row it
    /// does not have is an answer about another vector.
    #[test]
    fn a_match_outside_the_base_is_scanned_not_routed() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (idx, s) = routed_index(tmp.path(), 13_000);
        let q = vector(29);
        let mut with_stranger = s.clone();
        with_stranger.push(u64::MAX);
        let (_, stats) = idx
            .search_filtered_hybrid_stats(&q, &with_stranger, 10, 80)
            .unwrap();
        assert_eq!(
            stats.expect("a scan that scored something has stats").plan,
            SearchPlan::ExactScan,
            "routed a match set the base does not hold"
        );
    }

    /// The bitmap covers BASE ROWS, not live records.
    ///
    /// A delete leaves its row in the base - that is what a delete patch is
    /// for later - so a bitmap sized on the live count is short by every
    /// deletion, and the rows past the end are the high ones: the last cells
    /// of the base, silently or fatally.
    #[test]
    fn the_bitmap_is_sized_on_the_base_and_not_on_what_is_live() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, s) = routed_index(tmp.path(), 13_000);
        // Delete the ids on the LOWEST rows, so the match set still reaches
        // the highest ones.
        let gone: Vec<u64> = idx.base.ids[..200].to_vec();
        for id in &gone {
            idx.delete(*id).unwrap();
        }
        let rest: Vec<u64> = s.iter().copied().filter(|id| !gone.contains(id)).collect();
        assert!(rest.len() > super::shortlist(), "still a routed plan");
        let q = vector(31);
        let got = idx.search_filtered_hybrid(&q, &rest, 10, 80).unwrap();
        let want = idx.search_filtered_routed_reference(&q, &rest, 10, 80).unwrap();
        assert_eq!(got, want);
        assert!(
            got.iter().all(|(id, _)| !gone.contains(id)),
            "a deleted id came back"
        );
    }

    /// A match set with repeats, or out of order, is outside what a bitmap
    /// carries: it collapses the repeat and loses the arrival order, and the
    /// old probe keeps both. The planner has to notice and hand those back to
    /// it - silently collapsing them would change answers for any caller
    /// whose filter does not produce a strictly increasing set.
    #[test]
    fn a_repeated_or_unsorted_match_set_keeps_the_old_probe() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (idx, s) = routed_index(tmp.path(), 13_000);
        let k = 10;
        let q = vector(11);

        // Repeats: every id once, then the first two thousand again.
        let mut repeated = s.clone();
        repeated.extend_from_slice(&s[..2_000]);
        repeated.sort_unstable();
        // Out of order: the same set, descending.
        let mut descending = s.clone();
        descending.reverse();

        for (label, input) in [("repeated", &repeated), ("descending", &descending)] {
            let got = idx.search_filtered_hybrid(&q, input, k, k * 8).unwrap();
            let want = idx
                .search_filtered_routed_reference(&q, input, k, k * 8)
                .unwrap();
            assert_eq!(got, want, "{label}");
        }

        // And the distinction is not academic: the marked probe on the same
        // input does NOT produce the reference's shortlist, which is why the
        // planner has to check rather than assume.
        let router = idx.ivf.as_ref().unwrap();
        let mut marked = vec![0u64; (idx.base.main_n as usize).div_ceil(64)];
        for id in &repeated {
            let r = idx.base.id_to_main_row[id] as usize;
            marked[r / 64] |= 1u64 << (r % 64);
        }
        let budget = super::shortlist().max(k * 8);
        let rows: Vec<u64> = repeated
            .iter()
            .map(|id| u64::from(idx.base.id_to_main_row[id]))
            .collect();
        assert_ne!(
            router.probe_marked(&super::normalized(&q), &marked, budget),
            Some(router.probe(&super::normalized(&q), &rows, budget)),
            "the two agree here, so the fallback proves nothing"
        );
    }
}
