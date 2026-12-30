// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Coarse IVF router: the "cells" branch of the hybrid filtered search. A cheap
//! k-means partition (a few thousand centroids, no per-vector graph) that turns a
//! sparse filtered search from "score every match" (O(|S|)) into "score only the
//! matches in the query-nearest cells that CONTAIN matches" - sub-linear scoring.
//!
//! It is a smart candidate NARROWER, not a full index: given the filter's sorted
//! matching id list `s`, [`probe`](IvfRouter::probe) returns a shortlist ⊂ s that
//! the caller then proxy-scores + f32-reranks (reusing `score_ids_quantized`).
//!
//! Predicate-aware by construction: it ranks the cells that actually hold `s`
//! members (bucketed from `s`, O(|s|) cheap lookups), not the globally nearest
//! cells - so a filter whose matches cluster AWAY from the query is still found
//! (validated: correlated 1% recall 0.69 -> ~1.0 vs query-centric probing).

use crate::Space;
use ahash::AHashMap;
use rayon::prelude::*;

/// A coarse k-means partition + per-vector cell assignment. RAM-resident and
/// small: `n_cells * dim` f32 centroids + one u32 per vector.
pub struct IvfRouter {
    centroids: Vec<f32>, // n_cells * dim, row-major
    dim: usize,
    /// The space cells are ranked and rows grouped in.
    space: Space,
    n_cells: usize,
    /// Cell id for each vector row (index = vector row).
    cell_of: Vec<u32>,
    /// Optional zone-map over a u64 attribute (see [`set_zonemap`]). RAM-only,
    /// not serialised: rebuilt from the attribute column on load.
    zone: Option<ZoneMap>,
    /// The rows of each cell, ordered within a cell by external id. RAM-only,
    /// not serialised: attached from the base ids when the router is
    /// installed, and gone with the router when the base is replaced.
    members: Option<CellMembers>,
}

/// The rows of each cell in CSR layout, ordered WITHIN a cell by external id.
///
/// [`IvfRouter::probe`] re-derives this per query by bucketing `s`: a hash
/// lookup per match and a `Vec` per touched cell, every query, over a
/// grouping that does not change between them. This is that grouping, paid
/// once per base.
///
/// The order within a cell is not decoration. `probe` keeps the order `s`
/// arrived in, and `s` arrives sorted by external id; a member list in the
/// same order is what makes the two produce the same candidate sequence
/// rather than the same candidate SET.
struct CellMembers {
    /// `n_cells + 1` prefix offsets into `rows`.
    offsets: Vec<u32>,
    /// Base rows grouped by cell, ascending external id within a cell.
    rows: Vec<u32>,
}

impl CellMembers {
    /// Counting sort into cells, then each cell by external id. O(n) plus
    /// the per-cell sorts; one pass over the base, not one per query.
    #[allow(clippy::cast_possible_truncation)] // rows are u32 by construction
    fn build(cell_of: &[u32], n_cells: usize, ids: &[u64]) -> Self {
        let mut offsets = vec![0u32; n_cells + 1];
        for &c in cell_of {
            offsets[c as usize + 1] += 1;
        }
        for c in 0..n_cells {
            offsets[c + 1] += offsets[c];
        }
        let mut fill = offsets.clone();
        let mut rows = vec![0u32; cell_of.len()];
        for (r, &c) in cell_of.iter().enumerate() {
            rows[fill[c as usize] as usize] = r as u32;
            fill[c as usize] += 1;
        }
        for c in 0..n_cells {
            rows[offsets[c] as usize..offsets[c + 1] as usize]
                .sort_unstable_by_key(|&r| ids[r as usize]);
        }
        Self { offsets, rows }
    }

    fn cell(&self, c: usize) -> &[u32] {
        &self.rows[self.offsets[c] as usize..self.offsets[c + 1] as usize]
    }

    fn heap_bytes(&self) -> usize {
        self.rows.capacity() * 4 + self.offsets.capacity() * 4
    }
}

/// Per-cell min/max of a u64 attribute plus a cell->rows inverted index. Lets a
/// range query skip whole cells whose `[min,max]` misses the query range, without
/// materialising a match id-set. Opaque numeric column: the router never
/// interprets it (time, importance score, ... are all just u64 to it).
struct ZoneMap {
    min: Vec<u64>,          // per cell; u64::MAX for an empty cell
    max: Vec<u64>,          // per cell; u64::MIN for an empty cell
    members: Vec<Vec<u64>>, // per cell, the rows it holds
}

impl ZoneMap {
    fn heap_bytes(&self) -> usize {
        self.min.capacity() * 8
            + self.max.capacity() * 8
            + self.members.capacity() * std::mem::size_of::<Vec<u64>>()
            + self.members.iter().map(|m| m.capacity() * 8).sum::<usize>()
    }
}

#[cfg(test)]
thread_local! {
    /// Bits tested by [`IvfRouter::probe_marked`] on this thread since the
    /// last read. The budget is a ceiling on the OUTPUT; this is what says
    /// the walk stopped when the output was full, instead of reading the
    /// rest of a cell to find out there was nothing more in it.
    static BIT_TESTS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Bits tested since the last call, and reset.
#[cfg(test)]
pub(crate) fn bit_tests_taken() -> u64 {
    BIT_TESTS.with(|n| n.replace(0))
}

/// The largest squared norm of a centroid read from a file.
const MAX_CENTROID_SQUARED_NORM: f64 = f32::MAX as f64 / 2.0;

/// Whether every centroid of `dim` read from a file can be scored, on any kernel.
///
/// A checksum says the bytes are the ones written, not that a cosine can use
/// them. A squared norm past `f32` gives a NaN score or a zero one, in silence:
/// the IVF probe ranks with `total_cmp`, which puts NaN above every real score,
/// so that cell is read first and spends the budget; placement compares with `>`,
/// and a row goes to a shard nobody will look for it on. NaN and infinite
/// components are refused by the same check.
///
/// Not asked of an `f32` sum: each kernel adds these squares in its own order and
/// lanes, and rounding carries a sum over `f32::MAX` in one order and not in
/// another. Summed in `f64` and held under half of it, every order stays finite:
/// `k` additions round by less than `(1 + 2^-24)^k`, below 2 for any `dim` under
/// 2^23.
#[must_use]
pub fn centroids_admitted(centroids: &[f32], dim: usize) -> bool {
    dim != 0
        && !centroids.chunks_exact(dim).any(|c| {
            let squared = squared_norm(c);
            squared.is_nan() || squared > MAX_CENTROID_SQUARED_NORM
        })
}

fn squared_norm(c: &[f32]) -> f64 {
    c.iter().map(|&x| f64::from(x) * f64::from(x)).sum()
}

/// Bring a trained centroid within [`MAX_CENTROID_SQUARED_NORM`], so the next
/// open adopts what training writes.
///
/// A centroid is the mean of rows as stored, which are as long as the server
/// admits. Only its direction counts for a cosine, so one positive factor over
/// every component keeps the score up to rounding. A centroid within the limit
/// keeps its bits. The target is half the limit, so that rounding a component to
/// `f32` cannot carry the result back over it. A NaN or infinite component is
/// left as it is: no factor repairs it, and the file is refused.
fn bound_centroid(centroid: &mut [f32]) {
    let squared = squared_norm(centroid);
    if !squared.is_finite() || squared <= MAX_CENTROID_SQUARED_NORM {
        return;
    }
    let factor = (MAX_CENTROID_SQUARED_NORM / 2.0 / squared).sqrt();
    for x in centroid {
        *x = (f64::from(*x) * factor) as f32;
    }
}

/// The parts k-means sums its sample in, whatever the pool: one partial sum
/// of every centroid each.
pub(crate) const KMEANS_PARTS: usize = 16;

impl IvfRouter {
    /// The space cells are ranked in.
    #[cfg(test)]
    pub(crate) fn space(&self) -> Space {
        self.space
    }

    /// A sensible cell count for `n` vectors: ~√n, clamped to [64, 65536].
    #[must_use]
    pub fn cells_for(n: usize) -> usize {
        (n as f64).sqrt().round().clamp(64.0, 65536.0) as usize
    }

    /// Build the router over `n` row-major unit vectors read via `row`. Runs
    /// `iters` Lloyd iterations (cosine assignment) seeded from evenly-spaced
    /// samples, then assigns every vector to its nearest centroid.
    ///
    /// # Panics
    /// Panics if `n == 0` or `dim == 0`.
    #[must_use]
    pub fn build(
        data: &[f32],
        n: u32,
        dim: usize,
        n_cells: usize,
        iters: usize,
        space: Space,
    ) -> Self {
        assert!(n > 0 && dim > 0, "ivf build needs vectors");
        assert_eq!(data.len(), n as usize * dim, "data/n/dim mismatch");
        let row = |r: usize| &data[r * dim..r * dim + dim];
        Self::build_from(row, n, dim, n_cells, iters, space)
    }

    /// [`build`](Self::build) over rows read in place.
    pub(crate) fn build_from<'a>(
        vec_at: impl Fn(usize) -> &'a [f32] + Sync,
        n: u32,
        dim: usize,
        n_cells: usize,
        iters: usize,
        space: Space,
    ) -> Self {
        let n_cells = n_cells.min(n as usize).max(1);
        // k-means on a bounded SAMPLE (Lloyd iters); a full-corpus refit adds
        // little for coarse routing and would dominate the build. The final
        // assignment (below) still covers every vector.
        let sample: usize = (n as usize).min(50_000).max(n_cells);
        let sstep = (n as usize / sample).max(1);
        let step = (n as usize / n_cells).max(1);
        let mut cent = vec![0.0f32; n_cells * dim];
        for c in 0..n_cells {
            cent[c * dim..c * dim + dim].copy_from_slice(vec_at((c * step) % n as usize));
            bound_centroid(&mut cent[c * dim..c * dim + dim]);
        }
        for _ in 0..iters {
            // Parallel assign+accumulate over the sample, in a fixed number of
            // parts summed in order: float sums that followed the pool's split
            // would give another router on another pool.
            let part = sample.div_ceil(KMEANS_PARTS);
            let partial: Vec<(Vec<f32>, Vec<u32>)> = (0..KMEANS_PARTS)
                .into_par_iter()
                .map(|p| {
                    let mut s = vec![0.0f32; n_cells * dim];
                    let mut cnt = vec![0u32; n_cells];
                    for si in (p * part).min(sample)..((p + 1) * part).min(sample) {
                        let v = vec_at((si * sstep) % n as usize);
                        let c = nearest(space, &cent, n_cells, dim, v);
                        for j in 0..dim {
                            s[c * dim + j] += v[j];
                        }
                        cnt[c] += 1;
                    }
                    (s, cnt)
                })
                .collect();
            let mut sums = vec![0.0f32; n_cells * dim];
            let mut counts = vec![0u32; n_cells];
            for (s, cnt) in partial {
                for i in 0..n_cells * dim {
                    sums[i] += s[i];
                }
                for c in 0..n_cells {
                    counts[c] += cnt[c];
                }
            }
            for c in 0..n_cells {
                if counts[c] > 0 {
                    let inv = 1.0 / counts[c] as f32;
                    for j in 0..dim {
                        cent[c * dim + j] = sums[c * dim + j] * inv;
                    }
                    bound_centroid(&mut cent[c * dim..c * dim + dim]);
                }
            }
        }
        // Final assignment of EVERY vector, in parallel.
        let cell_of: Vec<u32> = (0..n as usize)
            .into_par_iter()
            .map(|r| nearest(space, &cent, n_cells, dim, vec_at(r)) as u32)
            .collect();
        Self {
            centroids: cent,
            dim,
            space,
            n_cells,
            cell_of,
            zone: None,
            members: None,
        }
    }

    /// vector rows here). Returns a shortlist ⊂ s: the `s` members that live in
    /// the query-nearest cells CONTAINING `s`, gathered until `budget` is reached.
    /// The caller proxy-scores + reranks the shortlist. Falls back to all of `s`
    /// if `budget >= |s|`.
    #[must_use]
    pub fn probe(&self, query: &[f32], s: &[u64], budget: usize) -> Vec<u64> {
        if s.len() <= budget {
            return s.to_vec();
        }
        let (by_cell, cells) = self.ranked_cells(query, s);
        // Gather members from the nearest S-cells, up to the budget and no
        // further. The budget is a CEILING, not a checkpoint: taking a whole
        // cell and then testing the total lets one cell decide the answer's
        // size, and a cell of ten thousand rows against a budget of a hundred
        // hands the caller ten thousand to proxy-score and rerank. Every row
        // past the ceiling is work the caller did not ask for, and a recall
        // measured under it is a measure of some other budget.
        //
        // Within a cell the rows are not ranked - the ranking is over cells -
        // so the cut keeps the order `s` ARRIVED IN. That is the caller's
        // order, not a property this router imposes: the contract above asks
        // for a sorted `s`, and a caller that passes one gets the lowest ids
        // of the cell. Either way the function is deterministic in its
        // inputs, which is what the shortlist has to be.
        let mut out: Vec<u64> = Vec::with_capacity(budget);
        for c in cells {
            let room = budget - out.len();
            let members = &by_cell[&c];
            if members.len() >= room {
                out.extend_from_slice(&members[..room]);
                break;
            }
            out.extend_from_slice(members);
        }
        out
    }

    /// The members of `s` bucketed by cell, and those cells nearest-first:
    /// the order [`probe`](Self::probe) gathers in.
    pub(crate) fn ranked_cells(
        &self,
        query: &[f32],
        s: &[u64],
    ) -> (AHashMap<u32, Vec<u64>>, Vec<u32>) {
        // Bucket s into the cells that hold it (O(|s|) cheap lookups).
        let mut by_cell: AHashMap<u32, Vec<u64>> = AHashMap::new();
        for &id in s {
            let c = self.cell_of[id as usize];
            by_cell.entry(c).or_default().push(id);
        }
        // Rank the S-cells by query-centroid cosine (highest = nearest).
        let mut cells: Vec<(f32, u32)> = by_cell
            .keys()
            .map(|&c| {
                let ce = &self.centroids[c as usize * self.dim..c as usize * self.dim + self.dim];
                (self.space.similarity(query, ce), c)
            })
            .collect();
        // Score descending, then cell id ascending. Without the second key
        // two equidistant cells are ordered by whatever `sort_unstable`
        // happened to do with rows a hash map happened to hand over in some
        // order, and the shortlist - hence the answer - changes between runs
        // on identical input. A tie has no right answer; it has to have a
        // FIXED one.
        cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        (by_cell, cells.into_iter().map(|(_, c)| c).collect())
    }

    /// Attach the per-cell member lists for the base this router describes.
    /// `ids` are the base external ids in row order. Called once, before the
    /// router is published, by the engine's single install helper.
    ///
    /// # Panics
    /// Panics if `ids` does not have one entry per routed row: a router and a
    /// base of different lengths describe different data, and the lists would
    /// order rows by another base's ids.
    pub(crate) fn attach_members(&mut self, ids: &[u64]) {
        assert_eq!(ids.len(), self.cell_of.len(), "router/base rows mismatch");
        self.members = Some(CellMembers::build(&self.cell_of, self.n_cells, ids));
    }

    /// [`probe`](Self::probe) without the per-query bucketing: `marked` holds
    /// one bit per base row, set for the rows of the match set, and every cell
    /// is walked in its stored order testing bits. Same candidate SEQUENCE,
    /// for a match set the caller marked in ascending external-id order with
    /// no duplicates - the contract `probe` already asks of `s`, checked by
    /// the caller in the pass that fills the bitmap.
    ///
    /// `None` if no member lists are attached: the caller falls back to
    /// [`probe`](Self::probe).
    ///
    /// The cost moves rather than disappearing: `probe` pays a hash lookup
    /// and a push per match and ranks only the cells that hold one, this
    /// ranks every cell and pays a bit test per member of the cells it
    /// reaches. It wins where the budget is spent long before the cells run
    /// out, which is the regime the shortlist ceiling puts every large
    /// filtered query in.
    pub(crate) fn probe_marked(
        &self,
        query: &[f32],
        marked: &[u64],
        budget: usize,
    ) -> Option<Vec<u64>> {
        let members = self.members.as_ref()?;
        if budget == 0 {
            return Some(Vec::new());
        }
        #[allow(clippy::cast_possible_truncation)] // n_cells is a u32 count
        let mut cells: Vec<(f32, u32)> = (0..self.n_cells)
            .map(|c| {
                let ce = &self.centroids[c * self.dim..c * self.dim + self.dim];
                (self.space.similarity(query, ce), c as u32)
            })
            .collect();
        // The same total order `ranked_cells` imposes, for the same reason:
        // a tie has to have a FIXED answer. Cells holding no match rank here
        // too and contribute nothing, so the order among the ones that do is
        // unchanged.
        cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut out: Vec<u64> = Vec::with_capacity(budget);
        'cells: for (_, c) in cells {
            for &r in members.cell(c as usize) {
                #[cfg(test)]
                BIT_TESTS.with(|n| n.set(n.get() + 1));
                if marked[r as usize / 64] >> (r % 64) & 1 == 1 {
                    out.push(u64::from(r));
                    // Out the moment the budget is met, not at the next match:
                    // the shortlist is already complete, and a cell whose tail
                    // holds no further match would be read to its end to learn
                    // nothing.
                    if out.len() == budget {
                        break 'cells;
                    }
                }
            }
        }
        Some(out)
    }

    /// The rows of one cell, in the order the marked probe walks them.
    #[cfg(test)]
    pub(crate) fn members_of_cell(&self, c: usize) -> &[u32] {
        self.members.as_ref().expect("no member lists").cell(c)
    }

    /// The vector dimension the centroids were built for. A persisted router
    /// is only about a base of the same width - the row count alone does not
    /// say so.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Heap this router holds and does not give back: centroids, the
    /// row -> cell column, the member lists and the zone map, at CAPACITY.
    /// A `Vec` charges the allocator for what it reserved, and an index
    /// budget that counted logical elements would under-admit every one.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.centroids.capacity() * std::mem::size_of::<f32>()
            + self.cell_of.capacity() * std::mem::size_of::<u32>()
            + self.members.as_ref().map_or(0, CellMembers::heap_bytes)
            + self.zone.as_ref().map_or(0, ZoneMap::heap_bytes)
    }

    /// The centroids, `n_cells * dim` row-major, as k-means left them (not
    /// normalised). Test-only: the second-assignment bench derives its own
    /// memberships from them and never writes back.
    #[cfg(test)]
    pub(crate) fn centroids(&self) -> &[f32] {
        &self.centroids
    }

    /// The cell base row `row` belongs to.
    #[cfg(test)]
    pub(crate) fn cell_of_row(&self, row: u64) -> u32 {
        self.cell_of[row as usize]
    }

    /// Attach a zone-map over a u64 attribute: per-cell `[min,max]` plus a
    /// cell->rows inverted index, so [`probe_range`](Self::probe_range) can skip
    /// whole cells unread. `attr[row]` is the attribute of base row `row`; its
    /// length must equal [`len`](Self::len). O(n) one pass. The column is opaque
    /// (time, importance, ...) - the router only compares it.
    ///
    /// # Panics
    /// Panics if `attr.len() != self.len()`.
    pub fn set_zonemap(&mut self, attr: &[u64]) {
        assert_eq!(attr.len(), self.cell_of.len(), "attr/rows length mismatch");
        let mut min = vec![u64::MAX; self.n_cells];
        let mut max = vec![u64::MIN; self.n_cells];
        let mut members: Vec<Vec<u64>> = vec![Vec::new(); self.n_cells];
        for (row, &a) in attr.iter().enumerate() {
            let c = self.cell_of[row] as usize;
            min[c] = min[c].min(a);
            max[c] = max[c].max(a);
            members[c].push(row as u64);
        }
        self.zone = Some(ZoneMap { min, max, members });
    }

    /// Estimate how many rows fall in `[lo, hi]` WITHOUT scanning the attribute
    /// column: `O(n_cells)` over the zone-map. A fully-covered cell contributes all
    /// its members; a straddling cell contributes a proportional share (uniform
    /// assumption within the cell); a missed cell contributes zero. The router's
    /// planner uses this to choose the range path vs materialising the id-set,
    /// the same |match-set|-based decision `search_filtered_hybrid` makes. Zero
    /// (not a panic) if no zone-map is attached.
    #[must_use]
    pub fn estimate_range_count(&self, lo: u64, hi: u64) -> usize {
        let Some(z) = &self.zone else { return 0 };
        let mut est = 0usize;
        for c in 0..self.n_cells {
            let (cmin, cmax) = (z.min[c], z.max[c]);
            if z.members[c].is_empty() || cmax < lo || cmin > hi {
                continue;
            }
            if cmin >= lo && cmax <= hi {
                est += z.members[c].len();
            } else {
                // Straddle: assume uniform spread over [cmin,cmax].
                let span = (cmax - cmin).saturating_add(1);
                let ov = hi.min(cmax).saturating_sub(lo.max(cmin)).saturating_add(1);
                est += (z.members[c].len() as u128 * u128::from(ov) / u128::from(span)) as usize;
            }
        }
        est
    }

    /// Zone-map probe: rows whose attribute is in `[lo, hi]`, drawn from the
    /// query-nearest cells that OVERLAP the range and gathered up to `budget`.
    /// Cells whose `[min,max]` misses `[lo,hi]` are skipped unread - no match
    /// id-set is ever materialised, unlike [`probe`](Self::probe). Members of a
    /// fully-covered cell are taken wholesale; a straddling cell is filtered by
    /// `attr`. Returns base rows. Empty (not a panic) if no zone-map is attached.
    #[must_use]
    pub fn probe_range(
        &self,
        query: &[f32],
        lo: u64,
        hi: u64,
        attr: &[u64],
        budget: usize,
    ) -> Vec<u64> {
        let Some(z) = &self.zone else {
            return Vec::new();
        };
        // Rank the overlapping cells by query-centroid cosine (nearest first).
        let mut cells: Vec<(f32, usize, bool)> = Vec::new(); // (score, cell, fully_covered)
        for c in 0..self.n_cells {
            if z.members[c].is_empty() || z.max[c] < lo || z.min[c] > hi {
                continue; // empty or zone-map miss
            }
            let covered = z.min[c] >= lo && z.max[c] <= hi;
            let ce = &self.centroids[c * self.dim..c * self.dim + self.dim];
            cells.push((self.space.similarity(query, ce), c, covered));
        }
        // Total order, as in `probe`: score, then cell id.
        cells.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        // The same ceiling, and the same reason. A fully covered cell is
        // where it was lost: its members were taken wholesale, so one cell
        // could return far more rows than the caller budgeted for.
        let mut out: Vec<u64> = Vec::with_capacity(budget);
        for (_, c, covered) in cells {
            let room = budget - out.len();
            if covered {
                let members = &z.members[c];
                if members.len() >= room {
                    out.extend_from_slice(&members[..room]);
                    break;
                }
                out.extend_from_slice(members);
            } else {
                for &row in &z.members[c] {
                    if out.len() == budget {
                        break;
                    }
                    if (lo..=hi).contains(&attr[row as usize]) {
                        out.push(row);
                    }
                }
            }
            if out.len() >= budget {
                break;
            }
        }
        out
    }

    /// Cells in the partition.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Number of assigned vectors (rows).
    #[must_use]
    pub fn len(&self) -> usize {
        self.cell_of.len()
    }

    /// True if no vectors are assigned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cell_of.is_empty()
    }

    /// Serialise to bytes: `[n_cells u32][dim u32][n u32][centroids f32...][cell_of u32...]`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.cell_of.len();
        let mut b = Vec::with_capacity(12 + self.centroids.len() * 4 + n * 4);
        b.extend_from_slice(&(self.n_cells as u32).to_le_bytes());
        b.extend_from_slice(&(self.dim as u32).to_le_bytes());
        b.extend_from_slice(&(n as u32).to_le_bytes());
        for &x in &self.centroids {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for &c in &self.cell_of {
            b.extend_from_slice(&c.to_le_bytes());
        }
        b
    }

    /// Inverse of [`to_bytes`](Self::to_bytes). Returns `None` on a malformed or
    /// truncated buffer.
    #[must_use]
    pub fn from_bytes(b: &[u8], space: Space) -> Option<Self> {
        if b.len() < 12 {
            return None;
        }
        let rd = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize;
        let (n_cells, dim, n) = (rd(0), rd(4), rd(8));
        if n_cells == 0 || dim == 0 {
            return None;
        }
        // Checked arithmetic: a corrupt header must not overflow `need` (which in
        // release would wrap and could pass the length check on a short buffer).
        let need = n_cells
            .checked_mul(dim)
            .and_then(|c| c.checked_mul(4))
            .and_then(|c| c.checked_add(n.checked_mul(4)?))
            .and_then(|c| c.checked_add(12))?;
        if b.len() != need {
            return None;
        }
        let cent_len = n_cells * dim;
        let centroids: Vec<f32> = (0..cent_len)
            .map(|i| {
                let o = 12 + i * 4;
                f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
            })
            .collect();
        let base = 12 + cent_len * 4;
        let cell_of: Vec<u32> = (0..n)
            .map(|i| {
                let o = base + i * 4;
                u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
            })
            .collect();
        // Reject a corrupt-but-right-length sidecar whose assignments point past
        // the centroid table (would OOB-panic in `probe`).
        if cell_of.iter().any(|&c| c as usize >= n_cells) {
            return None;
        }
        if !centroids_admitted(&centroids, dim) {
            return None;
        }
        Some(Self {
            centroids,
            dim,
            space,
            n_cells,
            cell_of,
            zone: None,
            members: None,
        })
    }
}

fn nearest(space: Space, cent: &[f32], n_cells: usize, dim: usize, v: &[f32]) -> usize {
    let mut best = 0;
    let mut bd = f32::NEG_INFINITY;
    for c in 0..n_cells {
        let d = space.cell_affinity(v, &cent[c * dim..c * dim + dim]);
        if d > bd {
            bd = d;
            best = c;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_simd::cosine_f32;

    fn spread(r: u32, dim: usize) -> Vec<f32> {
        // Deterministic pseudo-random unit vector (no rng dep).
        let mut v: Vec<f32> = (0..dim)
            .map(|j| (((r as usize * 131 + j * 977) % 1000) as f32) / 1000.0 - 0.5)
            .collect();
        let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        v.iter_mut().for_each(|x| *x /= nrm);
        v
    }

    fn bits(c: &[f32]) -> Vec<u32> {
        c.iter().map(|x| x.to_bits()).collect()
    }

    /// Rows whose norms vary widely, as a dot index stores them. Assigned by
    /// inner product they would all fall to the longest centroid, and one
    /// cell routes nothing: rows are grouped by distance, and cells ranked by
    /// the space's own score.
    #[test]
    fn a_router_spreads_rows_of_uneven_norms_over_its_cells() {
        for space in [Space::Dot, Space::L2] {
            spreads_rows_of_uneven_norms(space);
        }
    }

    fn spreads_rows_of_uneven_norms(space: Space) {
        let (n, dim, n_cells) = (2000u32, 16, 32);
        let mut st = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let data: Vec<f32> = (0..n)
            .flat_map(|r| {
                let scale = 1.0 + (r % 20) as f32;
                (0..dim).map(|_| (next() + 0.5) * scale).collect::<Vec<_>>()
            })
            .collect();
        let ivf = IvfRouter::build(&data, n, dim, n_cells, 4, space);
        let mut sizes = vec![0usize; n_cells];
        ivf.cell_of.iter().for_each(|&c| sizes[c as usize] += 1);
        let biggest = *sizes.iter().max().unwrap();
        assert!(
            biggest <= n as usize / 4,
            "{space:?}: one cell holds {biggest} of {n}"
        );

        let s: Vec<u64> = (0..u64::from(n)).collect();
        let row = |r: usize| &data[r * dim..(r + 1) * dim];
        let mut hit = 0;
        for q in (0..40).map(|i| row(i * 37)) {
            let mut exact: Vec<usize> = (0..n as usize).collect();
            exact.sort_by(|&a, &b| {
                let score = |r| space.similarity(q, row(r));
                score(b).total_cmp(&score(a))
            });
            let short = ivf.probe(q, &s, n as usize / 5);
            hit += exact[..10]
                .iter()
                .filter(|&&r| short.contains(&(r as u64)))
                .count();
        }
        assert!(
            hit >= 360,
            "{space:?}: {hit} of 400 best rows in a fifth of the index"
        );
    }

    /// The same vectors give the same router, byte for byte, whatever the
    /// pool: a reopen rebuilds it to check the one it adopts.
    #[test]
    fn a_router_does_not_hang_on_its_pool() {
        let (n, dim) = (6000u32, 8);
        let data = flat(&(0..n).map(|r| spread(r, dim)).collect::<Vec<_>>());
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| IvfRouter::build(&data, n, dim, 16, 4, Space::Cosine).to_bytes())
        };
        let one = on(1);
        for threads in [2, 3, 8] {
            assert!(one == on(threads), "{threads} threads built another router");
        }
    }

    fn bounded(c: &[f32]) -> Vec<f32> {
        let mut c = c.to_vec();
        bound_centroid(&mut c);
        c
    }

    fn flat(rows: &[Vec<f32>]) -> Vec<f32> {
        rows.iter().flatten().copied().collect()
    }

    /// The largest single component whose square is within the limit, and the
    /// next `f32` up.
    fn at_the_limit() -> (f32, f32) {
        let mut low = MAX_CENTROID_SQUARED_NORM.sqrt() as f32;
        while squared_norm(&[low]) > MAX_CENTROID_SQUARED_NORM {
            low = f32::from_bits(low.to_bits() - 1);
        }
        (low, f32::from_bits(low.to_bits() + 1))
    }

    #[test]
    fn the_limit_keeps_the_bits_on_one_side_and_scales_on_the_other() {
        let (low, high) = at_the_limit();
        assert_eq!(
            low.to_bits(),
            0x5F35_04F2,
            "the limit moved: it decides which saved files open"
        );
        assert!(squared_norm(&[high]) > MAX_CENTROID_SQUARED_NORM, "fixture");
        assert_eq!(
            bits(&bounded(&[low, 0.0])),
            bits(&[low, 0.0]),
            "under the limit: bits changed"
        );
        let scaled = bounded(&[high, 0.0]);
        assert_ne!(
            bits(&scaled),
            bits(&[high, 0.0]),
            "past the limit: not scaled"
        );
        assert!(
            centroids_admitted(&scaled, 2),
            "past the limit: refused after scaling"
        );
    }

    #[test]
    fn a_scaled_centroid_is_always_admitted() {
        let (_, high) = at_the_limit();
        let steps = 4_000;
        let ratio = (f64::from(f32::MAX) / f64::from(high)).powf(1.0 / f64::from(steps));
        for dim in [1usize, 3, 8, 1024] {
            let share = (dim as f64).sqrt();
            for step in 0..=steps {
                let length = (f64::from(high) * ratio.powi(step)).min(f64::from(f32::MAX));
                let c = vec![(length / share) as f32; dim];
                let scaled = bounded(&c);
                assert!(
                    centroids_admitted(&scaled, dim),
                    "refused: dim {dim}, length {length:e}"
                );
                assert!(
                    scaled.iter().all(|x| x.is_finite() && *x > 0.0),
                    "dim {dim}, length {length:e}"
                );
            }
        }
        let c = vec![f32::MAX; 1024];
        assert!(
            centroids_admitted(&bounded(&c), 1024),
            "every component at f32::MAX"
        );
    }

    #[test]
    fn an_ordinary_centroid_keeps_its_bits() {
        let mut lengths = vec![0.0f32, f32::from_bits(1), f32::MIN_POSITIVE];
        lengths.extend((-30..=18).map(|e| 10f32.powi(e)));
        for length in lengths {
            let c: Vec<f32> = spread(7, 32).iter().map(|x| x * length).collect();
            assert_eq!(bits(&bounded(&c)), bits(&c), "length {length:e}");
        }
        // Without an iteration the centroids are the seed rows, bit for bit.
        let rows: Vec<Vec<f32>> = (0..64)
            .map(|r| spread(r, 8).iter().map(|x| x * 1_000.0).collect())
            .collect();
        let ivf = IvfRouter::build(&flat(&rows), 64, 8, 4, 0, Space::Cosine);
        for c in 0..4 {
            assert_eq!(
                bits(&ivf.centroids[c * 8..c * 8 + 8]),
                bits(&rows[c * 16]),
                "seed {c}"
            );
        }
    }

    #[test]
    fn scaling_keeps_the_direction() {
        // A little past the limit: a unit vector rounded to `f32` is not exactly
        // of length one, and the limit itself is tried by the test above.
        let (_, high) = at_the_limit();
        for length in [f64::from(high) * 1.001, 1.5e19, 1.8e19, f64::from(f32::MAX)] {
            let c: Vec<f32> = spread(3, 16)
                .iter()
                .map(|&x| (f64::from(x) * length) as f32)
                .collect();
            let scaled = bounded(&c);
            assert_ne!(bits(&scaled), bits(&c), "fixture: length {length:e}");
            let dot: f64 = c
                .iter()
                .zip(&scaled)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let cosine = dot / (squared_norm(&c).sqrt() * squared_norm(&scaled).sqrt());
            assert!(
                (cosine - 1.0).abs() < 1e-6,
                "cosine {cosine} at length {length:e}"
            );
            assert!(
                c.iter()
                    .zip(&scaled)
                    .all(|(a, b)| a.is_sign_negative() == b.is_sign_negative()),
                "a sign flipped"
            );
        }
    }

    #[test]
    fn a_component_no_scaling_can_repair_keeps_its_bits() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let c = [1.0, bad, 3.0];
            assert_eq!(bits(&bounded(&c)), bits(&c), "{bad}");
        }
    }

    /// A row of ordinary length beside a seed whose square overflows `f32` on
    /// every kernel: the norm in the denominator is infinite and the cosine is
    /// zero, unless the seed was bounded before the first assignment.
    #[test]
    fn the_first_assignment_compares_with_bounded_seeds() {
        let rows: Vec<Vec<f32>> = (0..8usize)
            .map(|r| match r {
                0 => vec![2e19, 0.0, 0.0, 0.0],
                1..=3 => vec![1.0, 0.25 * r as f32, 0.0, 0.0],
                _ => vec![0.0, 1.0, 0.25 * (r - 4) as f32, 0.0],
            })
            .collect();
        let ivf = IvfRouter::build(&flat(&rows), 8, 4, 2, 0, Space::Cosine);
        assert_eq!(
            ivf.cell_of[1..4],
            [0, 0, 0],
            "an ordinary row went by an overflowed norm"
        );
        assert_eq!(ivf.cell_of[4..8], [1, 1, 1, 1], "the other cell's rows");
        assert!(
            centroids_admitted(&ivf.centroids, 4),
            "the seed was not bounded"
        );
    }

    /// The first update makes cell 0's centroid long, and the next assignment
    /// must already compare with it bounded. Otherwise ordinary rows cross to
    /// cell 1 in that iteration, and cell 1's centroid is left the mean of rows
    /// it no longer holds, even if the end of training puts them back. Cell 1's
    /// values are dyadic, so its sum is exact in any order.
    #[test]
    fn every_assignment_compares_with_bounded_centroids() {
        let rows: Vec<Vec<f32>> = (0..102usize)
            .map(|r| match r {
                0..=2 => vec![1.0, 0.25 * r as f32, 0.0, 0.0],
                3..=50 => vec![2e19, 0.0, 0.0, 0.0],
                _ => vec![0.0, 1.0, 0.25 * (r - 51) as f32, 0.0],
            })
            .collect();
        let ivf = IvfRouter::build(&flat(&rows), 102, 4, 2, 2, Space::Cosine);
        assert_eq!(
            ivf.cell_of[0..3],
            [0, 0, 0],
            "an ordinary row went by an overflowed norm"
        );
        let members: Vec<&Vec<f32>> = rows
            .iter()
            .zip(&ivf.cell_of)
            .filter(|&(_, &c)| c == 1)
            .map(|(r, _)| r)
            .collect();
        let inv = 1.0 / members.len() as f32;
        let mean: Vec<f32> = (0..4)
            .map(|j| members.iter().map(|r| r[j]).sum::<f32>() * inv)
            .collect();
        assert_eq!(
            bits(&ivf.centroids[4..8]),
            bits(&mean),
            "cell 1's centroid is not the mean of its rows"
        );
        assert!(
            centroids_admitted(&ivf.centroids, 4),
            "cell 0's centroid was not bounded"
        );
    }

    /// Scaling changes the cosine only by rounding: measured on the kernel this
    /// runs on, against the original centroid, which is still finite here.
    #[test]
    fn a_scaled_centroid_scores_as_the_original_within_rounding() {
        for dim in [8usize, 128, 1024] {
            let mut worst = 0.0f32;
            let centroids: Vec<Vec<f32>> = (0..16u32)
                .map(|c| {
                    let length = if c % 2 == 0 { 1.5e19 } else { 1.8e19 };
                    spread(c * 977 + 1, dim)
                        .iter()
                        .map(|x| x * length)
                        .collect()
                })
                .collect();
            let scaled: Vec<Vec<f32>> = centroids.iter().map(|c| bounded(c)).collect();
            for c in &centroids {
                assert!(
                    squared_norm(c) > MAX_CENTROID_SQUARED_NORM
                        && squared_norm(c) < f64::from(f32::MAX),
                    "fixture"
                );
            }
            let (original, reduced) = (flat(&centroids), flat(&scaled));
            let (mut random, mut random_differ, mut near, mut near_differ) =
                (0u32, 0u32, 0u32, 0u32);
            for r in 0..2_000u32 {
                let row = spread(r + 50_000, dim);
                for (a, b) in centroids.iter().zip(&scaled) {
                    assert_ne!(bits(a), bits(b), "fixture");
                    worst = worst.max((cosine_f32(&row, a) - cosine_f32(&row, b)).abs());
                }
                random += 1;
                random_differ += u32::from(
                    nearest(Space::Cosine, &original, 16, dim, &row)
                        != nearest(Space::Cosine, &reduced, 16, dim, &row),
                );
                // A row close to a centroid's direction: a clear winner.
                let home = (r % 16) as usize;
                let close: Vec<f32> = spread(home as u32 * 977 + 1, dim)
                    .iter()
                    .zip(&row)
                    .map(|(c, x)| c + 0.1 * x)
                    .collect();
                // Two directions of this fixture nearly coincide at dim 8: rounding
                // may settle a tie, and only a clear winner is a claim.
                let mut scores: Vec<f32> =
                    centroids.iter().map(|c| cosine_f32(&close, c)).collect();
                scores.sort_by(|a, b| b.total_cmp(a));
                if scores[0] - scores[1] < 1e-4 {
                    continue;
                }
                near += 1;
                near_differ += u32::from(
                    nearest(Space::Cosine, &original, 16, dim, &close)
                        != nearest(Space::Cosine, &reduced, 16, dim, &close),
                );
            }
            eprintln!(
                "scoring dim={dim} backend={} worst_cosine_difference={worst:e} random_rows={random} differ={random_differ} close_rows={near} differ={near_differ}",
                skeg_simd::simd_backend()
            );
            assert!(worst <= 1e-5, "dim {dim}: cosine moved by {worst}");
            assert!(
                near > 1_000,
                "fixture: dim {dim}, {near} rows with a clear winner"
            );
            assert_eq!(
                near_differ, 0,
                "dim {dim}: a row close to one centroid changed cell"
            );
        }
    }

    #[test]
    fn probe_shortlist_recovers_filtered_top_k() {
        // Spread vectors + a scattered filter (every 4th id). The router's
        // shortlist (⊂ s) must recover most of the brute filtered top-10.
        let dim = 16;
        let n = 4000u32;
        let row = |r: u32| spread(r, dim);
        let data: Vec<f32> = (0..n).flat_map(|r| spread(r, dim)).collect();
        let ivf = IvfRouter::build(
            &data,
            n,
            dim,
            IvfRouter::cells_for(n as usize),
            6,
            Space::Cosine,
        );
        let s: Vec<u64> = (0..u64::from(n)).filter(|id| id % 4 == 0).collect(); // 25%
        let query = spread(123_456, dim);
        let shortlist = ivf.probe(&query, &s, 120);
        assert!(shortlist.iter().all(|id| id % 4 == 0), "shortlist ⊂ s");

        let mut truth: Vec<(f32, u64)> = s
            .iter()
            .map(|&id| (cosine_f32(&query, &row(id as u32)), id))
            .collect();
        truth.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let top10: std::collections::HashSet<u64> =
            truth.iter().take(10).map(|&(_, id)| id).collect();
        let sl: std::collections::HashSet<u64> = shortlist.into_iter().collect();
        let hit = top10.iter().filter(|id| sl.contains(id)).count();
        assert!(
            hit >= 7,
            "recovered {hit}/10 (shortlist should hold the near cells' matches)"
        );
    }

    #[test]
    fn probe_returns_all_when_budget_exceeds_s() {
        let data: Vec<f32> = (0..500u32).flat_map(|r| spread(r, 8)).collect();
        let ivf = IvfRouter::build(&data, 500, 8, 64, 4, Space::Cosine);
        let s: Vec<u64> = (0..50).collect();
        assert_eq!(ivf.probe(&spread(1, 8), &s, 1000).len(), 50);
    }

    #[test]
    fn zonemap_range_is_exact_and_estimate_is_close() {
        // attr[row] = row, so [lo,hi] selects exactly rows lo..=hi.
        let n = 2000u32;
        let dim = 8;
        let mut ivf = IvfRouter::build(
            &(0..n).flat_map(|r| spread(r, dim)).collect::<Vec<f32>>(),
            n,
            dim,
            IvfRouter::cells_for(n as usize),
            4,
            Space::Cosine,
        );
        let attr: Vec<u64> = (0..u64::from(n)).collect();
        ivf.set_zonemap(&attr);
        let (lo, hi) = (400u64, 899u64); // exactly 500 rows
        let query = spread(42, dim);

        // probe_range returns ONLY in-range rows (no false positives).
        let got = ivf.probe_range(&query, lo, hi, &attr, 10_000);
        assert!(
            got.iter().all(|&r| (lo..=hi).contains(&attr[r as usize])),
            "no out-of-range rows"
        );
        // Budget above the match count -> every in-range row surfaces.
        assert_eq!(got.len(), 500, "all 500 matches within budget");

        // Estimate is within 10% of truth without scanning the column.
        let est = ivf.estimate_range_count(lo, hi);
        assert!((est as i64 - 500).abs() <= 50, "estimate {est} ~ 500");
        // Empty on a range outside the domain.
        assert_eq!(ivf.probe_range(&query, 5000, 6000, &attr, 100).len(), 0);
    }

    /// A sidecar whose centroids are not numbers is refused, not adopted.
    ///
    /// Nothing here is corrupt in the usual sense: the length is right and
    /// every id is in range. What is wrong is arithmetic. `probe` sorts the
    /// candidate cells DESCENDING with `total_cmp`, which orders NaN above
    /// every real score, so a poisoned cell is read first and spends the
    /// budget while the cells nearest the query go unread - a filtered
    /// search answering by the damage instead of by distance. Silent
    /// degradation is the whole reason to check.
    #[test]
    fn a_router_with_non_finite_centroids_is_refused() {
        let dim = 4;
        let n = 32u32;
        let data: Vec<f32> = (0..n as usize * dim).map(|i| (i % 13) as f32).collect();
        let r = IvfRouter::build(&data, n, dim, 4, 2, Space::Cosine);
        let good = r.to_bytes();
        assert!(
            IvfRouter::from_bytes(&good, Space::Cosine).is_some(),
            "the fixture must load"
        );

        for (case, bad) in [
            ("NaN", f32::NAN),
            ("+inf", f32::INFINITY),
            ("-inf", f32::NEG_INFINITY),
        ] {
            for at in [0usize, 7, 15] {
                let mut bytes = good.clone();
                let off = 12 + at * 4;
                bytes[off..off + 4].copy_from_slice(&bad.to_le_bytes());
                assert!(
                    IvfRouter::from_bytes(&bytes, Space::Cosine).is_none(),
                    "{case} at centroid word {at} was accepted"
                );
            }
        }
    }

    /// What the refusal above prevents, on a router poisoned in memory: the
    /// rows the query is actually near stop being returned.
    ///
    /// The cells are ranked by cosine and sorted descending with `total_cmp`,
    /// which places NaN above every real score - so the damaged cell is read
    /// first, spends the budget, and the nearest cells are never reached.
    /// The answer is then chosen by the damage rather than by distance. The
    /// loader cannot catch a router poisoned after it was built, so this says
    /// what the file check is worth, as a fact about the probe.
    #[test]
    fn a_nan_centroid_hides_the_rows_it_holds() {
        let dim = 4;
        let n = 64u32;
        let data: Vec<f32> = (0..n as usize * dim)
            .map(|i| ((i * 7) % 29) as f32 / 29.0)
            .collect();
        let mut r = IvfRouter::build(&data, n, dim, 4, 3, Space::Cosine);
        let s: Vec<u64> = (0..u64::from(n)).collect();
        let q = vec![0.5f32; dim];
        let before = r.probe(&q, &s, 8);
        // Poison a cell the query is NOT nearest to: the one that wins today
        // would win either way, and proves nothing.
        let nearest = r.cell_of[before[0] as usize];
        let victim = (0..r.n_cells)
            .find(|&cell| cell as u32 != nearest && r.cell_of.iter().any(|&c| c as usize == cell))
            .expect("a second populated cell");
        for j in 0..dim {
            r.centroids[victim * dim + j] = f32::NAN;
        }
        let after = r.probe(&q, &s, 8);
        let lost: Vec<u64> = before
            .iter()
            .copied()
            .filter(|id| !after.contains(id))
            .collect();
        assert!(
            !lost.is_empty(),
            "a cell ranked by NaN did not displace the nearest one: before \
             {before:?}, after {after:?}"
        );
        assert!(
            after
                .iter()
                .any(|&id| r.cell_of[id as usize] as usize == victim),
            "the damaged cell was not the one that took the budget"
        );
    }

    /// A router whose first cell is larger than any budget a caller would
    /// pass: one cell holds every row, so "stop once the budget is met"
    /// and "never exceed the budget" are two different rules and this tells
    /// them apart.
    fn one_big_cell(n: u32, dim: usize) -> IvfRouter {
        let data: Vec<f32> = (0..n as usize * dim).map(|_| 1.0).collect();
        IvfRouter::build(&data, n, dim, 1, 1, Space::Cosine)
    }

    /// The budget is a ceiling, not a checkpoint.
    ///
    /// Gathering a whole cell and THEN testing the total means one cell
    /// decides the answer's size: a cell of ten thousand rows against a
    /// budget of a hundred returned ten thousand candidates, every one of
    /// which the caller then proxy-scores and reranks. The cost lands as
    /// memory and latency in a caller that asked for a hundred, and any
    /// recall measured that way is a measure of a budget that was not one.
    #[test]
    fn probe_never_returns_more_than_the_budget() {
        let dim = 4;
        let n = 500u32;
        let r = one_big_cell(n, dim);
        let s: Vec<u64> = (0..u64::from(n)).collect();
        let q = vec![1.0f32; dim];
        for budget in [1usize, 7, 100, 499] {
            let got = r.probe(&q, &s, budget);
            assert!(
                got.len() <= budget,
                "budget {budget} returned {} candidates",
                got.len()
            );
            assert_eq!(
                got.len(),
                budget,
                "a budget under |s| must be spent, not merely respected"
            );
        }
        // A budget at or above |s| is the documented short circuit: all of s.
        assert_eq!(r.probe(&q, &s, s.len()).len(), s.len());
        assert_eq!(r.probe(&q, &s, s.len() + 1).len(), s.len());
        // Zero asks for nothing and gets nothing, without panicking.
        assert!(r.probe(&q, &s, 0).is_empty());
    }

    /// The cut inside a cell keeps the caller's order, and the shortlist is
    /// a function of its inputs.
    ///
    /// Cells are ranked by distance; rows inside one are not ranked at all,
    /// so the cut needs a rule that is arbitrary but FIXED. It is the order
    /// `s` arrived in - the contract asks for a sorted `s`, and a caller who
    /// honours it gets the cell's lowest ids. What this pins is the part
    /// that is the router's to guarantee: same inputs, same answer, whatever
    /// order they came in.
    #[test]
    fn the_cut_inside_a_cell_keeps_the_callers_order() {
        let dim = 4;
        let n = 64u32;
        let r = one_big_cell(n, dim);
        let q = vec![1.0f32; dim];

        // The documented case: a sorted `s` yields the lowest ids.
        let sorted: Vec<u64> = (0..u64::from(n)).collect();
        let got = r.probe(&q, &sorted, 10);
        assert_eq!(
            got,
            (0..10u64).collect::<Vec<_>>(),
            "a sorted s must give the cell's lowest ids"
        );
        assert_eq!(got, r.probe(&q, &sorted, 10), "two calls, two answers");

        // An unsorted `s` is outside the contract, and still deterministic:
        // the first ten as given, not ten chosen by a hash map.
        let backwards: Vec<u64> = (0..u64::from(n)).rev().collect();
        let got = r.probe(&q, &backwards, 10);
        assert_eq!(
            got,
            backwards[..10].to_vec(),
            "the cut must keep the order it was given"
        );
        assert_eq!(got, r.probe(&q, &backwards, 10));
    }

    /// Two cells the query is exactly as far from must still be ranked by
    /// something. Ties go to the lower cell id.
    ///
    /// Without a second key, equal scores are ordered by what
    /// `sort_unstable` does with keys a hash map produced in its own order:
    /// the same query on the same data can return a different shortlist
    /// between runs, and every comparison built on it - recall, coverage, a
    /// regression gate - measures the hash map as much as the engine.
    #[test]
    fn equidistant_cells_are_ranked_by_a_fixed_rule() {
        let dim = 2;
        // Mirror images about the query direction: both cells score alike.
        let mut r = one_big_cell(4, dim);
        r.n_cells = 2;
        r.centroids = vec![1.0, 1.0, 1.0, -1.0];
        r.cell_of = vec![0, 1, 0, 1];
        let q = vec![1.0f32, 0.0];
        let s: Vec<u64> = vec![3, 1, 2, 0]; // deliberately not sorted
        let first = r.probe(&q, &s, 2);
        assert_eq!(
            first,
            vec![2u64, 0],
            "ties must go to the lower cell id, in the caller's order"
        );
        for _ in 0..8 {
            assert_eq!(r.probe(&q, &s, 2), first, "a tie resolved differently");
        }
    }

    /// The range path has the same ceiling, and a fully-covered cell is
    /// where it would be lost if its members were taken wholesale before
    /// anything checked how many there are.
    #[test]
    fn probe_range_never_returns_more_than_the_budget() {
        let dim = 4;
        let n = 500u32;
        let mut r = one_big_cell(n, dim);
        let attr: Vec<u64> = (0..u64::from(n)).collect();
        r.set_zonemap(&attr);
        let q = vec![1.0f32; dim];
        // [0, n) covers the only cell completely.
        for budget in [1usize, 7, 100] {
            let got = r.probe_range(&q, 0, u64::from(n), &attr, budget);
            assert!(
                got.len() <= budget,
                "a fully covered cell returned {} rows for budget {budget}",
                got.len()
            );
            assert_eq!(got.len(), budget, "the budget must be spent");
        }
        // A straddling range: only some rows qualify, and the ceiling holds.
        let got = r.probe_range(&q, 0, 49, &attr, 10);
        assert_eq!(got.len(), 10);
        assert!(got.iter().all(|&row| attr[row as usize] <= 49));
        // Nothing asked for, nothing returned; no zone-map, likewise.
        assert!(r.probe_range(&q, 0, u64::from(n), &attr, 0).is_empty());
        assert!(
            one_big_cell(4, dim)
                .probe_range(&q, 0, 4, &[0, 1, 2, 3], 10)
                .is_empty(),
            "without a zone-map the range path has nothing to answer with"
        );
    }

    /// One bit per base row, set for the rows of the match set: what the
    /// engine's membership pass leaves behind.
    fn marks(rows: &[u64], n: usize) -> Vec<u64> {
        let mut bits = vec![0u64; n.div_ceil(64)];
        for &r in rows {
            bits[r as usize / 64] |= 1u64 << (r % 64);
        }
        bits
    }

    /// The same candidates in the same ORDER, not merely the same set.
    ///
    /// The external ids here are deliberately not the row numbers. `probe`
    /// keeps the order `s` arrived in, which is ascending external id; the
    /// marked probe walks a stored list. The two agree only if that list is
    /// ordered by external id too, and a set comparison would pass with any
    /// order at all - while the budget cuts the sequence, so a different
    /// order is a different shortlist.
    #[test]
    fn marked_probe_returns_the_same_candidates_in_the_same_order_as_probe() {
        let dim = 16;
        let n = 4000u32;
        let data: Vec<f32> = (0..n).flat_map(|r| spread(r, dim)).collect();
        let mut ivf = IvfRouter::build(
            &data,
            n,
            dim,
            IvfRouter::cells_for(n as usize),
            6,
            Space::Cosine,
        );
        // Distinct ids in an order unrelated to the rows.
        let ids: Vec<u64> = (0..u64::from(n)).map(|r| (r * 7919) % 100_003).collect();
        ivf.attach_members(&ids);
        let row_of: AHashMap<u64, u64> = ids
            .iter()
            .enumerate()
            .map(|(r, &id)| (id, r as u64))
            .collect();

        let mut s_ids: Vec<u64> = ids.iter().copied().filter(|id| id % 4 == 0).collect();
        s_ids.sort_unstable();
        let s_rows: Vec<u64> = s_ids.iter().map(|id| row_of[id]).collect();
        let bits = marks(&s_rows, n as usize);
        let query = spread(123_456, dim);

        for budget in [1usize, 2, 17, 120, 999, s_rows.len() - 1] {
            let want = ivf.probe(&query, &s_rows, budget);
            let got = ivf
                .probe_marked(&query, &bits, budget)
                .expect("members attached");
            assert_eq!(got, want, "budget {budget}");
            assert!(got.len() <= budget, "budget {budget} exceeded");
        }
    }

    /// The walk ends with the shortlist, not with the cell.
    ///
    /// Reading on to the next match to discover the budget is full costs the
    /// whole matchless tail of a cell - the candidates are right either way,
    /// so nothing but a count of the bits tested can tell the two apart.
    #[test]
    fn marked_probe_stops_on_the_candidate_that_fills_the_budget() {
        let dim = 4;
        let n = 1000u32;
        let ivf = {
            let mut r = one_big_cell(n, dim);
            r.attach_members(&(0..u64::from(n)).collect::<Vec<_>>());
            r
        };
        // Five matches at the head of the single cell, 995 rows of tail with
        // no match at all after them.
        let bits = marks(&[0, 1, 2, 3, 4], n as usize);
        let _ = bit_tests_taken();
        let got = ivf
            .probe_marked(&spread(7, dim), &bits, 5)
            .expect("members attached");
        assert_eq!(got, vec![0, 1, 2, 3, 4]);
        assert_eq!(
            bit_tests_taken(),
            5,
            "the tail past the budget was walked for nothing"
        );
        // A budget of zero has nothing to walk and nothing to allocate.
        assert!(
            ivf.probe_marked(&spread(7, dim), &bits, 0)
                .unwrap()
                .is_empty()
        );
        assert_eq!(bit_tests_taken(), 0);
    }

    /// Without member lists there is nothing to walk: the caller is told so
    /// and falls back, rather than being handed an empty shortlist that looks
    /// like "no matches".
    #[test]
    fn marked_probe_without_members_declines() {
        let dim = 4;
        let ivf = one_big_cell(64, dim);
        assert!(
            ivf.probe_marked(&spread(1, dim), &marks(&[0, 1], 64), 4)
                .is_none()
        );
    }
}
