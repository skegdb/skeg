// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The metric an index compares vectors in.
//!
//! Every comparison the engine makes between two f32 vectors goes through a
//! [`Space`]: the graph build and walk, the rerank, the flat scan, the IVF
//! router and the balanced k-means. No other module knows which metric it is
//! using, so adding one is a new variant here and not a hunt through the
//! engine.
//!
//! Two orders exist and every caller picks the one it needs:
//!
//! - [`Space::similarity`] is the public score: higher is closer;
//! - [`Space::distance`] orders the graph: smaller is closer.
//!
//! [`Space::score_of`] turns one into the other, so a walk that ranked by
//! distance returns the score a rerank would, up to f32 rounding.
//!
//! A graph build compares stored rows with each other, and its prune needs a
//! distance that is never negative. [`BuildMetric`] gives it one for every
//! space.

use rayon::prelude::*;
use skeg_simd::{
    cosine_f32, cosine_f32_normed, dot_f32, dot_int8, l2_f32, l2_squared_f32, norm_f32,
};

/// The metric of an index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Space {
    /// Cosine of the angle: the score lies in `[-1, 1]`, and the norm of a
    /// vector never changes its rank.
    #[default]
    Cosine,
    /// Inner product: the score is unbounded, and a longer vector scores
    /// higher in its direction.
    Dot,
    /// Euclidean distance: the score is `-||a - b||`, at most zero.
    L2,
}

impl Space {
    /// Every space this build knows, in the order its names are listed.
    pub const ALL: &'static [Space] = &[Space::Cosine, Space::Dot, Space::L2];

    /// The name a request and a reply use for this space.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Space::Cosine => "cosine",
            Space::Dot => "dot",
            Space::L2 => "l2",
        }
    }

    /// The space named `name`, case ignored.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|s| s.name().eq_ignore_ascii_case(name))
    }

    /// The public score of `a` against `b`: higher is closer.
    #[inline]
    #[must_use]
    pub fn similarity(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Self::Cosine => cosine_f32(a, b),
            Self::Dot => dot_f32(a, b),
            // Not a negation: that would score equal rows minus zero.
            Self::L2 => 0.0 - l2_f32(a, b),
        }
    }

    /// How well `v` belongs to the cell around `centroid`: higher is better.
    /// For dot and L2 it orders cells by L2 distance, `|v|^2` dropped: by inner
    /// product the longest centroid would take almost every row.
    #[inline]
    #[must_use]
    pub(crate) fn cell_affinity(self, v: &[f32], centroid: &[f32]) -> f32 {
        match self {
            Self::Cosine => cosine_f32(v, centroid),
            Self::Dot | Self::L2 => dot_f32(v, centroid) - 0.5 * dot_f32(centroid, centroid),
        }
    }

    /// What [`similarity_normed`](Self::similarity_normed) needs to know
    /// about `a`, computed once for many comparisons.
    #[inline]
    #[must_use]
    pub fn query_norm(self, a: &[f32]) -> f32 {
        match self {
            Self::Cosine => norm_f32(a),
            Self::Dot | Self::L2 => 0.0,
        }
    }

    /// [`similarity`](Self::similarity) with `a`'s part taken from
    /// [`query_norm`](Self::query_norm).
    #[inline]
    #[must_use]
    pub fn similarity_normed(self, a: &[f32], a_norm: f32, b: &[f32]) -> f32 {
        match self {
            Self::Cosine => cosine_f32_normed(a, a_norm, b),
            Self::Dot | Self::L2 => self.similarity(a, b),
        }
    }

    /// The distance the graph orders by: smaller is closer.
    #[inline]
    #[must_use]
    pub fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        self.score_of(self.similarity(a, b))
    }

    /// The score a [`distance`](Self::distance) stands for, and the distance
    /// a score stands for: the map is its own inverse, `x -> 1 - x` for cosine
    /// (up to f32 rounding) and `x -> -x` for dot and L2 (exact).
    #[inline]
    #[must_use]
    pub fn score_of(self, distance: f32) -> f32 {
        match self {
            Self::Cosine => 1.0 - distance,
            Self::Dot => -distance,
            Self::L2 => 0.0 - distance,
        }
    }

    /// `v` as the compact proxies (build codes, quantised codes, IVF probe)
    /// compare it. Their scores are dot products, which follow the cosine
    /// order only between unit vectors, so cosine scales `v` to unit length.
    /// Dot and L2 keep `v` as it is, and so does cosine for a zero vector.
    #[must_use]
    pub fn prepare(self, v: &[f32]) -> Vec<f32> {
        let mut out = v.to_vec();
        self.prepare_in_place(&mut out);
        out
    }

    /// [`prepare`](Self::prepare) into the buffer it is given.
    pub fn prepare_in_place(self, v: &mut [f32]) {
        let divisor = self.proxy_divisor(v);
        if divisor != 0.0 {
            v.iter_mut().for_each(|x| *x /= divisor);
        }
    }

    /// What [`prepare`](Self::prepare) divides `v` by, for a proxy that folds
    /// the division into a per-row factor instead of rewriting the row: the
    /// norm for cosine, zero for dot and L2. Zero means `v` is left as it is.
    #[must_use]
    pub fn proxy_divisor(self, v: &[f32]) -> f32 {
        match self {
            Self::Cosine => v.iter().map(|x| x * x).sum::<f32>().sqrt(),
            Self::Dot | Self::L2 => 0.0,
        }
    }

    /// The range every score of this space lies in, for the callers that
    /// bound a candidate by its score (adaptive rerank, margins). `None`
    /// means scores have no bound, and those callers must not assume one.
    #[must_use]
    pub fn score_bounds(self) -> Option<(f32, f32)> {
        match self {
            Self::Cosine => Some((-1.0, 1.0)),
            Self::Dot | Self::L2 => None,
        }
    }

    /// What a persisted code cache records of the space its codes were built
    /// in, beside the code's own tag: zero for cosine, so a cache written
    /// before spaces existed still matches.
    #[must_use]
    pub(crate) const fn code_cache_tag(self) -> u32 {
        match self {
            Self::Cosine => 0,
            Self::Dot => 1 << 8,
            // 2 << 8 marked caches that held the rows' whole norms.
            Self::L2 => 3 << 8,
        }
    }

    /// The distance a build over `n` rows of `source` prunes with. For dot it
    /// reads every row once and keeps four bytes for each.
    #[must_use]
    pub fn build_metric(self, source: &dyn crate::VectorSource, n: u32) -> BuildMetric {
        let mut max_norm2 = 0.0;
        let mut lifts = Vec::new();
        if self == Self::Dot {
            lifts.extend((0..n).map(|id| {
                let r = source.row(id);
                dot_f32(r, r)
            }));
            max_norm2 = lifts.iter().copied().fold(0.0, f32::max);
            for x in &mut lifts {
                *x = (max_norm2 - *x).max(0.0).sqrt();
            }
        }
        BuildMetric {
            space: self,
            max_norm2,
            lifts,
            codes: None,
        }
    }

    /// [`build_metric`](Self::build_metric) that measures between 8-bit codes
    /// of the rows, read once here, and never goes back to `source`. It keeps
    /// a byte per dimension and a few bytes more for each row.
    #[must_use]
    pub fn coded_build_metric(self, source: &dyn crate::VectorSource, n: u32) -> BuildMetric {
        BuildMetric {
            space: self,
            max_norm2: 0.0,
            lifts: Vec::new(),
            codes: Some(RowCodes::new(self, source, n)),
        }
    }
}

/// What [`Space::coded_build_metric`] keeps for each row beside its codes.
pub(crate) const CODED_ROW_BYTES: usize = std::mem::size_of::<CodedRow>();

/// Rows sampled for the mean the codes are taken around.
const MEAN_SAMPLE: usize = 1024;

/// A sampled row whose squared length is past this many times the median one
/// stays out of the mean: it would carry the mean away from all the others.
const MEAN_FAR: f32 = 16.0;

#[derive(Clone, Copy, Debug, Default)]
struct CodedRow {
    /// One step of the row's codes.
    scale: f32,
    /// The inner product of the codes with themselves.
    own: i32,
    /// The coordinate the dot lift adds; zero in the other spaces.
    lift: f32,
}

/// Rows as 8-bit codes, each with a scale of its own, taken around their
/// sampled mean. Every build distance is a squared L2 distance or half of one,
/// which moving all rows together does not change; what the rows share would
/// otherwise use up the codes' steps and leave none for what tells them apart.
#[derive(Clone, Debug)]
struct RowCodes {
    dim: usize,
    codes: Vec<i8>,
    rows: Vec<CodedRow>,
}

impl RowCodes {
    #[allow(clippy::cast_possible_truncation)]
    fn new(space: Space, source: &dyn crate::VectorSource, n: u32) -> Self {
        let (dim, len) = (source.dim(), n as usize);
        let read = |id: u32, out: &mut [f32]| {
            out.copy_from_slice(source.row(id));
            space.prepare_in_place(out);
        };
        let mut row = vec![0.0f32; dim];
        let mut sum = vec![0.0f64; dim];
        let sample = len.min(MEAN_SAMPLE);
        let lengths: Vec<f32> = (0..sample)
            .map(|i| {
                read((i * len / sample) as u32, &mut row);
                dot_f32(&row, &row)
            })
            .collect();
        let mut sorted = lengths.clone();
        sorted.sort_unstable_by(f32::total_cmp);
        let far = sorted.get(sample / 2).map_or(0.0, |m| m * MEAN_FAR);
        let mut near = 0.0f64;
        for (i, _) in lengths.iter().enumerate().filter(|(_, l)| **l <= far) {
            read((i * len / sample) as u32, &mut row);
            near += 1.0;
            for (s, x) in sum.iter_mut().zip(&row) {
                *s += f64::from(*x);
            }
        }
        let mean: Vec<f32> = sum.iter().map(|s| (s / near.max(1.0)) as f32).collect();

        let mut codes = vec![0i8; len * dim];
        let mut rows = vec![CodedRow::default(); len];
        codes
            .par_chunks_mut(dim)
            .zip(rows.par_iter_mut())
            .enumerate()
            .for_each_init(
                || vec![0.0f32; dim],
                |row, (id, (codes, coded))| {
                    read(id as u32, row);
                    if space == Space::Dot {
                        coded.lift = dot_f32(row, row);
                    }
                    let mut top = 0.0f32;
                    for (x, m) in row.iter_mut().zip(&mean) {
                        *x = (*x - m).clamp(f32::MIN, f32::MAX);
                        top = top.max(x.abs());
                    }
                    coded.scale = top / 127.0;
                    if coded.scale == 0.0 {
                        return;
                    }
                    for (c, x) in codes.iter_mut().zip(row.iter()) {
                        *c = (x / coded.scale).round() as i8;
                    }
                    coded.own = dot_int8(codes, codes);
                },
            );
        if space == Space::Dot {
            let max_norm2 = rows.iter().map(|r| r.lift).fold(0.0, f32::max);
            for r in &mut rows {
                r.lift = (max_norm2 - r.lift).max(0.0).sqrt();
            }
        }
        Self { dim, codes, rows }
    }

    /// The squared L2 distance between two rows, their lifts included.
    #[inline]
    fn squared(&self, a: u32, b: u32) -> f64 {
        let (a, b) = (a as usize, b as usize);
        let (ra, rb) = (&self.rows[a], &self.rows[b]);
        let dot = dot_int8(
            &self.codes[a * self.dim..(a + 1) * self.dim],
            &self.codes[b * self.dim..(b + 1) * self.dim],
        );
        let (sa, sb) = (f64::from(ra.scale), f64::from(rb.scale));
        let lift = f64::from(ra.lift) - f64::from(rb.lift);
        let rows = sa * sa * f64::from(ra.own) + sb * sb * f64::from(rb.own)
            - 2.0 * sa * sb * f64::from(dot);
        rows.max(0.0) + lift * lift
    }
}

/// The distance a graph build compares rows with: never negative, so the
/// prune's `alpha * d(p*, v) <= d(p, v)` keeps its meaning.
///
/// Cosine uses [`Space::distance`], which is never negative. L2 uses the
/// squared distance, capped at `f32::MAX`: the prune's `alpha` is set on
/// `1 - cos`, half that square between unit rows. Dot maps
/// every row `x` to `[x, sqrt(M^2 - |x|^2)]`, with `M` the largest norm of the
/// build, and measures the squared L2 distance between the mapped rows. A
/// query mapped to `[q, 0]` lies at `|q|^2 + M^2 - 2 q.x` from every row, an
/// order that is exactly the inner product's, so a walk by
/// [`Space::distance`] on the finished graph follows the graph the build made.
#[derive(Clone, Debug)]
pub struct BuildMetric {
    space: Space,
    max_norm2: f32,
    /// Each row's added coordinate, for dot; empty for the other spaces.
    lifts: Vec<f32>,
    /// The rows' codes, when the distance is measured between them.
    codes: Option<RowCodes>,
}

impl BuildMetric {
    /// The build distance between rows `a` and `b` of `source`, which must be
    /// the source the metric was made from: smaller is closer, never negative.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn distance(&self, source: &dyn crate::VectorSource, a: u32, b: u32) -> f32 {
        if let Some(codes) = &self.codes {
            let d = codes.squared(a, b);
            // Between unit rows the square is twice `1 - cos`.
            let d = if self.space == Space::Cosine {
                d / 2.0
            } else {
                d
            };
            return d.min(f64::from(f32::MAX)) as f32;
        }
        let (va, vb) = (source.row(a), source.row(b));
        match self.space {
            Space::Cosine => self.space.distance(va, vb),
            Space::L2 => l2_squared_f32(va, vb).min(f32::MAX),
            Space::Dot => {
                let lifts = self.lifts[a as usize] * self.lifts[b as usize];
                (2.0 * (self.max_norm2 - dot_f32(va, vb) - lifts)).max(0.0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Space;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn rows(seed: u64, n: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| (0..dim).map(|_| rng.random_range(-3.0f32..3.0)).collect())
            .collect()
    }

    /// The formulas the engine used before it had a `Space`, written out, so
    /// moving a call site onto `Space::Cosine` cannot move a single bit.
    #[test]
    fn cosine_is_bit_identical_to_the_formulas_it_replaces() {
        for dim in [1, 3, 16, 17, 104, 384, 768, 1536] {
            let r = rows(dim as u64, 8, dim);
            for a in &r {
                let a_norm = Space::Cosine.query_norm(a);
                assert_eq!(a_norm.to_bits(), skeg_simd::norm_f32(a).to_bits());
                for b in &r {
                    let cos = skeg_simd::cosine_f32(a, b);
                    assert_eq!(Space::Cosine.similarity(a, b).to_bits(), cos.to_bits());
                    assert_eq!(
                        Space::Cosine.distance(a, b).to_bits(),
                        (1.0 - cos).to_bits()
                    );
                    assert_eq!(
                        Space::Cosine.similarity_normed(a, a_norm, b).to_bits(),
                        skeg_simd::cosine_f32_normed(a, a_norm, b).to_bits()
                    );
                }
                let norm = a.iter().map(|x| x * x).sum::<f32>().sqrt();
                let want: Vec<u32> = a.iter().map(|x| (x / norm).to_bits()).collect();
                let got: Vec<u32> = Space::Cosine
                    .prepare(a)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                assert_eq!(got, want, "dim {dim}");
            }
        }
    }

    #[test]
    fn a_closer_vector_has_a_higher_score_and_a_smaller_distance() {
        let q = [1.0f32, 0.0];
        let near = [0.9f32, 0.1];
        let far = [-0.2f32, 1.0];
        let s = Space::Cosine;
        assert!(s.similarity(&q, &near) > s.similarity(&q, &far));
        assert!(s.distance(&q, &near) < s.distance(&q, &far));
        for v in [near, far] {
            let d = s.distance(&q, &v);
            // Up to rounding: `1 - (1 - x)` is not always `x` in f32.
            assert!((s.score_of(d) - s.similarity(&q, &v)).abs() <= f32::EPSILON);
        }
    }

    #[test]
    fn prepare_scales_to_unit_length_and_leaves_a_zero_vector() {
        let v = Space::Cosine.prepare(&[3.0, 4.0]);
        assert_eq!(v, vec![0.6, 0.8]);
        assert_eq!(Space::Cosine.prepare(&[0.0, 0.0, 0.0]), vec![0.0; 3]);
        let mut w = [3.0f32, 4.0];
        Space::Cosine.prepare_in_place(&mut w);
        assert_eq!(w, [0.6, 0.8]);
    }

    #[test]
    fn dot_scores_the_raw_inner_product() {
        let q = [1.0f32, 0.0];
        let (a, b, c) = ([0.9f32, 0.0], [2.0f32, 0.0], [0.5f32, 0.5]);
        let s = Space::Dot;
        assert_eq!(s.similarity(&q, &a), 0.9);
        assert_eq!(s.similarity(&q, &b), 2.0);
        assert_eq!(s.similarity(&q, &c), 0.5);
        assert_eq!(s.similarity_normed(&q, s.query_norm(&q), &b), 2.0);
        // Cosine ties A and B; dot ranks B, then A, then C.
        assert_eq!(
            Space::Cosine.similarity(&q, &a),
            Space::Cosine.similarity(&q, &b)
        );
        assert!(s.distance(&q, &b) < s.distance(&q, &a));
        assert!(s.distance(&q, &a) < s.distance(&q, &c));
        for v in [a, b, c] {
            let d = s.distance(&q, &v);
            assert_eq!(d, -s.similarity(&q, &v));
            assert_eq!(s.score_of(d), s.similarity(&q, &v));
        }
    }

    #[test]
    fn dot_leaves_vectors_as_they_are_and_has_no_score_bounds() {
        let v = [3.0f32, 4.0];
        assert_eq!(Space::Dot.prepare(&v), v.to_vec());
        assert_eq!(Space::Dot.proxy_divisor(&v), 0.0);
        assert_eq!(Space::Dot.score_bounds(), None);
    }

    /// The distances are 2, 5 and 0.125, all exact in f32.
    #[test]
    fn each_space_picks_its_own_nearest() {
        let q = [1.0f32, 0.0];
        let rows = [[3.0f32, 0.0], [4.0, 4.0], [1.0, 0.125]];
        let order = |s: Space| {
            let mut ids = [0, 1, 2];
            ids.sort_by(|&i, &j| {
                s.similarity(&q, &rows[j])
                    .total_cmp(&s.similarity(&q, &rows[i]))
            });
            ids
        };
        assert_eq!(order(Space::Cosine), [0, 2, 1]);
        assert_eq!(order(Space::Dot), [1, 0, 2]);
        assert_eq!(order(Space::L2), [2, 0, 1]);
        let s = Space::L2;
        let scores: Vec<f32> = rows.iter().map(|r| s.similarity(&q, r)).collect();
        assert_eq!(scores, [-2.0, -5.0, -0.125]);
        for r in &rows {
            assert_eq!(
                s.similarity_normed(&q, s.query_norm(&q), r),
                s.similarity(&q, r)
            );
            assert_eq!(s.distance(&q, r), -s.similarity(&q, r));
            assert_eq!(s.score_of(s.distance(&q, r)), s.similarity(&q, r));
        }
    }

    #[test]
    fn l2_scores_stay_finite_and_identical_rows_score_zero() {
        let s = Space::L2;
        assert_eq!(s.similarity(&[1e19], &[-1e19]), -2e19);
        assert_eq!(s.distance(&[1e19], &[-1e19]), 2e19);
        let v = [3.0f32, 4.0];
        // Positive zero: a minus zero would sort under it and print as "-0".
        assert_eq!(s.similarity(&v, &v).to_bits(), 0.0f32.to_bits());
        assert_eq!(s.prepare(&v), v.to_vec());
        assert_eq!(s.score_bounds(), None);
    }

    #[test]
    fn the_l2_build_metric_is_the_squared_distance_and_stays_finite() {
        let r = rows(14, 12, 24);
        let src = crate::source::InMemoryVectorSource::new(r.concat(), 24);
        let m = Space::L2.build_metric(&src, 12);
        for (i, a) in (0u32..).zip(&r) {
            for (j, b) in (0u32..).zip(&r) {
                let want: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
                assert!((m.distance(&src, i, j) - want).abs() <= 1e-5 * want);
            }
        }
        // The prune's alpha is set on `1 - cos`: between unit rows the L2
        // build distance is twice it, which the prune cannot tell apart.
        let unit: Vec<Vec<f32>> = r.iter().map(|v| Space::Cosine.prepare(v)).collect();
        let src = crate::source::InMemoryVectorSource::new(unit.concat(), 24);
        let (l2, cos) = (
            Space::L2.build_metric(&src, 12),
            Space::Cosine.build_metric(&src, 12),
        );
        for i in 0..12 {
            for j in 0..12 {
                assert!((l2.distance(&src, i, j) - 2.0 * cos.distance(&src, i, j)).abs() < 1e-5);
            }
        }
        let far = crate::source::InMemoryVectorSource::new(vec![1e19, -1e19], 1);
        assert_eq!(
            Space::L2.build_metric(&far, 2).distance(&far, 0, 1),
            f32::MAX
        );
    }

    #[test]
    fn the_l2_build_and_cell_orders_are_the_distance() {
        let r = rows(13, 12, 24);
        let src = crate::source::InMemoryVectorSource::new(r.concat(), 24);
        let m = Space::L2.build_metric(&src, 12);
        for (i, a) in (0u32..).zip(&r) {
            assert_eq!(m.distance(&src, i, i), 0.0);
            for (j, b) in (0u32..).zip(&r) {
                // The same order as the distance a walk ranks by.
                for (k, c) in (0u32..).zip(&r) {
                    assert_eq!(
                        m.distance(&src, i, j) < m.distance(&src, i, k),
                        Space::L2.distance(a, b) < Space::L2.distance(a, c)
                    );
                }
                assert!(m.distance(&src, i, j) >= 0.0);
            }
        }
        // The longer centroid loses although its inner product is larger.
        let v = [1.0f32, 0.0];
        assert!(
            Space::L2.cell_affinity(&v, &[1.0, 0.5]) > Space::L2.cell_affinity(&v, &[9.0, 0.0])
        );
    }

    /// Codes cached under one space are read back differently under another.
    #[test]
    fn every_space_tags_its_code_cache_apart() {
        let tags: std::collections::HashSet<u32> =
            Space::ALL.iter().map(|s| s.code_cache_tag()).collect();
        assert_eq!(tags.len(), Space::ALL.len());
    }

    #[test]
    fn every_space_is_found_by_its_name() {
        for &s in Space::ALL {
            assert_eq!(Space::from_name(s.name()), Some(s));
            assert_eq!(Space::from_name(&s.name().to_uppercase()), Some(s));
        }
        assert_eq!(Space::from_name("dot"), Some(Space::Dot));
        assert_eq!(Space::from_name("l2"), Some(Space::L2));
        assert_eq!(Space::from_name("l3"), None);
    }

    #[test]
    fn the_cosine_build_metric_is_the_cosine_distance() {
        let r = rows(11, 12, 24);
        let src = crate::source::InMemoryVectorSource::new(r.concat(), 24);
        let m = Space::Cosine.build_metric(&src, 12);
        for (i, a) in (0u32..).zip(&r) {
            for (j, b) in (0u32..).zip(&r) {
                assert_eq!(
                    m.distance(&src, i, j).to_bits(),
                    Space::Cosine.distance(a, b).to_bits()
                );
            }
        }
    }

    /// The dot build distance is the squared L2 distance between the rows
    /// lifted by one coordinate, so it is never negative and a row is at zero
    /// from itself, whatever the inner products are.
    #[test]
    fn the_dot_build_metric_is_the_lifted_l2_distance() {
        let r = rows(12, 16, 24);
        let src = crate::source::InMemoryVectorSource::new(r.concat(), 24);
        let m = Space::Dot.build_metric(&src, 16);
        let m2 = r
            .iter()
            .map(|v| v.iter().map(|x| x * x).sum::<f32>())
            .fold(0.0, f32::max);
        let lift = |v: &[f32]| {
            let mut w = v.to_vec();
            w.push((m2 - v.iter().map(|x| x * x).sum::<f32>()).max(0.0).sqrt());
            w
        };
        for (i, a) in (0u32..).zip(&r) {
            assert!(m.distance(&src, i, i) <= 1e-2 * m2);
            for (j, b) in (0u32..).zip(&r) {
                let d = m.distance(&src, i, j);
                assert!(d >= 0.0);
                let (la, lb) = (lift(a), lift(b));
                let want: f32 = la.iter().zip(&lb).map(|(x, y)| (x - y) * (x - y)).sum();
                assert!((d - want).abs() <= 1e-3 * m2, "{d} vs {want}");
            }
        }
    }

    /// The coded distance is the exact one up to the codes' step, in every
    /// space: never negative, zero from a row to itself, and finite.
    #[test]
    fn the_coded_build_metric_is_the_exact_one_up_to_its_steps() {
        let r = rows(15, 64, 96);
        let src = crate::source::InMemoryVectorSource::new(r.concat(), 96);
        for &space in Space::ALL {
            let (exact, coded) = (
                space.build_metric(&src, 64),
                space.coded_build_metric(&src, 64),
            );
            let far = (0..64)
                .map(|j| exact.distance(&src, 0, j))
                .fold(0.0, f32::max);
            for i in 0..64 {
                assert_eq!(coded.distance(&src, i, i), 0.0, "{space:?}");
                for j in 0..64 {
                    let (d, want) = (coded.distance(&src, i, j), exact.distance(&src, i, j));
                    assert!(d >= 0.0);
                    assert!((d - want).abs() <= 0.02 * far, "{space:?}: {d} vs {want}");
                }
            }
        }
        let far = crate::source::InMemoryVectorSource::new(vec![f32::MAX, f32::MIN], 1);
        assert_eq!(
            Space::L2.coded_build_metric(&far, 2).distance(&far, 0, 1),
            f32::MAX
        );
        let zero = crate::source::InMemoryVectorSource::new(vec![0.0; 8], 4);
        for &space in Space::ALL {
            assert_eq!(
                space.coded_build_metric(&zero, 2).distance(&zero, 0, 1),
                0.0
            );
        }
    }

    /// What a rebuild reserves for the codes is what they take.
    #[test]
    fn the_codes_take_a_byte_per_dimension_and_a_few_per_row() {
        let src = crate::source::InMemoryVectorSource::new(rows(17, 9, 40).concat(), 40);
        for &space in Space::ALL {
            let m = space.coded_build_metric(&src, 9);
            let codes = m.codes.as_ref().unwrap();
            let held = codes.codes.capacity() + codes.rows.capacity() * super::CODED_ROW_BYTES;
            assert_eq!(held, 9 * (40 + super::CODED_ROW_BYTES));
            assert_eq!(m.lifts.capacity(), 0);
        }
    }

    /// One coordinate that every row shares, hundreds of times the others, does
    /// not hide which rows are near.
    #[test]
    fn the_codes_keep_the_order_of_rows_that_share_a_large_coordinate() {
        let mut r = rows(16, 64, 32);
        for v in &mut r {
            v[5] += 2000.0;
        }
        let src = crate::source::InMemoryVectorSource::new(r.concat(), 32);
        for space in [Space::Cosine, Space::L2] {
            let coded = space.coded_build_metric(&src, 64);
            // In f64: near rows this far from the origin differ in the last
            // digits of an f32 cosine.
            let exact = |i: usize, j: usize| -> f64 {
                let unit = |v: &[f32]| -> Vec<f64> {
                    let n: f64 = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
                    let n = if space == Space::Cosine { n } else { 1.0 };
                    v.iter().map(|x| f64::from(*x) / n).collect()
                };
                let (a, b) = (unit(&r[i]), unit(&r[j]));
                a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum()
            };
            let mut found = 0;
            for i in 0..64u32 {
                let nearest = |d: &dyn Fn(u32) -> f64| {
                    (0..64)
                        .filter(|&j| j != i)
                        .min_by(|&a, &b| d(a).total_cmp(&d(b)))
                };
                let want = nearest(&|j| exact(i as usize, j as usize));
                found += u32::from(nearest(&|j| f64::from(coded.distance(&src, i, j))) == want);
            }
            assert!(found >= 58, "{space:?}: {found} of 64 nearest rows kept");
        }
    }

    /// One row a million times longer than the others does not hide which of
    /// them are near.
    #[test]
    fn the_codes_keep_the_order_of_rows_beside_a_huge_one() {
        let mut r = rows(18, 64, 32);
        r[7].iter_mut().for_each(|x| *x *= 1e6);
        let src = crate::source::InMemoryVectorSource::new(r.concat(), 32);
        let (exact, coded) = (
            Space::L2.build_metric(&src, 64),
            Space::L2.coded_build_metric(&src, 64),
        );
        let nearest = |m: &super::BuildMetric, i: u32| {
            (0..64)
                .filter(|&j| j != i)
                .min_by(|&a, &b| m.distance(&src, i, a).total_cmp(&m.distance(&src, i, b)))
        };
        let found = (0..64)
            .filter(|&i| i != 7 && nearest(&exact, i) == nearest(&coded, i))
            .count();
        assert!(found >= 58, "{found} of 63 nearest rows kept");
    }

    #[test]
    fn cosine_scores_are_bounded() {
        let (lo, hi) = Space::Cosine.score_bounds().expect("cosine is bounded");
        assert_eq!((lo, hi), (-1.0, 1.0));
        for a in rows(9, 16, 32) {
            for b in rows(10, 4, 32) {
                let s = Space::Cosine.similarity(&a, &b);
                assert!((lo..=hi).contains(&s), "{s}");
            }
        }
    }
}
