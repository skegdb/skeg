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

use skeg_simd::{cosine_f32, cosine_f32_normed, norm_f32};

/// The metric of an index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Space {
    /// Cosine of the angle: the score lies in `[-1, 1]`, and the norm of a
    /// vector never changes its rank.
    #[default]
    Cosine,
}

impl Space {
    /// Every space this build knows, in the order its names are listed.
    pub const ALL: &'static [Space] = &[Space::Cosine];

    /// The name a request and a reply use for this space.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Space::Cosine => "cosine",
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
        }
    }

    /// What [`similarity_normed`](Self::similarity_normed) needs to know
    /// about `a`, computed once for many comparisons.
    #[inline]
    #[must_use]
    pub fn query_norm(self, a: &[f32]) -> f32 {
        match self {
            Self::Cosine => norm_f32(a),
        }
    }

    /// [`similarity`](Self::similarity) with `a`'s part taken from
    /// [`query_norm`](Self::query_norm).
    #[inline]
    #[must_use]
    pub fn similarity_normed(self, a: &[f32], a_norm: f32, b: &[f32]) -> f32 {
        match self {
            Self::Cosine => cosine_f32_normed(a, a_norm, b),
        }
    }

    /// The distance the graph orders by: smaller is closer.
    #[inline]
    #[must_use]
    pub fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        self.score_of(self.similarity(a, b))
    }

    /// The score a [`distance`](Self::distance) stands for, and the distance
    /// a score stands for: for cosine the map `x -> 1 - x` is its own inverse,
    /// up to f32 rounding.
    #[inline]
    #[must_use]
    pub fn score_of(self, distance: f32) -> f32 {
        match self {
            Self::Cosine => 1.0 - distance,
        }
    }

    /// `v` as the compact proxies (int8 walk, quantised codes, IVF probe)
    /// compare it. Their scores are dot products, which follow the cosine
    /// order only between unit vectors, so cosine scales `v` to unit length.
    /// A zero vector stays as it is.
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
    /// norm for cosine. Zero means `v` is left as it is.
    #[must_use]
    pub fn proxy_divisor(self, v: &[f32]) -> f32 {
        match self {
            Self::Cosine => v.iter().map(|x| x * x).sum::<f32>().sqrt(),
        }
    }

    /// The range every score of this space lies in, for the callers that
    /// bound a candidate by its score (adaptive rerank, margins). `None`
    /// means scores have no bound, and those callers must not assume one.
    #[must_use]
    pub fn score_bounds(self) -> Option<(f32, f32)> {
        match self {
            Self::Cosine => Some((-1.0, 1.0)),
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
