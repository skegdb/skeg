#![allow(clippy::cast_precision_loss)]
//! What the filtered flat path costs to return `k` of many matches.
//!
//! The selection is what this is about, so the scoring is identical on both
//! sides of any comparison: one cosine per matching id, and then the question
//! of which `k` of them come back.
//!
//! Four shapes, because a selection that suits random scores can be the worst
//! possible choice for another: all-equal scores make a heap replace its
//! weakest on nearly every candidate, and already-ordered input makes a
//! partition shuffle an array that was already an answer.
//!
//! Medians and spread, not minima: the minimum is the luckiest round, and a
//! query that is usually slower is not made faster by having once been quick.
//!
//! `harness = false`, custom main.

use std::time::Instant;

use skeg_vector::{FlatIndex, QuantKind};

const ROUNDS: usize = 15;

fn vectors(n: usize, dim: usize) -> Vec<Vec<f32>> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 40) as f32 / 16_777_216.0 - 0.5
                })
                .collect()
        })
        .collect()
}

/// The ids a query is filtered to, in the order the caller passes them.
fn matches(shape: &str, n: usize) -> Vec<u64> {
    let ids: Vec<u64> = (0..n as u64).collect();
    match shape {
        // The scores follow the ids, so descending ids arrive best-first.
        "ordered" => ids.into_iter().rev().collect(),
        _ => ids,
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    println!("filtered flat top-k, {ROUNDS} rounds, median and p90");
    println!(
        "  {:>8} {:>5} {:>9} {:>7} {:>10} {:>10}",
        "shape", "dim", "matches", "k", "p50 us", "p90 us"
    );
    for dim in [4usize, 128] {
        for shape in ["random", "equal", "ordered"] {
            for n in [1_000usize, 100_000] {
                let rows = vectors(n, dim);
                let mut index = FlatIndex::new(dim, QuantKind::F32);
                for (i, v) in rows.iter().enumerate() {
                    // Every vector identical: every score identical too.
                    let v = if shape == "equal" { &rows[0] } else { v };
                    index.insert(i as u64, v);
                }
                let ids = matches(shape, n);
                let query = &rows[0];
                for k in [10usize, 100, 1_000, 10_000] {
                    if k > n {
                        continue;
                    }
                    let mut times = Vec::with_capacity(ROUNDS);
                    for _ in 0..ROUNDS {
                        let at = Instant::now();
                        let got = index.score_ids(query, &ids, k);
                        times.push(at.elapsed().as_secs_f64() * 1e6);
                        assert_eq!(got.len(), k.min(ids.len()));
                    }
                    times.sort_by(f64::total_cmp);
                    println!(
                        "  {shape:>8} {dim:>5} {n:>9} {k:>7} {:>10.0} {:>10.0}",
                        percentile(&times, 0.50),
                        percentile(&times, 0.90),
                    );
                }
            }
        }
    }
}
