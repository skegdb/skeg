//! What the filtered flat path costs to return `k` of many matches.
//!
//! The selection is the part under test, so the scoring is the same on both
//! sides of any comparison: one cosine per matching id, and then the question
//! of which `k` of them come back.
//!
//! `harness = false`, custom main, min-of-rounds.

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

fn main() {
    println!("filtered flat top-k, min of {ROUNDS} rounds");
    println!("  {:>7} {:>9} {:>7} {:>12}", "dim", "matches", "k", "us");
    for dim in [4usize, 128] {
        let rows = vectors(100_000, dim);
        let mut index = FlatIndex::new(dim, QuantKind::F32);
        for (i, v) in rows.iter().enumerate() {
            index.insert(i as u64, v);
        }
        let query = &rows[0];
        let ids: Vec<u64> = (0..100_000u64).collect();
        for k in [10usize, 100, 1_000, 5_000, 10_000] {
            let mut best = f64::MAX;
            for _ in 0..ROUNDS {
                let at = Instant::now();
                let got = index.score_ids(query, &ids, k);
                best = best.min(at.elapsed().as_secs_f64() * 1e6);
                assert_eq!(got.len(), k.min(ids.len()));
            }
            println!("  {dim:>7} {:>9} {k:>7} {best:>12.0}", ids.len());
        }
    }
}
