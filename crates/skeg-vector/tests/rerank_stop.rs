// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The re-rank stop of tq2 and tq4 indexes, switched on for this process.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use skeg_vector::{DiskVamanaIndex, QuantKind};

const DIM: usize = 128;
const K: usize = 10;

fn unit(rng: &mut StdRng) -> Vec<f32> {
    let v: Vec<f32> = (0..DIM).map(|_| rng.random_range(-1.0f32..1.0)).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / norm).collect()
}

/// Each query has `K` rows close to it among rows far from it, so the codes
/// alone tell them apart: the search reads fewer rows than its budget and
/// answers with the exact nearest ones.
#[test]
fn a_clear_result_takes_fewer_reads_and_loses_no_row() {
    // SAFETY: the only test of this process, before any search reads the switch.
    unsafe { std::env::set_var("SKEG_TQ24_ADAPTIVE_RR", "1") };
    for bits in [2, 4] {
        let mut rng = StdRng::seed_from_u64(11);
        let queries: Vec<Vec<f32>> = (0..20).map(|_| unit(&mut rng)).collect();
        let mut rows: Vec<Vec<f32>> = (0..3000).map(|_| unit(&mut rng)).collect();
        for (i, q) in queries.iter().enumerate() {
            for j in 0..K {
                let noise = unit(&mut rng);
                let pull = 0.3 + 0.03 * j as f32;
                rows[i * K + j] = q.iter().zip(&noise).map(|(a, b)| a + pull * b).collect();
            }
        }
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            tmp.path(),
            DIM,
            100,
            QuantKind::TurboQuant { bits },
        )
        .unwrap();
        for (id, v) in rows.iter().enumerate() {
            idx.insert(id as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        for (i, q) in queries.iter().enumerate() {
            let (hits, stats) = idx.search_with_l_stats(q, K, 200).unwrap();
            let stats = stats.unwrap();
            let mut got: Vec<u64> = hits.iter().map(|h| h.0).collect();
            got.sort_unstable();
            let want: Vec<u64> = (0..K as u64).map(|j| (i * K) as u64 + j).collect();
            assert_eq!(got, want, "bits {bits}, query {i}");
            assert_eq!(stats.adaptive_skips, 1, "bits {bits}, query {i}");
            assert!(
                stats.rerank_reads < stats.rerank_budget,
                "bits {bits}, query {i}: {} reads of {}",
                stats.rerank_reads,
                stats.rerank_budget
            );
        }
    }
}
