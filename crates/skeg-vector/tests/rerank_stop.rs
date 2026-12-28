// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The re-rank stop of tq2 and tq4 indexes, set in the index's contract.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use skeg_vector::contract::IndexContract;
use skeg_vector::{DiskVamanaIndex, Placement, QuantKind};

const DIM: usize = 128;
const K: usize = 10;

fn unit(rng: &mut StdRng) -> Vec<f32> {
    let v: Vec<f32> = (0..DIM).map(|_| rng.random_range(-1.0f32..1.0)).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / norm).collect()
}

/// Each query has `K` rows close to it among rows far from it, so the codes
/// alone tell them apart: with the stop the search reads fewer rows than its
/// budget, without it the whole budget, and both answer with the exact nearest.
/// The setting comes from the contract applied to the open index.
#[test]
fn a_clear_result_takes_fewer_reads_and_loses_no_row() {
    for (bits, stop) in [(2, true), (4, true), (2, false), (4, false)] {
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
        let mut contract = IndexContract::legacy_cosine(QuantKind::TurboQuant { bits }, 100);
        contract.rerank.stop = stop;
        let mut idx = DiskVamanaIndex::create_empty_with_contract(
            tmp.path(),
            DIM,
            &contract,
            Placement::default(),
        )
        .unwrap();
        for (id, v) in rows.iter().enumerate() {
            idx.insert(id as u64, v).unwrap();
        }
        idx.consolidate().unwrap().expect_clean();
        drop(idx);
        let mut idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        idx.apply_contract(&contract).unwrap();
        for (i, q) in queries.iter().enumerate() {
            let (hits, stats) = idx.search_with_l_stats(q, K, 200).unwrap();
            let stats = stats.unwrap();
            let mut got: Vec<u64> = hits.iter().map(|h| h.0).collect();
            got.sort_unstable();
            let want: Vec<u64> = (0..K as u64).map(|j| (i * K) as u64 + j).collect();
            let case = format!(
                "bits {bits}, stop {stop}, query {i}: {} reads of {}",
                stats.rerank_reads, stats.rerank_budget
            );
            assert_eq!(got, want, "{case}");
            assert_eq!(stats.adaptive_skips, u64::from(stop), "{case}");
            assert_eq!(stats.rerank_reads < stats.rerank_budget, stop, "{case}");
        }
    }
}
