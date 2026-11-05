// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The flat index's top-k selection against a full sort: flush boundaries, ties,
//! signed zero, NaN, dead and missing ids.
use super::FlatIndex;
use std::cmp::Ordering;

type Hit = (u64, f32);

#[test]
fn production_blocks_match_total_order_at_every_flush_boundary() {
    // Compare bits, not float equality: signed zeros and NaN payloads are
    // part of the total order, and duplicate hits retain their multiplicity.
    let bits = [
        0,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0001,
        0x7fc0_0002,
        0xffc0_0001,
        0x3f80_0000,
    ];
    for k in [0usize, 1, 10, 127, 128] {
        let block = k + FlatIndex::SELECTION_BLOCK;
        for n in [
            0,
            k,
            k + 1,
            block - 1,
            block,
            block + 1,
            block + 512 - 1,
            block + 512,
            block + 512 + 1,
            4097,
        ] {
            let hits: Vec<Hit> = (0..n)
                .map(|i| ((i % 37) as u64, f32::from_bits(bits[i % bits.len()])))
                .collect();
            let mut expected = hits.clone();
            expected.sort_unstable_by(order);
            expected.truncate(k);
            for shape in 0..3 {
                let mut input = hits.clone();
                if shape != 0 {
                    input.sort_unstable_by(order);
                }
                if shape == 2 {
                    input.reverse();
                }
                let result = FlatIndex::best_k_from(input.into_iter(), k);
                let exact = |v: &[Hit]| {
                    v.iter()
                        .map(|(id, score)| (*id, score.to_bits()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    exact(&result),
                    exact(&expected),
                    "k={k}, n={n}, shape={shape}"
                );
                assert_eq!(
                    result.capacity(),
                    result.len(),
                    "scratch retained in the response"
                );
            }
        }
    }
}

fn order(a: &Hit, b: &Hit) -> Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

fn full_sort(mut hits: Vec<Hit>, k: usize) -> Vec<Hit> {
    hits.sort_unstable_by(order);
    hits.truncate(k);
    hits
}

fn bits(hits: &[Hit]) -> Vec<(u64, u32)> {
    hits.iter()
        .map(|&(id, score)| (id, score.to_bits()))
        .collect()
}

fn scores(n: usize, shape: usize) -> Vec<Hit> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let score = match shape {
                0 => (state >> 40) as f32 / 16_777_216.0,
                1 => 0.5,
                2 => i as f32,
                _ => (n - i) as f32,
            };
            ((n - i) as u64, score)
        })
        .collect()
}

#[test]
fn signed_zero_selection_agrees_with_the_production_sort_order() {
    let mut hits = vec![(0, -0.0), (1, 0.0)];
    hits.extend((2..64).map(|id| (id, -1.0)));
    assert_eq!(
        bits(&FlatIndex::best_k(hits.clone(), 1)),
        bits(&full_sort(hits, 1))
    );
}

#[test]
fn nan_selection_agrees_with_the_production_sort_order() {
    let mut hits = vec![(0, f32::from_bits(0xffc0_0001)), (1, 0.5)];
    hits.extend((2..64).map(|id| (id, -1.0)));
    assert_eq!(
        bits(&FlatIndex::best_k(hits.clone(), 1)),
        bits(&full_sort(hits, 1))
    );
}

#[test]
fn finite_vectors_keep_the_same_best_id_when_k_crosses_the_switch() {
    let q = [1e-15, 1e10, 0.0, 0.0];
    let mut index = FlatIndex::new(4, crate::QuantKind::F32);
    index.insert(0, &[-1e-15, 0.0, 1e10, 0.0]);
    index.insert(1, &[1e-15, 0.0, 1e10, 0.0]);
    for id in 2..64 {
        index.insert(id, &[-1e-15, -1e10, 0.0, 0.0]);
    }
    // Finite inputs, finite norms: opposite tiny dot products underflow only
    // in the final division, yielding the two signs of zero.
    assert_eq!(index.cosine(&q, 0).to_bits(), (-0.0f32).to_bits());
    assert_eq!(index.cosine(&q, 1).to_bits(), 0.0f32.to_bits());
    let ids: Vec<u64> = (0..64).collect();
    let narrow = index.score_ids(&q, &ids, 1);
    let wide = index.score_ids(&q, &ids, 4);
    assert_eq!(
        bits(&narrow),
        bits(&wide[..1]),
        "asking for more results changed the best result"
    );
}

#[test]
fn selectors_agree_around_the_actual_switch_and_on_input_orders() {
    for shape in 0..4 {
        let hits = scores(1000, shape);
        for k in [0, 1, 10, 61, 62, 63, 64, 500, 999, 1000, 1001] {
            let want = full_sort(hits.clone(), k);
            assert_eq!(
                FlatIndex::best_k(hits.clone(), k),
                want,
                "shape={shape}, k={k}"
            );
        }
    }
}

#[test]
fn filtered_selection_skips_dead_and_missing_ids_and_preserves_ties() {
    let mut index = FlatIndex::new(4, crate::QuantKind::F32);
    for id in 0..128 {
        index.insert(id, &[1.0, 0.0, 0.0, 0.0]);
    }
    for id in [0, 3, 19, 97] {
        assert!(index.delete(id));
    }
    let mut ids: Vec<u64> = (0..140).rev().collect();
    ids.extend([4, 4, 6]);
    let mut wanted: Vec<Hit> = ids
        .iter()
        .filter(|id| **id < 128 && ![0, 3, 19, 97].contains(id))
        .map(|&id| (id, 1.0))
        .collect();
    wanted.sort_unstable_by(order);
    for k in [0, 1, 7, 8, 9, 64, 200] {
        assert_eq!(
            index.score_ids(&[1.0, 0.0, 0.0, 0.0], &ids, k),
            wanted[..k.min(wanted.len())]
        );
    }
}
