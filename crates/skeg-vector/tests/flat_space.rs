// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A flat index in the dot and L2 spaces, against brute force.

use skeg_vector::{FlatIndex, QuantKind, Space};

const DIM: usize = 64;
const K: usize = 10;
const TQ2: QuantKind = QuantKind::TurboQuant { bits: 2 };
const TQ4: QuantKind = QuantKind::TurboQuant { bits: 4 };

/// Deterministic noise in `[-1, 1)`.
fn noise(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// Rows of very different lengths, a factor of 20 between shortest and longest.
/// `lean` pulls every row toward one shared direction, making a narrow cone.
fn cone(n: usize, seed: u64, lean: f32) -> Vec<Vec<f32>> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let len = 0.25 + (i * 37 % 100) as f32 / 20.0;
            (0..DIM).map(|_| (noise(&mut s) + lean) * len).collect()
        })
        .collect()
}

fn rows(n: usize, seed: u64) -> Vec<Vec<f32>> {
    cone(n, seed, 0.0)
}

fn index(kind: QuantKind, space: Space, data: &[Vec<f32>]) -> FlatIndex {
    let mut idx = FlatIndex::with_space(DIM, kind, space);
    for (id, v) in data.iter().enumerate() {
        idx.insert(id as u64, v);
    }
    idx
}

fn brute(space: Space, data: &[(u64, &[f32])], q: &[f32]) -> Vec<(u64, f32)> {
    let mut all: Vec<(u64, f32)> = data
        .iter()
        .map(|&(id, v)| (id, space.similarity(q, v)))
        .collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    all.truncate(K);
    all
}

fn all_rows(data: &[Vec<f32>]) -> Vec<(u64, &[f32])> {
    data.iter()
        .enumerate()
        .map(|(i, v)| (i as u64, v.as_slice()))
        .collect()
}

/// Recall@10 over the queries, with every returned score checked exact.
fn recall(idx: &mut FlatIndex, space: Space, data: &[(u64, &[f32])], lean: f32) -> f32 {
    let queries = cone(40, 99, lean);
    let mut found = 0;
    for q in &queries {
        let want = brute(space, data, q);
        let got = idx.search(q, K);
        assert_eq!(got.len(), K);
        for &(id, score) in &got {
            let row = data.iter().find(|r| r.0 == id).expect("a live row").1;
            assert_eq!(score.to_bits(), space.similarity(q, row).to_bits());
        }
        found += got
            .iter()
            .filter(|h| want.iter().any(|w| w.0 == h.0))
            .count();
    }
    found as f32 / (queries.len() * K) as f32
}

#[test]
fn an_f32_flat_index_answers_as_brute_force_in_dot_and_l2() {
    let data = rows(500, 1);
    for space in [Space::Dot, Space::L2] {
        let mut idx = index(QuantKind::F32, space, &data);
        for q in &rows(20, 2) {
            assert_eq!(
                idx.search(q, K),
                brute(space, &all_rows(&data), q),
                "{space:?}"
            );
        }
    }
}

#[test]
fn coded_flat_indexes_rank_in_dot_and_l2_as_well_as_in_cosine() {
    // Far more rows than are reranked, so the codes decide the answer, and
    // more than one block, so tq4 would take the block path if it were allowed.
    for lean in [0.0, 3.0] {
        let data = cone(3000, 1, lean);
        let live = all_rows(&data);
        // Cosine on rows with no shared direction is what the codes can do.
        let centred = rows(3000, 1);
        for kind in [TQ2, TQ4] {
            let mut plain = index(kind, Space::Cosine, &centred);
            let cosine = recall(&mut plain, Space::Cosine, &all_rows(&centred), 0.0);
            for space in [Space::Dot, Space::L2] {
                let got = recall(&mut index(kind, space, &data), space, &live, lean);
                assert!(
                    got >= cosine - 0.05,
                    "{kind:?} {space:?} lean {lean}: {got}, cosine {cosine}"
                );
            }
        }
    }
}

#[test]
fn coded_flat_indexes_stay_right_across_writes_and_deletes() {
    let data = rows(1000, 1);
    let fresh = rows(2, 7);
    // A long row, and one rewritten in place, both past the old codes.
    let long: Vec<f32> = fresh[0].iter().map(|x| x * 40.0).collect();
    for kind in [TQ2, TQ4] {
        for space in [Space::Dot, Space::L2] {
            let mut idx = index(kind, space, &data);
            idx.search(&data[0], K);
            idx.insert(5000, &long);
            idx.insert(3, &fresh[1]);
            assert_eq!(
                idx.search(&long, 1)[0].0,
                5000,
                "{kind:?} {space:?}: written"
            );
            assert_eq!(idx.search(&fresh[1], K).len(), K);
            assert!(idx.delete(5000));
            assert!(
                idx.search(&long, K).iter().all(|h| h.0 != 5000),
                "{kind:?} {space:?}: deleted"
            );
            let mut live = all_rows(&data);
            live[3].1 = &fresh[1];
            let cosine = recall(
                &mut index(kind, Space::Cosine, &data),
                Space::Cosine,
                &all_rows(&data),
                0.0,
            );
            let got = recall(&mut idx, space, &live, 0.0);
            assert!(
                got >= cosine - 0.05,
                "{kind:?} {space:?}: {got}, cosine {cosine}"
            );
        }
    }
}

/// Shapes where the rows give the codes no spread or no mean direction. All
/// rows fit in the candidate width, so the answer is brute force's.
#[test]
fn coded_flat_indexes_answer_exactly_on_degenerate_rows() {
    let one = rows(1, 5);
    let same = vec![one[0].clone(); 40];
    // Every row beside its opposite: the mean, and so the axis, is zero.
    let opposite: Vec<Vec<f32>> = rows(20, 6)
        .into_iter()
        .flat_map(|v| [v.iter().map(|x| -x).collect(), v])
        .collect();
    let zero = vec![vec![0.0; DIM]; 5];
    for (what, data) in [
        ("one row", &one),
        ("equal rows", &same),
        ("opposite rows", &opposite),
        ("zero rows", &zero),
    ] {
        for kind in [TQ2, TQ4] {
            for space in [Space::Dot, Space::L2] {
                let mut idx = index(kind, space, data);
                for q in rows(5, 8).iter().chain(&data[..1]) {
                    assert_eq!(
                        idx.search(q, K),
                        brute(space, &all_rows(data), q),
                        "{what}, {kind:?} {space:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn coded_flat_indexes_answer_when_every_row_was_deleted_and_one_comes_back() {
    let data = rows(100, 1);
    let back = &rows(1, 9)[0];
    for kind in [TQ2, TQ4] {
        for space in [Space::Dot, Space::L2] {
            let what = format!("{kind:?} {space:?}");
            let mut idx = index(kind, space, &data);
            assert_eq!(idx.search(&data[0], K).len(), K, "{what}");
            for id in 0..data.len() as u64 {
                assert!(idx.delete(id), "{what}");
            }
            assert!(idx.search(&data[0], K).is_empty(), "{what}: all deleted");
            idx.insert(42, back);
            assert_eq!(
                idx.search(&data[0], K),
                [(42, space.similarity(&data[0], back))],
                "{what}: one back"
            );
        }
    }
}

/// Deleted rows stay in storage and in the mean the axis comes from. Long
/// ones pointing elsewhere must not cost the live ones recall.
#[test]
fn deleted_rows_do_not_cost_the_live_ones_recall() {
    let lean = 3.0;
    let data = cone(3000, 1, lean);
    for scale in [1.0, 1000.0] {
        // Signs that alternate: at a right angle to the live rows' direction.
        let dead: Vec<Vec<f32>> = cone(1500, 11, lean)
            .into_iter()
            .map(|v| {
                let sign = |d| if d % 2 == 0 { scale } else { -scale };
                v.iter().enumerate().map(|(d, x)| x * sign(d)).collect()
            })
            .collect();
        for kind in [TQ2, TQ4] {
            for space in [Space::Dot, Space::L2] {
                let clean = recall(
                    &mut index(kind, space, &data),
                    space,
                    &all_rows(&data),
                    lean,
                );
                let mut idx = index(kind, space, &data);
                for (i, v) in dead.iter().enumerate() {
                    idx.insert(10_000 + i as u64, v);
                    idx.delete(10_000 + i as u64);
                }
                let got = recall(&mut idx, space, &all_rows(&data), lean);
                println!("{kind:?} {space:?} dead x{scale}: {got}, clean {clean}");
                assert!(
                    got >= clean - 0.05,
                    "{kind:?} {space:?} dead x{scale}: {got}, clean {clean}"
                );
            }
        }
    }
}

#[test]
#[should_panic(expected = "served: f32, tq2, tq4")]
fn a_code_that_drops_the_length_is_refused_in_dot() {
    let _ = FlatIndex::with_space(DIM, QuantKind::Int8, Space::Dot);
}
