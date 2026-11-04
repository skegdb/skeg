// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Focused review probes; experimental algorithms do not enter production.
use super::FlatIndex;
use std::cmp::Ordering;
use std::hint::black_box;
use std::time::Instant;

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

fn score_in_bounded_blocks(index: &FlatIndex, query: &[f32], ids: &[u64], k: usize) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    assert!(k <= 128, "this experimental path only targets small k");
    let limit = k + 512;
    let mut hits = Vec::with_capacity(limit);
    for &id in ids {
        let Some(&row) = index.id_to_row.get(&id) else {
            continue;
        };
        if !index.live.contains(row) {
            continue;
        }
        hits.push((id, index.cosine(query, row)));
        if hits.len() == limit {
            hits.select_nth_unstable_by(k, order);
            hits.truncate(k);
        }
    }
    if hits.len() > k {
        hits.select_nth_unstable_by(k, order);
        hits.truncate(k);
    }
    hits.sort_unstable_by(order);
    hits
}

#[test]
fn bounded_block_probe_preserves_results_and_its_memory_bound() {
    let mut index = FlatIndex::new(4, crate::QuantKind::F32);
    for id in 0..2000 {
        index.insert(id, &[id as f32, 1.0, 0.0, 0.0]);
    }
    for id in [4, 8, 20] {
        assert!(index.delete(id));
    }
    let mut ids: Vec<_> = (0..2010).rev().collect();
    ids.extend([1, 1, 13]);
    let query = [1.0, 0.0, 0.0, 0.0];
    let expected = index.score_ids(&query, &ids, ids.len());
    for k in [0, 1, 10, 100, 128] {
        let before = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        let result = score_in_bounded_blocks(&index, &query, &ids, k);
        let peak = crate::counting_allocator::peak_bytes() - before;
        assert_eq!(result, expected[..k]);
        assert!(
            peak <= ((k + 512) * std::mem::size_of::<Hit>() + 4096) as isize,
            "block scratch exceeded its declared bound: {peak}"
        );
    }
}

#[test]
#[ignore = "release diagnostic, caller order and small-k worst case"]
fn profile_public_small_k_input_orders() {
    const N: usize = 100_000;
    let query = [1.0, 0.0, 0.0, 0.0];
    println!("shape,k,round,variant,ns");
    for equal in [false, true] {
        let mut index = FlatIndex::new(4, crate::QuantKind::F32);
        for id in 0..N {
            let x = if equal { 0.5 } else { id as f32 / N as f32 };
            index.insert(id as u64, &[x, (1.0 - x * x).sqrt(), 0.0, 0.0]);
        }
        let ids: Vec<u64> = (0..N as u64).collect();
        let expected = index.score_ids(&query, &ids, N);
        let best: Vec<_> = expected.iter().map(|h| h.0).collect();
        let worst: Vec<_> = best.iter().rev().copied().collect();
        let mut shuffled = best.clone();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for at in (1..shuffled.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            shuffled.swap(at, state as usize % (at + 1));
        }
        // Use the measured scores, not the id order, to define each shape.
        assert!(
            expected
                .windows(2)
                .all(|w| order(&w[0], &w[1]) != Ordering::Greater)
        );
        for k in [10, 100, 128] {
            for round in 0..14 {
                for i in 0..3 {
                    let shape = (i + round) % 3;
                    let (name, candidates) = match (equal, shape) {
                        (false, 0) => ("best_first", &best),
                        (false, 1) => ("worst_first", &worst),
                        (false, _) => ("shuffled", &shuffled),
                        (true, 0) => ("equal_best_id_first", &best),
                        (true, 1) => ("equal_worst_id_first", &worst),
                        (true, _) => ("equal_shuffled", &shuffled),
                    };
                    for j in 0..2 {
                        let blocks = (j + round) % 2 == 1;
                        let start = Instant::now();
                        let result = black_box(if blocks {
                            score_in_bounded_blocks(&index, &query, candidates, k)
                        } else {
                            index.score_ids(&query, candidates, k)
                        });
                        let elapsed = start.elapsed().as_nanos();
                        assert_eq!(result, expected[..k]);
                        if round >= 2 {
                            let variant = if blocks { "blocks" } else { "current" };
                            println!("{name},{k},{},{variant},{elapsed}", round - 2);
                        }
                    }
                }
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

fn partition(mut hits: Vec<Hit>, k: usize) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    if k < hits.len() {
        hits.select_nth_unstable_by(k, order);
        hits.truncate(k);
    }
    hits.sort_unstable_by(order);
    hits
}

fn lazy_sort(mut hits: Vec<Hit>, k: usize) -> Vec<Hit> {
    hits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hits.truncate(k);
    hits
}

fn ordered_partition(mut hits: Vec<Hit>, k: usize) -> Vec<Hit> {
    if hits.is_sorted_by(|a, b| order(a, b) != Ordering::Greater) {
        hits.truncate(k);
        return hits;
    }
    if hits.is_sorted_by(|a, b| order(a, b) != Ordering::Less) {
        hits.reverse();
        hits.truncate(k);
        return hits;
    }
    partition(hits, k)
}

#[derive(Clone, Copy)]
struct Worst(Hit);
impl PartialEq for Worst {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Worst {}
impl PartialOrd for Worst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Worst {
    fn cmp(&self, other: &Self) -> Ordering {
        order(&self.0, &other.0)
    }
}

fn root_heap(hits: Vec<Hit>, k: usize) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let mut heap = std::collections::BinaryHeap::with_capacity(k.min(hits.len()));
    for hit in hits {
        if heap.len() < k {
            heap.push(Worst(hit));
        } else if heap
            .peek()
            .is_some_and(|worst| order(&hit, &worst.0) == Ordering::Less)
        {
            *heap.peek_mut().unwrap() = Worst(hit);
        }
    }
    let mut result: Vec<Hit> = heap.into_iter().map(|hit| hit.0).collect();
    result.sort_unstable_by(order);
    result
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
            assert_eq!(partition(hits.clone(), k), want);
            assert_eq!(lazy_sort(hits.clone(), k), want);
            assert_eq!(ordered_partition(hits.clone(), k), want);
            assert_eq!(root_heap(hits.clone(), k), want);
        }
    }
}

#[test]
fn experimental_selectors_match_one_order_even_for_special_float_bits() {
    let values = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_0001),
        0.5,
        -0.5,
    ];
    let hits: Vec<Hit> = (0..128)
        .map(|id| (id, values[id as usize % values.len()]))
        .collect();
    for k in [0, 1, 7, 8, 9, 64, 128, 129, usize::MAX] {
        let want = bits(&full_sort(hits.clone(), k));
        assert_eq!(bits(&partition(hits.clone(), k)), want);
        assert_eq!(bits(&ordered_partition(hits.clone(), k)), want);
        assert_eq!(bits(&root_heap(hits.clone(), k)), want);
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

#[test]
#[ignore = "release diagnostic, isolated; prints individual samples, no timing assertions"]
fn profile_selection_alternatives() {
    type Select = fn(Vec<Hit>, usize) -> Vec<Hit>;
    let variants: [(&str, Select); 6] = [
        ("current", FlatIndex::best_k),
        ("sort", full_sort),
        ("partition", partition),
        ("lazy_sort", lazy_sort),
        ("ordered_partition", ordered_partition),
        ("root_heap", root_heap),
    ];
    println!("shape,n,k,round,variant,ns");
    for shape in 0..4 {
        let source = scores(100_000, shape);
        for k in [10, 100, 1000, 5000, 6250, 10000, 90000] {
            let expected = full_sort(source.clone(), k);
            for round in 0..14 {
                for i in 0..variants.len() {
                    let (name, select) = variants[(i + round) % variants.len()];
                    let input = black_box(source.clone()); // same materialized scores, outside timing
                    let start = Instant::now();
                    let result = black_box(select(input, k));
                    let elapsed = start.elapsed().as_nanos();
                    assert_eq!(result, expected, "{name}, shape={shape}, k={k}");
                    if round >= 2 {
                        println!("{shape},100000,{k},{},{name},{elapsed}", round - 2);
                    }
                }
            }
        }
    }
}
