// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A row ruled out by [`Exclude`](crate::Exclude) behaves as a tombstone on
//! every path a row can answer from: it takes no top-k slot, no re-rank read
//! and no place in a shortlist that a live row would have had.
//!
//! Every case puts rows that score above the winner under the exclusion, so
//! a path that lets them in answers one of them, and a path that drops them
//! only after they took the budget or the shortlist answers without the
//! winner. The exclusion names each row by id AND version, so a path that
//! hands the predicate any version other than the row's own lets it through.

use crate::{DiskVamanaIndex, FlatIndex, QuantKind, SearchPlan, VectorVersion};

/// The version every excluded row is written at, and the one the predicate
/// rules out.
const STALE: VectorVersion = VectorVersion::new(7);
const WINNER: u64 = 5;

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
}

fn query(dim: usize) -> Vec<f32> {
    let mut r = rng(1);
    (0..dim).map(|_| r()).collect()
}

/// `q` moved by `by` along a direction of its own: `by` small is a near copy.
fn near(q: &[f32], by: f32, seed: u64) -> Vec<f32> {
    let mut r = rng(seed);
    q.iter().map(|&x| x + by * r()).collect()
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    d / (n(a) * n(b))
}

/// Ids from 1000 on, `count` of them, each a near copy of `q` closer to it
/// than the winner is.
fn stale_rows(q: &[f32], count: usize) -> Vec<(u64, Vec<f32>)> {
    (0..count as u64)
        .map(|i| (1000 + i, near(q, 0.002, 100 + i)))
        .collect()
}

fn winner(q: &[f32]) -> Vec<f32> {
    near(q, 0.15, 99)
}

/// Rows `0..n` other than the winner: nowhere near `q`.
fn others(dim: usize, n: u64) -> Vec<(u64, Vec<f32>)> {
    (0..n)
        .filter(|&id| id != WINNER)
        .map(|id| {
            let mut r = rng(1000 + id);
            (id, (0..dim).map(|_| r()).collect())
        })
        .collect()
}

fn excluded(id: u64, v: VectorVersion) -> bool {
    id >= 1000 && v == STALE
}

fn ids(hits: &[(u64, f32)]) -> Vec<u64> {
    hits.iter().map(|h| h.0).collect()
}

fn flat(kind: QuantKind, dim: usize, stale: usize) -> (FlatIndex, Vec<f32>) {
    let q = query(dim);
    let mut idx = FlatIndex::new(dim, kind);
    for (id, v) in others(dim, 32) {
        idx.insert_versioned(id, &v, VectorVersion::new(1));
    }
    idx.insert_versioned(WINNER, &winner(&q), VectorVersion::new(1));
    for (id, v) in stale_rows(&q, stale) {
        idx.insert_versioned(id, &v, STALE);
    }
    assert!(
        cos(&q, &winner(&q)) < cos(&q, &stale_rows(&q, 1)[0].1),
        "the stale rows outscore the winner"
    );
    (idx, q)
}

#[test]
fn flat_exact_answers_past_an_excluded_row() {
    let (mut idx, q) = flat(QuantKind::F32, 32, 4);
    let (hits, _) = idx.search_stats_excluding(&q, 1, Some(&excluded));
    assert_eq!(
        ids(&hits),
        vec![WINNER],
        "flat exact: an excluded row answered"
    );
}

#[test]
fn flat_quantized_reads_no_excluded_row() {
    let (mut idx, q) = flat(QuantKind::Int8, 32, 4);
    let live = idx.len() as u64;
    let (hits, stats) = idx.search_stats_excluding(&q, 1, Some(&excluded));
    let stats = stats.expect("a search ran");
    assert_eq!(
        (ids(&hits), stats.rerank_reads),
        (vec![WINNER], live - 4),
        "flat int8: answer and re-rank reads (budget {})",
        stats.rerank_budget
    );
}

#[test]
fn flat_block_reads_no_excluded_row() {
    let (mut idx, q) = flat(QuantKind::TurboQuant { bits: 4 }, 32, 4);
    let live = idx.len() as u64;
    let (hits, stats) = idx.search_stats_excluding(&q, 1, Some(&excluded));
    let stats = stats.expect("a search ran");
    assert!(
        idx.search_block_tq4(&q, 1).is_some(),
        "the block path serves this index"
    );
    assert_eq!(
        (ids(&hits), stats.rerank_reads),
        (vec![WINNER], live - 4),
        "flat tq4 block: answer and re-rank reads (budget {})",
        stats.rerank_budget
    );
}

fn disk(dir: &std::path::Path, dim: usize) -> DiskVamanaIndex {
    let mut idx = DiskVamanaIndex::create_empty(dir, dim, 64).unwrap();
    idx.set_auto_flush(false);
    idx
}

fn put(idx: &mut DiskVamanaIndex, rows: &[(u64, Vec<f32>)], v: VectorVersion) {
    for (id, x) in rows {
        idx.insert_versioned(*id, x, v).unwrap();
    }
}

/// More excluded rows than the re-rank budget (64 at k=1), all of them
/// ahead of the winner by proxy: read before they are ruled out, they spend
/// the whole budget and the winner is never read.
#[test]
fn vamana_base_spends_no_rerank_read_on_an_excluded_row() {
    let dim = 32;
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = disk(tmp.path(), dim);
    let q = query(dim);
    put(&mut idx, &others(dim, 100), VectorVersion::new(1));
    put(&mut idx, &[(WINNER, winner(&q))], VectorVersion::new(1));
    put(&mut idx, &stale_rows(&q, 80), STALE);
    let job = idx.consolidate_begin().unwrap().expect("rows to fold");
    let built = job.build(tmp.path()).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    assert_eq!(idx.run_count(), 0);
    // The walk reaches the winner: exclusion is what this test is about,
    // not whether a walk finds a row.
    let (all, _) = idx.search_with_l_stats(&q, 181, 512).unwrap();
    assert!(ids(&all).contains(&WINNER), "the walk reaches the winner");
    let (hits, stats) = idx
        .search_with_l_stats_excluding(&q, 1, 512, Some(&excluded))
        .unwrap();
    let stats = stats.expect("a search ran");
    assert_eq!(stats.plan, SearchPlan::Walk);
    assert_eq!(
        ids(&hits),
        vec![WINNER],
        "vamana base: excluded rows answered or took the re-rank budget ({} reads, {} candidates)",
        stats.rerank_reads,
        stats.candidates
    );
}

/// A run scanned under debt keeps a shortlist of 16 at k=1. Excluded rows
/// that take its places before they are ruled out push the winner out of
/// it.
#[test]
fn vamana_debt_scan_keeps_no_excluded_row_in_its_shortlist() {
    let dim = 8;
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
    let q = query(dim);
    put(&mut idx, &stale_rows(&q, 40), STALE);
    put(&mut idx, &[(WINNER, winner(&q))], VectorVersion::new(1));
    let fill = others(dim, DiskVamanaIndex::FLUSH as u64 + 200);
    put(&mut idx, &fill, VectorVersion::new(1));
    assert!(idx.run_count() > 0, "the first rows went to a run");
    let (hits, stats) = idx
        .search_with_l_stats_excluding(&q, 1, 0, Some(&excluded))
        .unwrap();
    let stats = stats.expect("a search ran");
    assert!(
        stats.run_scan_fallbacks > 0,
        "the run was scanned under debt"
    );
    assert_eq!(
        ids(&hits),
        vec![WINNER],
        "vamana debt scan: an excluded row answered or took the winner's place"
    );
}

#[test]
fn vamana_delta_answers_past_an_excluded_row() {
    let dim = 16;
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = disk(tmp.path(), dim);
    let q = query(dim);
    put(&mut idx, &others(dim, 20), VectorVersion::new(1));
    put(&mut idx, &[(WINNER, winner(&q))], VectorVersion::new(1));
    put(&mut idx, &stale_rows(&q, 3), STALE);
    let (hits, _) = idx
        .search_with_l_stats_excluding(&q, 1, 0, Some(&excluded))
        .unwrap();
    assert_eq!(
        ids(&hits),
        vec![WINNER],
        "vamana delta: an excluded row answered"
    );
}

#[test]
fn vamana_flush_staging_answers_past_an_excluded_row() {
    let dim = 16;
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx = disk(tmp.path(), dim);
    let q = query(dim);
    put(&mut idx, &others(dim, 20), VectorVersion::new(1));
    put(&mut idx, &[(WINNER, winner(&q))], VectorVersion::new(1));
    put(&mut idx, &stale_rows(&q, 3), STALE);
    let _job = idx
        .flush_begin()
        .unwrap()
        .expect("the delta moves to the staging");
    let (hits, _) = idx
        .search_with_l_stats_excluding(&q, 1, 0, Some(&excluded))
        .unwrap();
    assert_eq!(
        ids(&hits),
        vec![WINNER],
        "vamana flush staging: an excluded row answered"
    );
}

/// The rows the predicate does not rule out answer as they did without it.
#[test]
fn an_exclusion_that_rules_nothing_out_changes_no_answer() {
    let (mut idx, q) = flat(QuantKind::Int8, 32, 4);
    let plain = idx.search_stats(&q, 10).0;
    let none = idx.search_stats_excluding(&q, 10, Some(&|_, _| false)).0;
    assert_eq!(plain, none);
}
