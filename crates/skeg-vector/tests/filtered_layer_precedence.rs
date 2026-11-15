// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A filtered search resolves every matching id to its newest copy, with the
//! same precedence a point lookup uses: tombstone, then delta, then the rows
//! an in-flight flush holds, then the runs newest first, then the base. The
//! barrier is a flush begun and not finished: its rows live only in the
//! staged buffer. The oracle is the id AND its score against the current
//! vector - a stale copy can come back with the right id.
#![cfg(unix)]

use std::path::Path;

use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

const DIM: usize = 16;

/// Distinct seeds give distinct, unrelated vectors (xorshift over a mixed
/// seed): no two rows tie, so a score says which copy was read.
fn vec_of(seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

fn make(dir: &Path, n: u64) -> DiskVamanaIndex {
    let ids: Vec<u64> = (0..n).collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| vec_of(i)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    let mut idx = DiskVamanaIndex::open(dir).unwrap();
    idx.set_auto_flush(false);
    idx
}

fn search(idx: &DiskVamanaIndex, q: &[f32], s: &[u64], k: usize) -> Vec<(u64, f32)> {
    idx.search_filtered_hybrid_stats(q, s, k, 64).unwrap().0
}

/// `id` comes back, scored against `current`.
fn served_as(idx: &DiskVamanaIndex, s: &[u64], id: u64, current: &[f32], what: &str) {
    let hits = search(idx, current, s, s.len());
    let got = hits
        .iter()
        .find(|h| h.0 == id)
        .unwrap_or_else(|| panic!("{what}: id {id} missing from {hits:?}"));
    let want = cosine(current, current);
    assert!(
        (got.1 - want).abs() < 1e-4,
        "{what}: id {id} scored {} against its current vector, want {want}",
        got.1
    );
    assert_eq!(
        idx.get(id).unwrap().as_deref(),
        Some(current),
        "{what}: get disagrees"
    );
}

fn absent(idx: &DiskVamanaIndex, s: &[u64], id: u64, q: &[f32], what: &str) {
    let hits = search(idx, q, s, s.len());
    assert!(
        hits.iter().all(|h| h.0 != id),
        "{what}: deleted id {id} returned: {hits:?}"
    );
}

#[test]
fn a_row_only_in_a_flush_in_flight_is_found() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 64);
    let v = vec_of(9000);
    idx.insert(9000, &v).unwrap();
    let job = idx.flush_begin().unwrap().unwrap();
    served_as(&idx, &[9000], 9000, &v, "in flight");
    served_as(&idx, &[3, 9000, 17], 9000, &v, "in flight, with base rows");
    idx.flush_finish(job.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    served_as(&idx, &[9000], 9000, &v, "after the finish");
}

#[test]
fn an_overwrite_of_a_base_row_in_a_flush_in_flight_is_scored_on_its_new_vector() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 64);
    let v = vec_of(7777);
    idx.insert(3, &v).unwrap();
    let job = idx.flush_begin().unwrap().unwrap();
    served_as(&idx, &[3], 3, &v, "base row overwritten, in flight");
    // A newer overwrite in the delta shadows the one in flight.
    let w = vec_of(8888);
    idx.insert(3, &w).unwrap();
    served_as(&idx, &[3], 3, &w, "overwritten again in the delta");
    idx.flush_finish(job.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    served_as(&idx, &[3], 3, &w, "after the finish");
    drop(idx);
    served_as(
        &DiskVamanaIndex::open(&dir).unwrap(),
        &[3],
        3,
        &w,
        "after a reopen",
    );
}

#[test]
fn an_overwrite_of_a_run_row_in_a_flush_in_flight_is_scored_on_its_new_vector() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 64);
    idx.insert(500, &vec_of(500)).unwrap();
    let job = idx.flush_begin().unwrap().unwrap();
    idx.flush_finish(job.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    let v = vec_of(5005);
    idx.insert(500, &v).unwrap();
    let job = idx.flush_begin().unwrap().unwrap();
    served_as(&idx, &[500], 500, &v, "run row overwritten, in flight");
    drop(job);
    served_as(&idx, &[500], 500, &v, "flush abandoned");
}

#[test]
fn a_row_deleted_while_its_flush_is_in_flight_is_not_returned() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 64);
    let v = vec_of(9000);
    idx.insert(9000, &v).unwrap();
    idx.insert(3, &vec_of(7777)).unwrap();
    let job = idx.flush_begin().unwrap().unwrap();
    assert!(idx.delete(9000).unwrap());
    assert!(idx.delete(3).unwrap());
    absent(&idx, &[3, 9000], 9000, &v, "deleted in flight");
    absent(
        &idx,
        &[3, 9000],
        3,
        &vec_of(7777),
        "base row deleted in flight",
    );
    idx.flush_finish(job.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    absent(&idx, &[3, 9000], 9000, &v, "after the finish");
    absent(
        &idx,
        &[3, 9000],
        3,
        &vec_of(7777),
        "base row, after the finish",
    );
}
