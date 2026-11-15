// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A disk index opened with its graph and `TurboQuant` codes mapped keeps them
//! mapped through every way it rebuilds or reopens a segment. Each transition
//! is its own case, checked right after it: a later reopen would map again
//! and hide a loss in between.

use skeg_vector::{DiskVamanaIndex, QuantKind, VamanaConfig, VamanaIndex};
use std::path::Path;

const DIM: usize = 64;

fn vec_of(id: u64, version: u64) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((id as usize * 8 + j + version as usize * 13) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

fn tier() -> QuantKind {
    QuantKind::TurboQuant { bits: 2 }
}

/// A saved base of `n` rows, opened with both components mapped.
fn placed(dir: &Path, n: u64) -> DiskVamanaIndex {
    let ids: Vec<u64> = (0..n).collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| vec_of(i, 0)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    reopened(dir)
}

fn reopened(dir: &Path) -> DiskVamanaIndex {
    let mut idx = DiskVamanaIndex::open_with_tier_full(dir, tier(), true, true).unwrap();
    idx.set_auto_flush(false);
    idx
}

fn put(idx: &mut DiskVamanaIndex, from: u64, n: u64) {
    for id in from..from + n {
        idx.insert(id, &vec_of(id, 1)).unwrap();
    }
}

fn flush(idx: &mut DiskVamanaIndex, dir: &Path) {
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
}

/// Every segment's graph and codes mapped, none on the heap. Both are read
/// before either is judged, so a graph lost does not hide the codes.
fn assert_mapped(idx: &DiskVamanaIndex, after: &str) {
    let m = idx.memory_breakdown();
    let graph = m.graph_heap == 0 && m.graph_mapped > 0;
    let codes = m.codes_heap == 0 && m.codes_mapped > 0;
    assert!(
        graph && codes,
        "{after}: not mapped: graph heap {} mapped {}, codes heap {} mapped {}",
        m.graph_heap,
        m.graph_mapped,
        m.codes_heap,
        m.codes_mapped
    );
}

#[test]
fn an_open_maps_both() {
    let tmp = tempfile::tempdir().unwrap();
    let idx = placed(tmp.path(), 300);
    assert_mapped(&idx, "open");
}

#[test]
fn a_flushed_run_is_mapped() {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = placed(tmp.path(), 300);
    put(&mut idx, 1000, 50);
    flush(&mut idx, tmp.path());
    assert_mapped(&idx, "flush");
}

#[test]
fn a_merged_run_is_mapped() {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = placed(tmp.path(), 300);
    for batch in 0..2 {
        put(&mut idx, 1000 + batch * 100, 20);
        flush(&mut idx, tmp.path());
    }
    for id in 1000..1010 {
        idx.delete(id).unwrap();
    }
    let job = idx.merge_runs_begin().unwrap().expect("runs to merge");
    let built = job.build(tmp.path()).unwrap();
    idx.merge_runs_finish(built).unwrap().expect_clean();
    assert_mapped(&idx, "run merge");
}

#[test]
fn a_synchronous_consolidate_keeps_the_base_mapped() {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = placed(tmp.path(), 300);
    put(&mut idx, 1000, 50);
    idx.consolidate().unwrap().expect_clean();
    assert_mapped(&idx, "synchronous consolidate");
}

#[test]
fn a_background_consolidate_keeps_the_base_mapped() {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = placed(tmp.path(), 300);
    put(&mut idx, 1000, 50);
    let job = idx.consolidate_begin().unwrap().expect("a delta to fold");
    let built = job.build(tmp.path()).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    assert_mapped(&idx, "background consolidate");
}

#[test]
fn a_delete_patch_keeps_the_base_mapped() {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = placed(tmp.path(), 300);
    idx.delete(1).unwrap();
    let job = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    let built = job.build(tmp.path()).unwrap();
    idx.delete_patch_finish(built).unwrap().expect_clean();
    assert_mapped(&idx, "delete patch");
}

#[test]
fn durable_runs_reopen_mapped() {
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = placed(tmp.path(), 300);
    put(&mut idx, 1000, 50);
    flush(&mut idx, tmp.path());
    drop(idx);
    let idx = reopened(tmp.path());
    assert_mapped(&idx, "reopen with a durable run");
}

#[test]
fn a_read_only_open_maps_both() {
    let tmp = tempfile::tempdir().unwrap();
    drop(placed(tmp.path(), 300));
    let idx =
        DiskVamanaIndex::open_with_tier_full_read_only(tmp.path(), tier(), true, true).unwrap();
    assert_mapped(&idx, "read-only open");
}
