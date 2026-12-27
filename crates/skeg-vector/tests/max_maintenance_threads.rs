// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! With a maximum set for the process, every kind of rebuild runs on a pool
//! within it, one that would take every core included.
//!
//! The maximum is set once per process, so this file is its own binary with
//! one test.
#![cfg(unix)]

use std::sync::atomic::Ordering;

use skeg_vector::failpoint::REBUILD_POOL_THREADS;
use skeg_vector::{DiskVamanaIndex, QuantKind, install_max_maintenance_threads};

const DIM: usize = 8;

fn put(idx: &mut DiskVamanaIndex, ids: std::ops::Range<u64>) {
    for id in ids {
        let v: Vec<f32> = (0..DIM as u64)
            .map(|j| ((id * 8 + j) % 97) as f32 / 97.0 + 0.01)
            .collect();
        idx.insert(id, &v).unwrap();
    }
}

/// Run `build` and return the threads of the pool it took.
fn pool_of<T>(build: impl FnOnce() -> T) -> (T, usize) {
    REBUILD_POOL_THREADS.store(0, Ordering::SeqCst);
    let built = build();
    (built, REBUILD_POOL_THREADS.load(Ordering::SeqCst))
}

#[test]
fn every_rebuild_keeps_to_the_maximum() {
    install_max_maintenance_threads(Some(1)).unwrap();
    assert_eq!(install_max_maintenance_threads(Some(2)), Err(Some(1)));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(&dir, DIM, 64, QuantKind::TurboQuant { bits: 2 })
            .unwrap();
    idx.set_auto_flush(false);

    put(&mut idx, 0..300);
    let job = idx.consolidate_begin().unwrap().unwrap();
    let (built, threads) = pool_of(|| job.build_with_thread_cap(&dir, None).unwrap());
    assert_eq!(threads, 1, "a fold allowed every core");
    idx.consolidate_finish(built).unwrap().expect_clean();

    let job = idx.ivf_begin(16, 2).unwrap().unwrap();
    let (built, threads) = pool_of(|| job.build().unwrap());
    assert_eq!(threads, 1, "the router");
    drop(built);

    for id in 0..30 {
        idx.delete(id).unwrap();
    }
    let job = idx.delete_patch_begin().unwrap().unwrap();
    let (built, threads) = pool_of(|| job.build(&dir).unwrap());
    assert_eq!(threads, 1, "a delete patch");
    idx.delete_patch_finish(built).unwrap().expect_clean();

    for batch in 2..5u64 {
        put(&mut idx, batch * 200..batch * 200 + 200);
        let job = idx.flush_begin().unwrap().unwrap();
        let (built, threads) = pool_of(|| job.build(&dir).unwrap());
        assert_eq!(threads, 1, "a flush");
        idx.flush_finish(built).unwrap().expect_clean();
    }
    let job = idx.merge_runs_begin().unwrap().unwrap();
    let (built, threads) = pool_of(|| job.build(&dir).unwrap());
    assert_eq!(threads, 1, "a run merge");
    idx.merge_runs_finish(built).unwrap().expect_clean();
}
