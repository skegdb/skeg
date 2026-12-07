// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Every rebuild - fold, delete patch, flush, run merge - keeps to the pool it
//! was given while it encodes the tier of the segment it built, not only while
//! it builds the graph, and leaves that segment as a segment: no write-ahead
//! log beside it.
//!
//! The pools are read through two process-wide probes, so the tests here take
//! one lock and run one at a time; this file is its own binary, so nothing
//! else encodes meanwhile.
#![cfg(unix)]

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use skeg_vector::failpoint::{REBUILD_POOL_THREADS, TQ_ENCODE_POOL_THREADS};
use skeg_vector::{DiskVamanaIndex, QuantKind};

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The lock, whether or not a test that held it failed: each test clears the
/// probes it reads, so a failed one leaves nothing the next depends on.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn store(dir: &Path) -> DiskVamanaIndex {
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(dir, 8, 64, QuantKind::TurboQuant { bits: 2 })
            .unwrap();
    idx.set_auto_flush(false);
    idx
}

fn put(idx: &mut DiskVamanaIndex, ids: std::ops::Range<u64>) {
    for id in ids {
        let v: Vec<f32> = (0..8)
            .map(|j| ((id * 8 + j) % 97) as f32 / 97.0 + 0.01)
            .collect();
        idx.insert(id, &v).unwrap();
    }
}

fn flush(idx: &mut DiskVamanaIndex, dir: &Path) {
    let job = idx.flush_begin().unwrap().expect("rows to flush");
    let built = job.build(dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
}

/// Run `build` with both probes cleared, then check the encode ran on the
/// rebuild's pool. A machine too small for a capped pool has none to compare.
fn encodes_on_its_pool<T>(what: &str, build: impl FnOnce() -> T) -> T {
    REBUILD_POOL_THREADS.store(0, Ordering::SeqCst);
    TQ_ENCODE_POOL_THREADS.store(0, Ordering::SeqCst);
    let built = build();
    let pool = REBUILD_POOL_THREADS.load(Ordering::SeqCst);
    let encode = TQ_ENCODE_POOL_THREADS.load(Ordering::SeqCst);
    if pool == 0 {
        eprintln!("{what}: no capped pool on this machine, nothing to compare");
    } else {
        assert_eq!(
            encode, pool,
            "{what}: the tier was encoded on {encode} threads, off its {pool}-thread pool"
        );
    }
    built
}

#[test]
fn a_fold_encodes_its_tier_on_its_pool() {
    let _one = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = store(&dir);
    put(&mut idx, 0..300);
    let job = idx.consolidate_begin().unwrap().expect("something to fold");
    // One thread: a pool no machine's global pool can be mistaken for.
    let built = encodes_on_its_pool("fold", || job.build_with_thread_cap(&dir, Some(1)).unwrap());
    assert_eq!(REBUILD_POOL_THREADS.load(Ordering::SeqCst), 1);
    idx.consolidate_finish(built).unwrap().expect_clean();
}

#[test]
fn a_delete_patch_encodes_its_tier_on_its_pool() {
    let _one = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = store(&dir);
    put(&mut idx, 0..300);
    idx.consolidate().unwrap().expect_clean();
    for id in 0..30 {
        idx.delete(id).unwrap();
    }
    let job = idx
        .delete_patch_begin()
        .unwrap()
        .expect("dead rows to patch out");
    let built = encodes_on_its_pool("delete patch", || job.build(&dir).unwrap());
    idx.delete_patch_finish(built).unwrap().expect_clean();
}

#[test]
fn a_flush_encodes_its_tier_on_its_pool() {
    let _one = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = store(&dir);
    put(&mut idx, 0..300);
    let job = idx.flush_begin().unwrap().expect("rows to flush");
    let built = encodes_on_its_pool("flush", || job.build(&dir).unwrap());
    idx.flush_finish(built).unwrap().expect_clean();
}

#[test]
fn a_run_merge_encodes_its_tier_on_its_pool() {
    let _one = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = store(&dir);
    for batch in 0..3u64 {
        put(&mut idx, batch * 200..batch * 200 + 200);
        flush(&mut idx, &dir);
    }
    let job = idx.merge_runs_begin().unwrap().expect("runs to merge");
    let built = encodes_on_its_pool("run merge", || job.build(&dir).unwrap());
    idx.merge_runs_finish(built).unwrap().expect_clean();
}

/// A run is a segment like a base: nothing in its directory but the segment's
/// own files, whether a flush or a merge made it.
#[test]
fn a_run_holds_no_write_ahead_log() {
    let _one = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = store(&dir);
    for batch in 0..3u64 {
        put(&mut idx, batch * 200..batch * 200 + 200);
        flush(&mut idx, &dir);
    }
    let job = idx.merge_runs_begin().unwrap().expect("runs to merge");
    let built = job.build(&dir).unwrap();
    idx.merge_runs_finish(built).unwrap().expect_clean();
    put(&mut idx, 900..1100);
    flush(&mut idx, &dir);
    let mut runs = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("run-") {
            runs += 1;
            assert!(
                !path.join("delta.log").exists(),
                "{name} holds a write-ahead log"
            );
        }
    }
    assert!(
        runs >= 2,
        "fixture: a merged run and a flushed one, found {runs}"
    );
}

/// The inline flush an index runs on its own once its delta is full (the
/// default for a direct user): its run is a segment like any other.
#[test]
fn an_inline_flush_run_holds_no_write_ahead_log() {
    let _one = one_at_a_time();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(&dir, 8, 64, QuantKind::TurboQuant { bits: 2 })
            .unwrap();
    put(&mut idx, 0..5000);
    let runs: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("run-"))
        .collect();
    assert!(
        !runs.is_empty(),
        "fixture: the delta filled and flushed inline"
    );
    for run in runs {
        assert!(
            !run.join("delta.log").exists(),
            "{} holds a write-ahead log",
            run.display()
        );
    }
}
