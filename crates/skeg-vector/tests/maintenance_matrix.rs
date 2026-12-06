// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Cells of the maintenance matrix: one job against a write, a delete, a
//! failure or another job of the same index, in each order of finish that
//! leads somewhere different. The oracle is always a reopen: which ids are
//! served, with which vectors.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::Path;

use skeg_vector::failpoint::{self, WriteFailpoint};
use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

const DIM: usize = 8;

/// The server estimates and reserves before begin, under the index lock.
/// Dropping a job on another thread needs no index lock: reproduce that
/// interleaving without changing the index between estimate and begin.
#[test]
fn releasing_a_lease_cannot_start_a_flush_under_a_zero_estimate() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    put(&mut idx, &mut want, 1000, 1);
    let job = idx.flush_begin().unwrap().unwrap();
    let (release, wait) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        wait.recv().unwrap();
        drop(job);
    });
    let estimated = idx.maintenance_working_set_bytes(skeg_vector::MaintenanceKind::Flush);
    release.send(()).unwrap();
    worker.join().unwrap();
    let next = idx.flush_begin().unwrap();
    assert!(
        estimated > 0 || next.is_none(),
        "server would start recovered flush with no memory permit: estimate={estimated}"
    );
}

fn vec_of(id: u64, version: u64) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((id as usize * 8 + j + version as usize * 13) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

/// A flush's build, or `None` when it was stopped because a fold that took
/// its rows has committed: such a flush can only be refused, and stopping it
/// in its build is one way of refusing it.
fn built_unless_stopped(job: skeg_vector::FlushJob, dir: &Path) -> Option<skeg_vector::FlushBuilt> {
    match job.build(dir) {
        Ok(built) => Some(built),
        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => None,
        Err(e) => panic!("flush build failed: {e}"),
    }
}

fn make(dir: &Path, ids: impl Iterator<Item = u64>) -> DiskVamanaIndex {
    let ids: Vec<u64> = ids.collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| vec_of(i, 0)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    let mut idx = DiskVamanaIndex::open(dir).unwrap();
    idx.set_auto_flush(false);
    idx
}

type Want = BTreeMap<u64, Vec<f32>>;

fn base(ids: impl Iterator<Item = u64>) -> Want {
    ids.map(|i| (i, vec_of(i, 0))).collect()
}

fn put(idx: &mut DiskVamanaIndex, want: &mut Want, id: u64, version: u64) {
    let v = vec_of(id, version);
    idx.insert(id, &v).unwrap();
    want.insert(id, v);
}

fn del(idx: &mut DiskVamanaIndex, want: &mut Want, id: u64) {
    idx.delete(id).unwrap();
    want.remove(&id);
}

fn flush(idx: &mut DiskVamanaIndex, dir: &Path) {
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
}

fn serves(dir: &Path, want: &Want, what: &str) {
    let idx = DiskVamanaIndex::open(dir)
        .unwrap_or_else(|e| panic!("{what}: the index does not open: {e}"));
    let mut got = idx.live_ids();
    got.sort_unstable();
    let expected: Vec<u64> = want.keys().copied().collect();
    let extra: Vec<u64> = got
        .iter()
        .filter(|i| !want.contains_key(i))
        .copied()
        .collect();
    let missing: Vec<u64> = expected
        .iter()
        .filter(|i| !got.contains(i))
        .copied()
        .collect();
    assert!(
        extra.is_empty() && missing.is_empty(),
        "{what}: served {} extra ids {extra:?}, missing {missing:?}",
        extra.len()
    );
    assert_eq!(idx.len(), want.len(), "{what}: the live count");
    for (id, v) in want {
        assert_eq!(
            idx.get(*id).unwrap().as_ref(),
            Some(v),
            "{what}: the vector of {id}"
        );
    }
}

/// Merge, branch "no survivor": every row of the runs is deleted, the merge
/// drops the runs from memory and fails to remove their directories. A
/// delete patch then prunes the tombstones that covered only those runs, and
/// a flush compacts the WAL. Nothing deleted may come back at the reopen.
#[test]
fn deleted_rows_of_runs_a_merge_failed_to_remove_do_not_come_back() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let parked = tmp.path().join("parked");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for batch in 0..2u64 {
        for i in 0..10 {
            put(&mut idx, &mut want, 1000 + batch * 100 + i, 1);
        }
        flush(&mut idx, &dir);
    }
    for id in (1000..1010).chain(1100..1110) {
        del(&mut idx, &mut want, id);
    }
    // The index directory is away while the finish retires the runs: the
    // retirement cannot be certified and stays pending.
    let job = idx
        .merge_runs_begin()
        .unwrap()
        .expect("runs with no survivor to take out");
    let built = job.build(&dir).unwrap();
    std::fs::rename(&dir, &parked).unwrap();
    let out = idx.merge_runs_finish(built);
    std::fs::rename(&parked, &dir).unwrap();
    assert!(
        !matches!(out, Ok(skeg_vector::FinishOutcome::Committed)),
        "an uncertified retirement reported as clean"
    );
    assert!(
        dir.join("run-0").join("run.ok").exists(),
        "the fixture needs the marked runs to stay on disk"
    );

    del(&mut idx, &mut want, 1);
    let job = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    let built = job.build(&dir).unwrap();
    idx.delete_patch_finish(built).unwrap().expect_clean();
    put(&mut idx, &mut want, 5000, 1);
    flush(&mut idx, &dir);
    drop(idx);
    serves(
        &dir,
        &want,
        "after a merge that dropped runs it could not remove",
    );
}

/// Vacuum of a single dirty run whose staging cannot be created: the retry,
/// with no new write in between, must still be able to vacuum.
#[test]
fn a_vacuum_whose_begin_failed_can_be_retried() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let parked = tmp.path().join("parked");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..5_000u64 {
        put(&mut idx, &mut want, 10_000 + i, 1);
    }
    flush(&mut idx, &dir);
    for i in 0..4_600u64 {
        del(&mut idx, &mut want, 10_000 + i);
    }
    std::fs::rename(&dir, &parked).unwrap();
    let first = idx.merge_runs_begin();
    std::fs::rename(&parked, &dir).unwrap();
    assert!(
        first.is_err(),
        "the fixture needs the staging creation to fail"
    );
    let job = idx
        .merge_runs_begin()
        .unwrap()
        .expect("the failed begin used up the vacuum");
    let built = job.build(&dir).unwrap();
    idx.merge_runs_finish(built).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after a retried vacuum");
}

/// Two flush jobs alive at once, the first one's rows deleted in between,
/// finishing in both orders.
fn two_flushes(first_finishes_first: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let first = idx.flush_begin().unwrap().expect("a delta to flush");
    for i in 0..10 {
        del(&mut idx, &mut want, 1000 + i);
    }
    for i in 0..10 {
        put(&mut idx, &mut want, 2000 + i, 1);
    }
    let second = idx.flush_begin().unwrap();
    let b1 = first.build(&dir).unwrap();
    let b2 = second.map(|j| j.build(&dir).unwrap());
    let mut finish = |b| {
        if let Ok(o) = idx.flush_finish(b) {
            o.expect_clean();
        }
    };
    match (first_finishes_first, b2) {
        (true, Some(b2)) => {
            finish(b1);
            finish(b2);
        }
        (false, Some(b2)) => {
            finish(b2);
            finish(b1);
        }
        (_, None) => finish(b1),
    }
    drop(idx);
    serves(&dir, &want, "after two flush jobs");
}

#[test]
fn two_flushes_finishing_in_order_serve_the_writes() {
    two_flushes(true);
}

#[test]
fn two_flushes_finishing_out_of_order_serve_the_writes() {
    two_flushes(false);
}

/// A flush job alive while a consolidate folds the rows it holds, in both
/// orders: the flush finishing after the fold, and the fold finishing after
/// the flush.
#[test]
fn a_flush_finishing_after_a_consolidate_folded_its_rows_serves_the_writes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    put(&mut idx, &mut want, 1003, 2);
    del(&mut idx, &mut want, 1004);
    idx.consolidate().unwrap().expect_clean();
    if let Some(built) = built_unless_stopped(job, &dir)
        && let Ok(o) = idx.flush_finish(built)
    {
        o.expect_clean();
    }
    drop(idx);
    serves(&dir, &want, "flush finished after the consolidate");
}

#[test]
fn a_consolidate_finishing_after_a_flush_serves_the_writes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let job = idx.consolidate_begin().unwrap().expect("a delta to fold");
    put(&mut idx, &mut want, 1003, 2);
    del(&mut idx, &mut want, 1004);
    for i in 0..10 {
        put(&mut idx, &mut want, 2000 + i, 1);
    }
    flush(&mut idx, &dir);
    let built = job.build(&dir).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "consolidate finished after a flush");
}

/// A runs-merge alive while a flush appends a new run, in both orders.
fn merge_and_flush(merge_finishes_first: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for batch in 0..2u64 {
        for i in 0..10 {
            put(&mut idx, &mut want, 1000 + batch * 100 + i, 1);
        }
        flush(&mut idx, &dir);
    }
    let merge = idx.merge_runs_begin().unwrap().expect("two runs to merge");
    put(&mut idx, &mut want, 1003, 2);
    del(&mut idx, &mut want, 1104);
    for i in 0..10 {
        put(&mut idx, &mut want, 3000 + i, 1);
    }
    let fjob = idx.flush_begin().unwrap().expect("a delta to flush");
    let mbuilt = merge.build(&dir).unwrap();
    let fbuilt = fjob.build(&dir).unwrap();
    if merge_finishes_first {
        idx.merge_runs_finish(mbuilt).unwrap().expect_clean();
        idx.flush_finish(fbuilt).unwrap().expect_clean();
    } else {
        idx.flush_finish(fbuilt).unwrap().expect_clean();
        idx.merge_runs_finish(mbuilt).unwrap().expect_clean();
    }
    drop(idx);
    serves(&dir, &want, "after a merge and a flush");
}

#[test]
fn a_merge_finishing_before_a_flush_serves_the_writes() {
    merge_and_flush(true);
}

#[test]
fn a_merge_finishing_after_a_flush_serves_the_writes() {
    merge_and_flush(false);
}

/// Overwrites and deletes of base, run and delta rows while a background
/// consolidate builds.
#[test]
fn writes_during_a_consolidate_build_are_served_after_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    flush(&mut idx, &dir);
    for i in 0..10 {
        put(&mut idx, &mut want, 2000 + i, 1);
    }
    let job = idx.consolidate_begin().unwrap().expect("something to fold");
    put(&mut idx, &mut want, 5, 2);
    put(&mut idx, &mut want, 1005, 2);
    put(&mut idx, &mut want, 2005, 2);
    del(&mut idx, &mut want, 6);
    del(&mut idx, &mut want, 1006);
    del(&mut idx, &mut want, 2006);
    put(&mut idx, &mut want, 7000, 1);
    let built = job.build(&dir).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after writes during a consolidate");
}

/// Flush, marker durable, then the WAL replacement fails before its rename:
/// the finish returns an error and gives the rows back itself. The run is marked on
/// disk and unknown to memory. After deletes of its rows, a consolidate and a
/// reopen, nothing deleted may come back.
#[test]
fn a_flush_aborted_after_its_marker_is_durable_resurrects_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(&dir).unwrap();
    let wal_before = std::fs::read(dir.join("delta.log")).unwrap();
    failpoint::arm(WriteFailpoint::WalReplaceBeforeRename);
    let out = idx.flush_finish(built);
    failpoint::disarm_all();
    assert!(
        failpoint::fired(WriteFailpoint::WalReplaceBeforeRename),
        "the WAL replacement was never reached"
    );
    assert!(
        out.is_err(),
        "a finish whose WAL was not replaced reported success"
    );
    assert_eq!(
        std::fs::read(dir.join("delta.log")).unwrap(),
        wal_before,
        "the previous WAL was touched"
    );
    assert!(
        dir.join("run-0").join("run.ok").exists(),
        "the fixture needs the marker to be on disk"
    );

    del(&mut idx, &mut want, 1003);
    del(&mut idx, &mut want, 1004);
    idx.consolidate().unwrap().expect_clean();
    drop(idx);
    serves(
        &dir,
        &want,
        "after an aborted flush, deletes and a consolidate",
    );
}

/// A marked run left outside the served set by a failed flush still needs
/// its ids protected when a later fold cannot retire it.
#[test]
fn an_unadopted_marked_run_protects_deletes_when_its_retirement_fails() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for id in 1000..1010 {
        put(&mut idx, &mut want, id, 1);
    }
    let built = idx.flush_begin().unwrap().unwrap().build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::WalReplaceBeforeRename);
    let result = idx.flush_finish(built);
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::WalReplaceBeforeRename));
    assert!(result.is_err());
    assert!(dir.join("run-0/run.ok").exists());
    for id in 1000..1005 {
        del(&mut idx, &mut want, id);
    }
    let built = idx
        .consolidate_begin()
        .unwrap()
        .unwrap()
        .build(&dir)
        .unwrap();
    failpoint::arm(WriteFailpoint::DroppedRunRemove);
    let result = idx.consolidate_finish(built);
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::DroppedRunRemove));
    assert!(
        result.is_ok(),
        "base publication must have committed: {result:?}"
    );
    assert!(dir.join("run-0/run.ok").exists());
    put(&mut idx, &mut want, 5000, 1);
    flush(&mut idx, &dir);
    drop(idx);
    serves(
        &dir,
        &want,
        "after retirement failure of an unadopted marked run",
    );
}

/// A delete patch must also account for a marked run not adopted in memory,
/// without relying on a consolidate to discover that run first.
#[test]
fn an_unadopted_marked_run_protects_deletes_through_a_delete_patch() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for id in 1000..1010 {
        put(&mut idx, &mut want, id, 1);
    }
    let built = idx.flush_begin().unwrap().unwrap().build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::WalReplaceBeforeRename);
    let result = idx.flush_finish(built);
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::WalReplaceBeforeRename));
    assert!(result.is_err());
    assert!(dir.join("run-0/run.ok").exists());
    for id in 1000..1005 {
        del(&mut idx, &mut want, id);
    }
    del(&mut idx, &mut want, 1);
    let built = idx
        .delete_patch_begin()
        .unwrap()
        .unwrap()
        .build(&dir)
        .unwrap();
    idx.delete_patch_finish(built).unwrap().expect_clean();
    put(&mut idx, &mut want, 5000, 1);
    flush(&mut idx, &dir);
    drop(idx);
    serves(
        &dir,
        &want,
        "after delete-patch with an unadopted marked run",
    );
}

/// Merge, branch "no survivor", with the removal of a dropped run failing for
/// real (not skipped because the directory was gone). Then a delete patch
/// prunes tombstones and a flush compacts the WAL: nothing deleted comes back.
#[test]
fn a_failed_removal_of_a_dropped_run_resurrects_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for batch in 0..2u64 {
        for i in 0..10 {
            put(&mut idx, &mut want, 1000 + batch * 100 + i, 1);
        }
        flush(&mut idx, &dir);
    }
    for id in (1000..1010).chain(1100..1110) {
        del(&mut idx, &mut want, id);
    }
    // The begin of a merge with no survivor is a job and changes nothing.
    let files_before = files_of(&dir);
    let job = idx
        .merge_runs_begin()
        .unwrap()
        .expect("runs with no survivor to take out");
    assert_eq!(
        files_of(&dir),
        files_before,
        "the begin of a merge changed the index's files"
    );
    let built = job.build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::DroppedRunRemove);
    let out = idx.merge_runs_finish(built).unwrap();
    failpoint::disarm_all();
    assert!(
        failpoint::fired(WriteFailpoint::DroppedRunRemove),
        "the retirement was never reached"
    );
    assert!(
        out.cleanup_error().is_some(),
        "a failed retirement reported as clean"
    );

    del(&mut idx, &mut want, 1);
    let job = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    let built = job.build(&dir).unwrap();
    idx.delete_patch_finish(built).unwrap().expect_clean();
    put(&mut idx, &mut want, 5000, 1);
    flush(&mut idx, &dir);
    drop(idx);
    serves(&dir, &want, "after a merge whose run removal failed");
}

/// A flush job dropped by its caller - never finished, never aborted: the
/// index must be able to flush again and serve every write.
#[test]
fn an_abandoned_flush_job_does_not_block_the_next_flush() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    drop(idx.flush_begin().unwrap().expect("a delta to flush"));
    for i in 0..10 {
        put(&mut idx, &mut want, 2000 + i, 1);
    }
    let job = idx
        .flush_begin()
        .unwrap()
        .expect("an abandoned job still holds the flush");
    let built = job.build(&dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after an abandoned flush and a new one");
}

/// The same with the built result dropped instead of the job.
#[test]
fn an_abandoned_flush_result_does_not_block_the_next_flush() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    drop(job.build(&dir).unwrap());
    for i in 0..10 {
        put(&mut idx, &mut want, 2000 + i, 1);
    }
    let job = idx
        .flush_begin()
        .unwrap()
        .expect("an abandoned result still holds the flush");
    let built = job.build(&dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    drop(idx);
    serves(
        &dir,
        &want,
        "after an abandoned flush result and a new flush",
    );
}

/// Two runs-merges of the same runs. If the second began too, its finish
/// would publish and panic. The heavy slot makes the second begin
/// busy: the first completes, and a merge begun after it runs normally.
#[test]
fn a_second_merge_of_the_same_runs_is_refused_before_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for batch in 0..2u64 {
        for i in 0..10 {
            put(&mut idx, &mut want, 1000 + batch * 100 + i, 1);
        }
        flush(&mut idx, &dir);
    }
    let m1 = idx.merge_runs_begin().unwrap().expect("two runs to merge");
    assert!(
        busy(idx.merge_runs_begin()),
        "a second merge began beside the first"
    );
    let b1 = m1.build(&dir).unwrap();
    idx.merge_runs_finish(b1).unwrap().expect_clean();
    for i in 0..10 {
        put(&mut idx, &mut want, 1200 + i, 1);
    }
    flush(&mut idx, &dir);
    let m2 = idx
        .merge_runs_begin()
        .unwrap()
        .expect("the retried merge has two runs again");
    let b2 = m2.build(&dir).unwrap();
    idx.merge_runs_finish(b2).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after a refused and a retried merge");
}

/// A consolidate while a delete patch is in flight. If it ran, the patch's
/// finish would be refused for its replaced base. The heavy slot
/// makes the consolidate busy until the patch finishes; both then complete.
#[test]
fn a_delete_patch_of_a_replaced_base_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    del(&mut idx, &mut want, 1);
    let job = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    put(&mut idx, &mut want, 7000, 1);
    assert!(
        busy(idx.consolidate()),
        "a consolidate ran beside a delete patch"
    );
    let built = job.build(&dir).unwrap();
    idx.delete_patch_finish(built).unwrap().expect_clean();
    idx.consolidate().unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after a delete patch then a consolidate");
}

/// Background consolidate that COVERED an in-flight flush: the flush began
/// first, one of its rows was deleted, then the fold began, finished, and
/// only then the flush finishes. The deleted row must not come back.
#[test]
fn a_flush_covered_by_a_background_consolidate_resurrects_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let fjob = idx.flush_begin().unwrap().expect("a delta to flush");
    del(&mut idx, &mut want, 1004);
    let cjob = idx.consolidate_begin().unwrap().expect("something to fold");
    let cbuilt = cjob.build(&dir).unwrap();
    idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    if let Some(fbuilt) = built_unless_stopped(fjob, &dir)
        && let Ok(o) = idx.flush_finish(fbuilt)
    {
        o.expect_clean();
    }
    drop(idx);
    serves(&dir, &want, "flush covered by a background consolidate");
}

/// Background consolidate that did NOT cover the flush: the fold began first,
/// then writes, then the flush began, then the fold finished and the flush
/// after it. The flush's rows are not in the fold's snapshot; it stays valid.
#[test]
fn a_flush_begun_after_a_background_consolidate_began_stays_valid() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let cjob = idx.consolidate_begin().unwrap().expect("something to fold");
    for i in 0..10 {
        put(&mut idx, &mut want, 2000 + i, 1);
    }
    put(&mut idx, &mut want, 1003, 2);
    let fjob = idx.flush_begin().unwrap().expect("a delta to flush");
    del(&mut idx, &mut want, 2004);
    let cbuilt = cjob.build(&dir).unwrap();
    idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    let fbuilt = fjob.build(&dir).unwrap();
    idx.flush_finish(fbuilt).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "flush begun after the fold began");
}

/// A flush result from before the index object was replaced (a reopen) is
/// presented after a new flush began on the new object: it is refused, and
/// the new reservation is untouched and finishes normally.
#[test]
fn a_flush_result_from_before_a_reopen_does_not_own_the_new_reservation() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let old = idx
        .flush_begin()
        .unwrap()
        .expect("a delta to flush")
        .build(&dir)
        .unwrap();
    drop(idx);
    let mut idx = DiskVamanaIndex::open(&dir).unwrap();
    idx.set_auto_flush(false);
    for i in 0..10 {
        put(&mut idx, &mut want, 2000 + i, 1);
    }
    let new = idx
        .flush_begin()
        .unwrap()
        .expect("the replayed and new rows to flush");
    assert!(
        idx.flush_finish(old).is_err(),
        "a result of the replaced object was accepted"
    );
    let built = new.build(&dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after a stale result and the new flush");
}

/// An abandoned flush is recovered once: its rows go back under the newer
/// overwrites and deletes, the next flush takes them, and a later begin has
/// nothing left to return.
#[test]
fn an_abandoned_flush_is_recovered_once_under_newer_writes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    drop(idx.flush_begin().unwrap().expect("a delta to flush"));
    put(&mut idx, &mut want, 1003, 2);
    del(&mut idx, &mut want, 1004);
    let job = idx
        .flush_begin()
        .unwrap()
        .expect("the recovered rows to flush");
    let built = job.build(&dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    assert!(
        idx.flush_begin().unwrap().is_none(),
        "the abandoned rows came back a second time"
    );
    drop(idx);
    serves(&dir, &want, "after an abandoned flush recovered once");
}

/// A finish that fails before its commit hands the rows back itself: no
/// separate abort, the next flush takes them.
#[test]
fn a_failed_flush_finish_returns_its_rows_without_an_abort() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let built = idx
        .flush_begin()
        .unwrap()
        .expect("a delta to flush")
        .build(&dir)
        .unwrap();
    failpoint::arm(WriteFailpoint::WalReplaceBeforeRename);
    let out = idx.flush_finish(built);
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::WalReplaceBeforeRename));
    assert!(out.is_err());
    let job = idx
        .flush_begin()
        .unwrap()
        .expect("the rows of the failed finish are not flushable again");
    let built = job.build(&dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    drop(idx);
    serves(
        &dir,
        &want,
        "after a failed finish and a retry without abort",
    );
}

fn busy<T>(r: std::io::Result<T>) -> bool {
    matches!(r, Err(e) if e.kind() == std::io::ErrorKind::ResourceBusy)
}

/// A consolidate that commits without certifying its CURRENT still revokes the
/// flush it covered: the flush finishing after it is refused, and nothing it
/// held comes back.
#[test]
fn a_covered_flush_is_revoked_by_an_uncertified_commit_too() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let fjob = idx.flush_begin().unwrap().expect("a delta to flush");
    del(&mut idx, &mut want, 1004);
    let cjob = idx.consolidate_begin().unwrap().expect("something to fold");
    let cbuilt = cjob.build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
    let out = idx.consolidate_finish(cbuilt).unwrap();
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::BaseCurrentDirSync));
    assert!(
        out.cleanup_error().is_some(),
        "the fixture needs an uncertified commit"
    );
    // Refused either way: stopped in its build, or at its finish.
    if let Some(fbuilt) = built_unless_stopped(fjob, &dir) {
        assert!(
            idx.flush_finish(fbuilt).is_err(),
            "a flush covered by a committed consolidate was accepted"
        );
    }
    drop(idx);
    serves(
        &dir,
        &want,
        "after an uncertified consolidate commit and the revoked flush",
    );
}

/// A consolidate that fails BEFORE its commit revokes nothing: the flush it
/// covered is still the flush, and finishes.
#[test]
fn a_consolidate_failing_before_its_commit_revokes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let parked = tmp.path().join("parked");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let fjob = idx.flush_begin().unwrap().expect("a delta to flush");
    let cjob = idx.consolidate_begin().unwrap().expect("something to fold");
    let cbuilt = cjob.build(&dir).unwrap();
    std::fs::rename(&dir, &parked).unwrap();
    let out = idx.consolidate_finish(cbuilt);
    std::fs::rename(&parked, &dir).unwrap();
    assert!(
        out.is_err(),
        "the fixture needs a failure before the commit"
    );
    let fbuilt = fjob.build(&dir).unwrap();
    idx.flush_finish(fbuilt).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after a consolidate failed before its commit");
}

/// One heavy maintenance job per index, whatever its kind: while one is
/// alive every other begin - and an inline consolidate - is busy, not
/// "nothing to do"; when it finishes, the next one runs.
#[test]
fn a_heavy_job_makes_every_other_heavy_begin_busy_until_it_finishes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for batch in 0..2u64 {
        for i in 0..10 {
            put(&mut idx, &mut want, 1000 + batch * 100 + i, 1);
        }
        flush(&mut idx, &dir);
    }
    del(&mut idx, &mut want, 1);
    put(&mut idx, &mut want, 3000, 1);
    let first = idx.merge_runs_begin().unwrap().expect("two runs to merge");
    assert!(busy(idx.merge_runs_begin()), "a second merge");
    assert!(busy(idx.consolidate_begin()), "a consolidate");
    assert!(busy(idx.delete_patch_begin()), "a delete patch");
    assert!(busy(idx.consolidate()), "an inline consolidate");
    let built = first.build(&dir).unwrap();
    idx.merge_runs_finish(built).unwrap().expect_clean();
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("the delete patch runs after the merge");
    let built = patch.build(&dir).unwrap();
    idx.delete_patch_finish(built).unwrap().expect_clean();
    idx.consolidate().unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after heavy jobs one at a time");
}

/// A heavy job dropped without finishing releases the slot.
#[test]
fn an_abandoned_heavy_job_does_not_block_the_next_one() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    drop(idx.consolidate_begin().unwrap().expect("something to fold"));
    let job = idx
        .consolidate_begin()
        .unwrap()
        .expect("an abandoned job still holds the slot");
    let built = job.build(&dir).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    drop(idx);
    serves(&dir, &want, "after an abandoned consolidate and a new one");
}

/// A consolidate whose install fails before its commit (its staging is gone,
/// so the new base cannot be put in place) revokes nothing.
#[test]
fn a_consolidate_whose_install_fails_before_the_commit_revokes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let fjob = idx.flush_begin().unwrap().expect("a delta to flush");
    let cjob = idx.consolidate_begin().unwrap().expect("something to fold");
    let cbuilt = cjob.build(&dir).unwrap();
    let staging: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("consolidating-")
        })
        .collect();
    assert_eq!(
        staging.len(),
        1,
        "the fixture needs the fold's staging: {staging:?}"
    );
    std::fs::remove_dir_all(&staging[0]).unwrap();
    assert!(
        idx.consolidate_finish(cbuilt).is_err(),
        "the fixture needs a failure before the commit"
    );
    let fbuilt = fjob.build(&dir).unwrap();
    idx.flush_finish(fbuilt).unwrap().expect_clean();
    drop(idx);
    serves(
        &dir,
        &want,
        "after an install that failed before its commit",
    );
}

/// The fold covers flush A; A finishes during the fold's build, and flush B
/// begins. The fold's commit revokes A (already gone), never B: B finishes.
#[test]
fn a_fold_revokes_the_flush_it_covered_not_the_next_one() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for i in 0..10 {
        put(&mut idx, &mut want, 1000 + i, 1);
    }
    let a = idx.flush_begin().unwrap().expect("a delta to flush");
    let cjob = idx.consolidate_begin().unwrap().expect("something to fold");
    let abuilt = a.build(&dir).unwrap();
    idx.flush_finish(abuilt).unwrap().expect_clean();
    for i in 0..10 {
        put(&mut idx, &mut want, 2000 + i, 1);
    }
    let b = idx.flush_begin().unwrap().expect("a delta to flush");
    let cbuilt = cjob.build(&dir).unwrap();
    idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    let bbuilt = b.build(&dir).unwrap();
    idx.flush_finish(bbuilt).unwrap().expect_clean();
    drop(idx);
    serves(
        &dir,
        &want,
        "after a fold and the flush that began after the one it covered",
    );
}

/// Runs `1000+100*b ..+10` for `b` in `0..n`, each flushed into its own run.
fn runs(idx: &mut DiskVamanaIndex, want: &mut Want, dir: &Path, n: u64) {
    for batch in 0..n {
        for i in 0..10 {
            put(idx, want, 1000 + batch * 100 + i, 1);
        }
        flush(idx, dir);
    }
}

/// Make the `run.ok` marker of `run-{seq}` impossible to unlink: a directory
/// where the file was. A reopen still sees the run as marked.
fn pin_marker(dir: &Path, seq: u64) {
    let marker = dir.join(format!("run-{seq}")).join("run.ok");
    std::fs::remove_file(&marker).unwrap();
    std::fs::create_dir(&marker).unwrap();
    std::fs::write(marker.join("pinned"), b"").unwrap();
}

/// After a merge: a delete patch prunes tombstones, a flush compacts the
/// WAL, and the index is reopened.
fn prune_compact(idx: &mut DiskVamanaIndex, want: &mut Want, dir: &Path) {
    del(idx, want, 1);
    let job = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    let built = job.build(dir).unwrap();
    let _ = idx.delete_patch_finish(built).unwrap();
    put(idx, want, 5000, 1);
    flush(idx, dir);
}

/// Merge of two runs; the first run's marker cannot be unlinked. Its layer is
/// still recognised at recovery, so the tombstones of its deleted rows must
/// survive the pruning and the compaction.
#[test]
fn a_merged_run_whose_marker_cannot_be_unlinked_resurrects_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    for id in 1000..1004 {
        del(&mut idx, &mut want, id);
    }
    let job = idx.merge_runs_begin().unwrap().expect("two runs to merge");
    let built = job.build(&dir).unwrap();
    pin_marker(&dir, 0);
    let out = idx.merge_runs_finish(built).unwrap();
    assert!(
        out.cleanup_error().is_some(),
        "a marker that stayed was reported as retired"
    );
    assert!(
        dir.join("run-0").join("run.ok").exists(),
        "the run went while its retirement was not certified"
    );
    prune_compact(&mut idx, &mut want, &dir);
    drop(idx);
    serves(&dir, &want, "after a merge that could not unlink a marker");
}

/// Merge of two runs; the markers are unlinked but the directory sync fails,
/// so the retirement is not certified. Until it is, the run directories stay
/// and the tombstones stay; a later retry must sync even though the marker is
/// already gone. A crash that loses the unlink is simulated by putting the
/// marker back before the reopen: nothing deleted may come back.
#[test]
fn an_uncertified_retirement_keeps_protecting_until_a_retry_syncs_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    for id in 1000..1004 {
        del(&mut idx, &mut want, id);
    }
    let job = idx.merge_runs_begin().unwrap().expect("two runs to merge");
    let built = job.build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::RetireDirSync);
    let out = idx.merge_runs_finish(built).unwrap();
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::RetireDirSync));
    assert!(
        out.cleanup_error().is_some(),
        "an uncertified retirement was reported as done"
    );
    assert!(
        dir.join("run-0").is_dir(),
        "a run directory went before its retirement was certified"
    );

    // The retry finds the marker gone and must still sync; failing again, the
    // retirement stays pending.
    failpoint::arm(WriteFailpoint::RetireDirSync);
    del(&mut idx, &mut want, 2);
    let job = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    let built = job.build(&dir).unwrap();
    let _ = idx.delete_patch_finish(built).unwrap();
    failpoint::disarm_all();
    assert!(
        failpoint::fired(WriteFailpoint::RetireDirSync),
        "the retry took an absent marker as retired without syncing"
    );
    assert!(
        dir.join("run-0").is_dir(),
        "a run directory went before its retirement was certified"
    );

    prune_compact(&mut idx, &mut want, &dir);
    drop(idx);
    if dir.join("run-0").is_dir() {
        std::fs::write(dir.join("run-0").join("run.ok"), b"ok").unwrap();
    }
    serves(
        &dir,
        &want,
        "after an uncertified retirement, as if the unlink was lost",
    );
}

/// Merge of three runs; the middle one's marker cannot be unlinked. The
/// older run retires; the middle one stays pending and keeps protecting, and
/// the newer one waits behind it, since a run left marked would be served
/// above a newer one that was retired.
#[test]
fn a_partial_retirement_keeps_the_pending_run_protecting() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 3);
    for id in (1000..1003).chain(1100..1103).chain(1200..1203) {
        del(&mut idx, &mut want, id);
    }
    let job = idx
        .merge_runs_begin()
        .unwrap()
        .expect("three runs to merge");
    let built = job.build(&dir).unwrap();
    pin_marker(&dir, 1);
    let out = idx.merge_runs_finish(built).unwrap();
    assert!(out.cleanup_error().is_some());
    assert!(
        !dir.join("run-0").exists(),
        "the run older than the pinned one was not retired"
    );
    assert!(
        dir.join("run-1").is_dir(),
        "the pinned run's directory went while its marker stayed"
    );
    assert!(
        dir.join("run-2").join("run.ok").is_file(),
        "a run newer than the pinned one was retired before it"
    );
    prune_compact(&mut idx, &mut want, &dir);
    drop(idx);
    serves(&dir, &want, "after a partial retirement");
}

/// A background fold with a retirement still pending (a marker that cannot be
/// unlinked): the fold keeps the tombstones masking that run, and a later
/// compaction and reopen bring nothing deleted back.
#[test]
fn a_fold_keeps_the_tombstones_of_a_pending_retirement() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    for id in 1000..1004 {
        del(&mut idx, &mut want, id);
    }
    let job = idx.merge_runs_begin().unwrap().expect("two runs to merge");
    let built = job.build(&dir).unwrap();
    pin_marker(&dir, 0);
    let _ = idx.merge_runs_finish(built).unwrap();
    put(&mut idx, &mut want, 6000, 1);
    let fold = idx.consolidate_begin().unwrap().expect("something to fold");
    let built = fold.build(&dir).unwrap();
    let _ = idx.consolidate_finish(built).unwrap();
    put(&mut idx, &mut want, 6001, 1);
    flush(&mut idx, &dir);
    drop(idx);
    serves(&dir, &want, "after a fold with a pending retirement");
}

/// An inline consolidate with a retirement pending whose marker is already
/// unlinked (the sync failed): the pending retirement survives the
/// consolidate's rebuild of the index object, so a later delete patch keeps
/// its tombstones. The lost unlink is simulated before the reopen.
#[test]
fn an_inline_fold_carries_a_pending_retirement() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    for id in 1000..1004 {
        del(&mut idx, &mut want, id);
    }
    let job = idx.merge_runs_begin().unwrap().expect("two runs to merge");
    let built = job.build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::RetireDirSync);
    let _ = idx.merge_runs_finish(built).unwrap();
    put(&mut idx, &mut want, 6000, 1);
    let _ = idx.consolidate().unwrap();
    del(&mut idx, &mut want, 2);
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    let built = patch.build(&dir).unwrap();
    let _ = idx.delete_patch_finish(built).unwrap();
    put(&mut idx, &mut want, 6001, 1);
    flush(&mut idx, &dir);
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::RetireDirSync));
    drop(idx);
    if dir.join("run-0").is_dir() {
        std::fs::write(dir.join("run-0").join("run.ok"), b"ok").unwrap();
    }
    serves(
        &dir,
        &want,
        "after an inline fold with a pending retirement, as if the unlink was lost",
    );
}

fn pending_retirement_survives_immediate_reopen(inline: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    for id in 1000..1004 {
        del(&mut idx, &mut want, id);
    }
    let built = idx
        .merge_runs_begin()
        .unwrap()
        .unwrap()
        .build(&dir)
        .unwrap();
    pin_marker(&dir, 0);
    let merged = idx.merge_runs_finish(built);
    assert!(merged.unwrap().cleanup_error().is_some());
    put(&mut idx, &mut want, 6000, 1);
    let folded = if inline {
        idx.consolidate()
    } else {
        let built = idx
            .consolidate_begin()
            .unwrap()
            .unwrap()
            .build(&dir)
            .unwrap();
        idx.consolidate_finish(built)
    };
    assert!(folded.unwrap().cleanup_error().is_some());
    assert!(dir.join("run-0/run.ok").exists());
    drop(idx);
    serves(
        &dir,
        &want,
        "immediately after fold with a pending retirement",
    );
}

#[test]
fn a_background_fold_with_pending_retirement_is_safe_before_any_later_flush() {
    pending_retirement_survives_immediate_reopen(false);
}

#[test]
fn an_inline_fold_with_pending_retirement_is_safe_before_any_later_flush() {
    pending_retirement_survives_immediate_reopen(true);
}

fn suffix_over_a_post_begin_run(pending: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    del(&mut idx, &mut want, 1000);
    let merged = idx
        .merge_runs_begin()
        .unwrap()
        .unwrap()
        .build(&dir)
        .unwrap();
    if pending {
        pin_marker(&dir, 0);
    }
    let outcome = idx.merge_runs_finish(merged).unwrap();
    assert_eq!(outcome.cleanup_error().is_some(), pending);
    put(&mut idx, &mut want, 6000, 1);
    let fold = idx.consolidate_begin().unwrap().unwrap();
    put(&mut idx, &mut want, 2000, 1);
    put(&mut idx, &mut want, 2001, 1);
    flush(&mut idx, &dir); // Replaces the WAL captured at the fold's begin.
    del(&mut idx, &mut want, 2000); // Masks a row in the post-begin run.
    put(&mut idx, &mut want, 2001, 2);
    del(&mut idx, &mut want, 1);
    put(&mut idx, &mut want, 1, 2); // A newer insert must cancel the delete.
    let outcome = idx.consolidate_finish(fold.build(&dir).unwrap()).unwrap();
    assert_eq!(outcome.cleanup_error().is_some(), pending);
    let mut got = idx.live_ids();
    got.sort_unstable();
    assert_eq!(got, want.keys().copied().collect::<Vec<_>>());
    for (&id, vector) in &want {
        assert_eq!(idx.get(id).unwrap().as_ref(), Some(vector));
    }
    drop(idx);
    serves(
        &dir,
        &want,
        "suffix replay over a run born after fold begin",
    );
}

#[test]
fn suffix_replay_preserves_post_begin_run_versions_without_pending_retirements() {
    suffix_over_a_post_begin_run(false);
}

#[test]
fn suffix_replay_preserves_post_begin_run_versions_with_pending_retirements() {
    suffix_over_a_post_begin_run(true);
}

/// What the index serves in memory, without a reopen.
fn serves_now(idx: &DiskVamanaIndex, want: &Want, what: &str) {
    let mut got = idx.live_ids();
    got.sort_unstable();
    let extra: Vec<u64> = got
        .iter()
        .filter(|i| !want.contains_key(i))
        .copied()
        .collect();
    let missing: Vec<u64> = want.keys().filter(|i| !got.contains(i)).copied().collect();
    assert!(
        extra.is_empty() && missing.is_empty(),
        "{what}: served {} extra ids {extra:?}, missing {missing:?}",
        extra.len()
    );
    assert_eq!(idx.len(), want.len(), "{what}: the live count");
    for (&id, v) in want {
        assert_eq!(
            idx.get(id).unwrap().as_ref(),
            Some(v),
            "{what}: the vector of {id}"
        );
    }
}

/// A row deleted while its flush is building: the run about to be published
/// still holds it, and only the tombstone masks it. A delete patch finishing
/// in between must keep that tombstone although the run is not a layer yet.
#[test]
fn a_delete_patch_during_a_flush_keeps_the_tombstones_of_the_flushed_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    for id in 1000..1004 {
        put(&mut idx, &mut want, id, 1);
    }
    let flush = idx.flush_begin().unwrap().expect("a delta to flush");
    del(&mut idx, &mut want, 1000);
    del(&mut idx, &mut want, 1);
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    let _ = idx.delete_patch_finish(patch.build(&dir).unwrap()).unwrap();
    idx.flush_finish(flush.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    serves_now(&idx, &want, "after a delete patch during a flush");
    drop(idx);
    serves(&dir, &want, "reopened after a delete patch during a flush");
}

/// An old retirement left pending, then a delete patch that succeeds: the
/// pending run's deleted rows stay masked in memory, at an immediate reopen,
/// and after a flush rewrites the WAL from the tombstones kept. The patch
/// reports the retirement it could not certify.
fn pending_retirement_then_delete_patch(flush_after: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    for id in 1000..1004 {
        del(&mut idx, &mut want, id);
    }
    let merged = idx
        .merge_runs_begin()
        .unwrap()
        .unwrap()
        .build(&dir)
        .unwrap();
    pin_marker(&dir, 0);
    assert!(
        idx.merge_runs_finish(merged)
            .unwrap()
            .cleanup_error()
            .is_some()
    );
    del(&mut idx, &mut want, 1);
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    let out = idx.delete_patch_finish(patch.build(&dir).unwrap()).unwrap();
    assert!(
        out.cleanup_error().is_some(),
        "a delete patch that left a retirement pending reported a clean finish"
    );
    assert!(dir.join("run-0/run.ok").exists());
    serves_now(
        &idx,
        &want,
        "after a delete patch with a pending retirement",
    );
    if flush_after {
        put(&mut idx, &mut want, 5000, 1);
        flush(&mut idx, &dir);
    }
    drop(idx);
    serves(
        &dir,
        &want,
        "reopened after a delete patch with a pending retirement",
    );
}

#[test]
fn a_delete_patch_with_a_pending_retirement_is_safe_at_an_immediate_reopen() {
    pending_retirement_then_delete_patch(false);
}

#[test]
fn a_delete_patch_with_a_pending_retirement_is_safe_after_the_next_flush() {
    pending_retirement_then_delete_patch(true);
}

/// With nothing pending and no flush reserved, a fold and a delete patch do
/// prune: tombstones masking nothing any layer holds do not accumulate.
#[test]
fn tombstones_that_mask_nothing_are_pruned() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 1);
    for id in 1000..1004 {
        del(&mut idx, &mut want, id);
    }
    let fold = idx.consolidate_begin().unwrap().unwrap();
    idx.consolidate_finish(fold.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    assert_eq!(
        idx.tombstone_count(),
        0,
        "a fold kept tombstones of rows it folded away"
    );
    del(&mut idx, &mut want, 1);
    del(&mut idx, &mut want, 2);
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("dead base rows to reclaim");
    idx.delete_patch_finish(patch.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    assert_eq!(
        idx.tombstone_count(),
        0,
        "a delete patch kept tombstones of rows it removed"
    );
    serves_now(&idx, &want, "after the prunings");
    drop(idx);
    serves(&dir, &want, "reopened after the prunings");
}

/// A base row deleted after a delete patch began: the patched base was built
/// from the state at begin and still holds it, so its tombstone must survive
/// the patch's own pruning.
#[test]
fn a_row_deleted_during_a_delete_patch_stays_deleted() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    del(&mut idx, &mut want, 1);
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    del(&mut idx, &mut want, 2);
    idx.delete_patch_finish(patch.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    serves_now(&idx, &want, "after a delete during a delete patch");
    drop(idx);
    serves(&dir, &want, "reopened after a delete during a delete patch");
}

/// A pending retirement that the delete patch's own retry certifies: the
/// pruning decides on the settled state, so the tombstones that only the
/// retired run needed go in the same patch. The marker already gone is the
/// state an unlink leaves when its directory sync failed.
#[test]
fn a_delete_patch_prunes_on_the_retirements_it_settled() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    for id in 1000..1004 {
        del(&mut idx, &mut want, id);
    }
    let merged = idx
        .merge_runs_begin()
        .unwrap()
        .unwrap()
        .build(&dir)
        .unwrap();
    pin_marker(&dir, 0);
    assert!(
        idx.merge_runs_finish(merged)
            .unwrap()
            .cleanup_error()
            .is_some()
    );
    std::fs::remove_dir_all(dir.join("run-0").join("run.ok")).unwrap();
    del(&mut idx, &mut want, 1);
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    idx.delete_patch_finish(patch.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    assert!(
        !dir.join("run-0").exists(),
        "the fixture needs the retry to certify the retirement"
    );
    assert_eq!(
        idx.tombstone_count(),
        0,
        "tombstones kept for a run the patch itself retired"
    );
    serves_now(
        &idx,
        &want,
        "after a delete patch that settled a retirement",
    );
    drop(idx);
    serves(
        &dir,
        &want,
        "reopened after a delete patch that settled a retirement",
    );
}

/// A base row deleted while a fold builds: the new base still holds it, its
/// tombstone masks it, and it is counted once as dead - in memory and at the
/// reopen.
#[test]
fn a_row_deleted_during_a_fold_is_served_and_counted_as_deleted() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    put(&mut idx, &mut want, 1000, 1);
    let fold = idx.consolidate_begin().unwrap().unwrap();
    del(&mut idx, &mut want, 3);
    idx.consolidate_finish(fold.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    serves_now(&idx, &want, "after a delete during a fold");
    drop(idx);
    serves(&dir, &want, "reopened after a delete during a fold");
}

fn markers(dir: &Path, seqs: &[u64]) -> Vec<bool> {
    seqs.iter()
        .map(|s| dir.join(format!("run-{s}")).join("run.ok").exists())
        .collect()
}

/// A fold whose CURRENT is renamed but not certified: a crash may still come
/// back to the old base, which needs the runs the fold folded. They keep
/// their markers until a later step certifies the base; then they retire.
fn fold_with_an_uncertified_base(inline: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    del(&mut idx, &mut want, 1000);
    let fold = if inline {
        None
    } else {
        Some(
            idx.consolidate_begin()
                .unwrap()
                .unwrap()
                .build(&dir)
                .unwrap(),
        )
    };
    failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
    let out = if inline {
        idx.consolidate()
    } else {
        idx.consolidate_finish(fold.unwrap())
    };
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::BaseCurrentDirSync));
    assert!(
        out.unwrap().cleanup_error().is_some(),
        "an uncertified base reported a clean fold"
    );
    assert_eq!(
        markers(&dir, &[0, 1]),
        [true, true],
        "sources retired before the base that replaces them is certified"
    );
    serves_now(&idx, &want, "after a fold with an uncertified base");
    // The next step that settles retirements certifies the base first.
    del(&mut idx, &mut want, 1);
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    idx.delete_patch_finish(patch.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    assert_eq!(
        markers(&dir, &[0, 1]),
        [false, false],
        "a certified base did not release its sources"
    );
    serves_now(&idx, &want, "after the base was certified");
    drop(idx);
    serves(&dir, &want, "reopened after the base was certified");
}

#[test]
fn a_background_fold_keeps_its_sources_until_its_base_is_certified() {
    fold_with_an_uncertified_base(false);
}

#[test]
fn an_inline_fold_keeps_its_sources_until_its_base_is_certified() {
    fold_with_an_uncertified_base(true);
}

/// While the base is not certified, a flush must not rewrite the WAL: rows
/// folded into the uncertified base are recorded only there. The flush fails
/// before publishing and gives its rows back; once the base is certified it
/// goes through.
fn flush_after_an_uncertified_fold(inline: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    put(&mut idx, &mut want, 1000, 1);
    if inline {
        failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
        assert!(idx.consolidate().unwrap().cleanup_error().is_some());
    } else {
        let fold = idx
            .consolidate_begin()
            .unwrap()
            .unwrap()
            .build(&dir)
            .unwrap();
        failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
        assert!(
            idx.consolidate_finish(fold)
                .unwrap()
                .cleanup_error()
                .is_some()
        );
    }
    put(&mut idx, &mut want, 2000, 1);
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(&dir).unwrap();
    let out = idx.flush_finish(built);
    failpoint::disarm_all();
    assert!(
        out.is_err(),
        "a flush compacted the WAL over an uncertified base"
    );
    assert!(
        !dir.join("run-0").exists(),
        "the flush published a run it could not make safe"
    );
    serves_now(&idx, &want, "after a flush refused by an uncertified base");
    flush(&mut idx, &dir);
    serves_now(&idx, &want, "after the flush went through");
    drop(idx);
    serves(&dir, &want, "reopened after the flush");
}

#[test]
fn a_flush_waits_for_an_uncertified_base() {
    flush_after_an_uncertified_fold(false);
}

/// The inline fold reopens the index: the debt must survive the reopen.
#[test]
fn a_flush_waits_for_the_base_of_an_uncertified_inline_fold() {
    flush_after_an_uncertified_fold(true);
}

/// A delete patch whose own CURRENT is not certified keeps every tombstone:
/// the old base, which a crash may come back to, still holds the dead rows.
#[test]
fn a_delete_patch_with_an_uncertified_base_prunes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    del(&mut idx, &mut want, 1);
    del(&mut idx, &mut want, 2);
    let before = idx.tombstone_count();
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("dead base rows to reclaim")
        .build(&dir)
        .unwrap();
    failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
    let out = idx.delete_patch_finish(patch);
    failpoint::disarm_all();
    assert!(out.unwrap().cleanup_error().is_some());
    assert_eq!(
        idx.tombstone_count(),
        before,
        "tombstones pruned against an uncertified base"
    );
    serves_now(&idx, &want, "after a delete patch with an uncertified base");
    drop(idx);
    serves(
        &dir,
        &want,
        "reopened after a delete patch with an uncertified base",
    );
}

/// A run pending retirement survives an inline fold's reopen on disk (its
/// marker cannot be unlinked yet) but not as a served layer: its rows are in
/// the new base. Served, it would shadow the base copies; a delete patch
/// drops those, and the retirement that later succeeds leaves the rows in no
/// layer.
#[test]
fn a_run_pending_across_an_inline_fold_is_not_served_again() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    let merged = idx
        .merge_runs_begin()
        .unwrap()
        .unwrap()
        .build(&dir)
        .unwrap();
    pin_marker(&dir, 0);
    assert!(
        idx.merge_runs_finish(merged)
            .unwrap()
            .cleanup_error()
            .is_some()
    );
    assert!(
        idx.consolidate().unwrap().cleanup_error().is_some(),
        "the fixture needs run-0 still pending"
    );
    std::fs::remove_dir_all(dir.join("run-0").join("run.ok")).unwrap();
    del(&mut idx, &mut want, 1);
    let patch = idx
        .delete_patch_begin()
        .unwrap()
        .expect("a dead base row to reclaim");
    idx.delete_patch_finish(patch.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    assert!(
        !dir.join("run-0").exists(),
        "the fixture needs the retirement certified"
    );
    serves_now(&idx, &want, "after the pending run was retired");
    drop(idx);
    serves(&dir, &want, "reopened after the pending run was retired");
}

fn files_of(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            // A job's staging directory is its own, not the index's.
            if p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("merging-")
            {
                continue;
            }
            if p.is_dir() {
                stack.push(p.clone());
            }
            out.push(p);
        }
    }
    out.sort();
    out
}

/// A merge whose run marker is written but not certified: the finish fails
/// before its commit, the merged run - named and marked under the index,
/// never served - stays pending with its ids. Deletes, a delete patch, a
/// compaction and a reopen bring nothing back.
#[test]
fn an_unadopted_merged_run_protects_deletes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    let job = idx.merge_runs_begin().unwrap().expect("two runs to merge");
    let built = job.build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::RunMarkerSync);
    let out = idx.merge_runs_finish(built);
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::RunMarkerSync));
    assert!(
        out.is_err(),
        "a merge whose marker is not certified reported success"
    );
    assert!(
        dir.join("run-2").join("run.ok").exists(),
        "the fixture needs the merged run marked on disk"
    );
    for id in (1000..1003).chain(1100..1103) {
        del(&mut idx, &mut want, id);
    }
    // A second merge of the same sources drops the deleted rows and retires
    // the sources, while the unadopted run cannot be retired: from there it
    // is the only layer that holds those rows.
    pin_marker(&dir, 2);
    let job = idx
        .merge_runs_begin()
        .unwrap()
        .expect("the same two runs to merge again");
    let built = job.build(&dir).unwrap();
    let _ = idx.merge_runs_finish(built).unwrap();
    assert!(
        dir.join("run-2").join("run.ok").exists(),
        "the fixture needs the unadopted run left in place"
    );
    assert!(
        !dir.join("run-0").exists() && !dir.join("run-1").exists(),
        "the fixture needs the sources retired"
    );
    prune_compact(&mut idx, &mut want, &dir);
    drop(idx);
    serves(&dir, &want, "after a merge whose marker was not certified");
}

/// Merge with no survivor: a finish that retires cleanly takes the runs out
/// and their directories with them; one that cannot stays pending, and a
/// later retry certifies it.
#[test]
fn a_merge_with_no_survivor_finishes_or_retries_its_retirement() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = make(&dir, 0..64);
    let mut want = base(0..64);
    runs(&mut idx, &mut want, &dir, 2);
    for id in (1000..1010).chain(1100..1110) {
        del(&mut idx, &mut want, id);
    }
    let job = idx
        .merge_runs_begin()
        .unwrap()
        .expect("runs with no survivor to take out");
    let built = job.build(&dir).unwrap();
    idx.merge_runs_finish(built).unwrap().expect_clean();
    assert!(
        !dir.join("run-0").exists() && !dir.join("run-1").exists(),
        "retired runs left their directories"
    );

    runs(&mut idx, &mut want, &dir, 2);
    let dead: Vec<u64> = want
        .keys()
        .copied()
        .filter(|id| (1000..1010).contains(id) || (1100..1110).contains(id))
        .collect();
    for id in dead {
        del(&mut idx, &mut want, id);
    }
    let job = idx
        .merge_runs_begin()
        .unwrap()
        .expect("two more runs with no survivor");
    let built = job.build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::RetireDirSync);
    let out = idx.merge_runs_finish(built).unwrap();
    failpoint::disarm_all();
    assert!(out.cleanup_error().is_some());
    let pending: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("run-"))
        .collect();
    assert_eq!(
        pending.len(),
        2,
        "the uncertified runs' directories must stay: {pending:?}"
    );
    prune_compact(&mut idx, &mut want, &dir);
    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| pending.contains(n))
        .collect();
    assert!(
        left.is_empty(),
        "the retry did not certify the pending retirement"
    );
    drop(idx);
    serves(
        &dir,
        &want,
        "after a merge with no survivor, clean and retried",
    );
}
