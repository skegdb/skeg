// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! An insert commits at its WAL append. The inline flush that may follow is
//! an optimisation: when it fails, the insert still returns `Ok`, the index
//! holds the flush's error, and the inline flush stays suspended until an
//! explicit flush completes cleanly or the index is reopened.
//!
//! The flush is made to fail by a read-only index directory: creating the
//! flush's staging directory is refused, while the WAL handle, already open,
//! still appends.
#![cfg(unix)]

use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use skeg_vector::failpoint::{WriteFailpoint, arm, disarm_all, fired};
use skeg_vector::{DiskVamanaIndex, FinishOutcome, PayloadRef, VectorVersion};

const DIM: usize = 8;
/// The delta size at which an insert flushes inline.
const FLUSH: u64 = 4096;

fn v(id: u64) -> Vec<f32> {
    (0..DIM)
        .map(|d| ((id * 31 + d as u64 * 7) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

fn put(idx: &mut DiskVamanaIndex, id: u64) -> io::Result<()> {
    idx.insert_with_payload(id, &v(id), VectorVersion::new(id + 1), PayloadRef::Blob(id))
}

/// The row `id` as written by [`put`]: vector, version and payload reference.
fn assert_row(idx: &DiskVamanaIndex, id: u64, when: &str) {
    assert_eq!(idx.get(id).unwrap(), Some(v(id)), "{when}: vector of {id}");
    assert_eq!(
        idx.version_of(id),
        VectorVersion::new(id + 1),
        "{when}: version of {id}"
    );
    assert_eq!(
        idx.payload_ref_of(id),
        PayloadRef::Blob(id),
        "{when}: payload reference of {id}"
    );
}

fn wal_len(dir: &Path) -> u64 {
    std::fs::metadata(dir.join("delta.log")).unwrap().len()
}

fn set_mode(dir: &Path, mode: u32) {
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode)).unwrap();
}

fn staging_left(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("flushing-"))
        .collect()
}

/// Gives the index directory its permissions back, so the temporary
/// directory can be removed whatever the test did.
struct Writable(PathBuf);

impl Drop for Writable {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
    }
}

/// An index with rows `0..FLUSH - 2`, no run yet.
fn below_threshold(dir: &Path) -> DiskVamanaIndex {
    let mut idx = DiskVamanaIndex::create_empty(dir, DIM, 32).unwrap();
    for id in 0..FLUSH - 2 {
        put(&mut idx, id).unwrap();
    }
    assert_eq!(idx.run_count(), 0, "no flush below the threshold");
    assert_eq!(idx.delta_len() as u64, FLUSH - 2);
    assert_row(&idx, FLUSH - 3, "before the fault");
    idx
}

/// The control row and the threshold row written with the directory
/// read-only; permissions given back. Returns the threshold insert's result
/// and the WAL growth of the control and of the threshold insert.
fn cross_read_only(idx: &mut DiskVamanaIndex, dir: &Path) -> (io::Result<()>, u64, u64) {
    set_mode(dir, 0o555);
    let w0 = wal_len(dir);
    put(idx, FLUSH - 2).expect("an insert below the threshold, read-only directory");
    let w1 = wal_len(dir);
    let got = put(idx, FLUSH - 1);
    let w2 = wal_len(dir);
    set_mode(dir, 0o755);
    (got, w1 - w0, w2 - w1)
}

/// An index whose inline flush failed on the threshold row, permissions
/// given back.
fn suspended(dir: &Path) -> DiskVamanaIndex {
    let mut idx = below_threshold(dir);
    let _ = cross_read_only(&mut idx, dir);
    idx
}

fn fault_kind(idx: &DiskVamanaIndex) -> Option<io::ErrorKind> {
    idx.auto_flush_fault().map(io::Error::kind)
}

#[test]
fn a_failed_inline_flush_leaves_the_insert_committed() {
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = tmp.path().join("index");
    let _w = Writable(dir.clone());
    let mut idx = below_threshold(&dir);
    let (got, control, crossing) = cross_read_only(&mut idx, &dir);
    if let Err(e) = &got {
        panic!("the insert crossing the threshold failed after its commit: {e}");
    }
    assert!(control > 0, "the control insert appended to the WAL");
    assert_eq!(
        crossing, control,
        "the threshold insert appended one record, the control's size"
    );
    assert_row(&idx, FLUSH - 1, "after the failed flush");
    assert_eq!(idx.delta_len() as u64, FLUSH, "the row is in the delta");
    assert_eq!(idx.run_count(), 0, "no run was published");
    assert!(
        staging_left(&dir).is_empty(),
        "staging left: {:?}",
        staging_left(&dir)
    );
    assert_eq!(
        fault_kind(&idx),
        Some(io::ErrorKind::PermissionDenied),
        "no retained fault after the failed inline flush"
    );

    drop(idx);
    let mut idx = DiskVamanaIndex::open(&dir).unwrap();
    assert_eq!(idx.len() as u64, FLUSH);
    assert_row(&idx, FLUSH - 1, "after the reopen");
    assert_row(&idx, FLUSH - 2, "after the reopen");
    assert!(idx.auto_flush_fault().is_none(), "a reopen holds no fault");
    put(&mut idx, FLUSH).unwrap();
    assert_eq!(
        idx.run_count(),
        1,
        "after a reopen the inline flush runs again"
    );
}

#[test]
fn no_inline_flush_while_suspended() {
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = tmp.path().join("index");
    let _w = Writable(dir.clone());
    let mut idx = suspended(&dir);
    for id in FLUSH..FLUSH + 20 {
        put(&mut idx, id).unwrap();
        assert_eq!(
            idx.run_count(),
            0,
            "an inline flush ran while suspended (insert {id})"
        );
    }
    assert_eq!(
        idx.delta_len() as u64,
        FLUSH + 20,
        "the delta grows while suspended"
    );
    assert_eq!(
        fault_kind(&idx),
        Some(io::ErrorKind::PermissionDenied),
        "no retained fault while suspended"
    );
    assert_eq!(
        fault_kind(&idx),
        Some(io::ErrorKind::PermissionDenied),
        "reading the fault consumed it"
    );

    idx.set_auto_flush(false);
    idx.set_auto_flush(true);
    put(&mut idx, FLUSH + 20).unwrap();
    assert_eq!(
        idx.run_count(),
        0,
        "an inline flush ran after the auto_flush toggle"
    );
    assert!(
        idx.auto_flush_fault().is_some(),
        "the auto_flush toggle cleared the fault"
    );
}

#[test]
fn only_a_clean_explicit_flush_resumes() {
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = tmp.path().join("index");
    let _w = Writable(dir.clone());
    let mut idx = suspended(&dir);
    assert!(
        idx.auto_flush_fault().is_some(),
        "no retained fault after the failed inline flush"
    );

    // A job begun and dropped.
    drop(idx.flush_begin().unwrap().expect("a delta to flush"));
    assert!(
        idx.auto_flush_fault().is_some(),
        "a dropped flush job cleared the fault"
    );
    assert_row(&idx, FLUSH - 1, "after a dropped job");

    // A finish that fails before its commit.
    let built = idx
        .flush_begin()
        .unwrap()
        .expect("a delta to flush")
        .build(&dir)
        .unwrap();
    set_mode(&dir, 0o555);
    let finish = idx.flush_finish(built);
    set_mode(&dir, 0o755);
    assert!(
        finish.is_err(),
        "the finish into a read-only directory failed: {finish:?}"
    );
    assert!(
        idx.auto_flush_fault().is_some(),
        "a failed flush_finish cleared the fault"
    );
    assert_row(&idx, FLUSH - 1, "after a failed finish");
    put(&mut idx, FLUSH).unwrap();
    assert_eq!(
        idx.run_count(),
        0,
        "an inline flush ran after a failed finish"
    );

    // A finish that commits and leaves something behind.
    let built = idx
        .flush_begin()
        .unwrap()
        .expect("a delta to flush")
        .build(&dir)
        .unwrap();
    arm(WriteFailpoint::WalReplaceDirSync);
    let finish = idx.flush_finish(built);
    disarm_all();
    assert!(
        fired(WriteFailpoint::WalReplaceDirSync),
        "the directory sync hook was reached"
    );
    assert!(
        matches!(finish, Ok(FinishOutcome::CommittedCleanupFailed(_))),
        "the finish committed with a cleanup failure: {finish:?}"
    );
    assert_eq!(idx.run_count(), 1, "the run was spliced in");
    assert!(
        idx.auto_flush_fault().is_some(),
        "CommittedCleanupFailed cleared the fault"
    );

    // A clean explicit flush.
    for id in FLUSH + 1..FLUSH + 5 {
        put(&mut idx, id).unwrap();
    }
    assert_eq!(
        idx.run_count(),
        1,
        "an inline flush ran after CommittedCleanupFailed"
    );
    let built = idx
        .flush_begin()
        .unwrap()
        .expect("a delta to flush")
        .build(&dir)
        .unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    assert!(
        idx.auto_flush_fault().is_none(),
        "a clean explicit flush left the fault"
    );
    assert_eq!(idx.run_count(), 2);

    // The inline flush runs again at the threshold.
    let from = FLUSH + 5;
    for id in from..from + FLUSH - 1 {
        put(&mut idx, id).unwrap();
    }
    assert_eq!(idx.run_count(), 2, "no inline flush below the threshold");
    put(&mut idx, from + FLUSH - 1).unwrap();
    assert_eq!(
        idx.run_count(),
        3,
        "the inline flush resumed after a clean explicit flush"
    );
    // In a run now: a payload reference reaches the delta and its staging
    // only, so the vector and the version are what is left to check.
    for id in [FLUSH - 1, FLUSH, from + FLUSH - 1] {
        assert_eq!(
            idx.get(id).unwrap(),
            Some(v(id)),
            "after the resumed flush: vector of {id}"
        );
        assert_eq!(
            idx.version_of(id),
            VectorVersion::new(id + 1),
            "after the resumed flush: version of {id}"
        );
    }
}

#[test]
fn a_wal_error_still_fails_the_insert() {
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = tmp.path().join("index");
    let mut idx = below_threshold(&dir);
    put(&mut idx, FLUSH - 2).unwrap();

    let w0 = wal_len(&dir);
    arm(WriteFailpoint::DeltaWalAppend);
    let got = put(&mut idx, FLUSH - 1);
    disarm_all();
    assert!(fired(WriteFailpoint::DeltaWalAppend));
    assert!(got.is_err(), "a WAL append failure returned Ok");
    assert_eq!(
        idx.get(FLUSH - 1).unwrap(),
        None,
        "the refused row is absent"
    );
    assert_eq!(
        wal_len(&dir),
        w0,
        "the refused append left the WAL as it was"
    );
    assert_eq!(idx.delta_len() as u64, FLUSH - 1);
    assert_eq!(idx.run_count(), 0);
    assert!(
        idx.auto_flush_fault().is_none(),
        "a WAL error was held as a flush fault"
    );

    put(&mut idx, FLUSH - 1).unwrap();
    assert_eq!(
        idx.run_count(),
        1,
        "the same insert, accepted, flushes inline"
    );

    arm(WriteFailpoint::DeltaWalAppendTorn);
    arm(WriteFailpoint::DeltaWalRollback);
    let got = put(&mut idx, FLUSH);
    disarm_all();
    assert!(
        got.is_err(),
        "a torn append whose rollback failed returned Ok"
    );
    let next = put(&mut idx, FLUSH + 1);
    let msg = next
        .expect_err("an append after a failed rollback was admitted")
        .to_string();
    assert!(msg.contains("reopen the index"), "{msg}");
    assert!(
        idx.auto_flush_fault().is_none(),
        "a WAL error was held as a flush fault"
    );
}

#[test]
fn a_synchronous_fold_keeps_the_fault() {
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = tmp.path().join("index");
    let _w = Writable(dir.clone());
    let mut idx = suspended(&dir);
    assert!(
        idx.auto_flush_fault().is_some(),
        "no retained fault after the failed inline flush"
    );

    // A fold that fails before its commit.
    set_mode(&dir, 0o555);
    let fold = idx.consolidate();
    set_mode(&dir, 0o755);
    assert!(
        fold.is_err(),
        "the fold into a read-only directory failed: {fold:?}"
    );
    assert_eq!(
        fault_kind(&idx),
        Some(io::ErrorKind::PermissionDenied),
        "a failed fold cleared the fault"
    );

    // A fold that commits: the index is rebuilt from the published base.
    idx.consolidate().unwrap().expect_clean();
    assert_eq!(
        fault_kind(&idx),
        Some(io::ErrorKind::PermissionDenied),
        "a synchronous fold cleared the fault"
    );
    assert_eq!(idx.delta_len(), 0, "the fold took the delta");
    for id in [0, FLUSH - 1] {
        assert_eq!(
            idx.get(id).unwrap(),
            Some(v(id)),
            "after the fold: vector of {id}"
        );
        assert_eq!(
            idx.version_of(id),
            VectorVersion::new(id + 1),
            "after the fold: version of {id}"
        );
    }
    for id in FLUSH..2 * FLUSH {
        put(&mut idx, id).unwrap();
    }
    assert_eq!(idx.delta_len() as u64, FLUSH);
    assert_eq!(
        idx.run_count(),
        0,
        "an inline flush ran after a synchronous fold"
    );

    // A fold that commits and leaves something behind.
    arm(WriteFailpoint::WalReplaceDirSync);
    let fold = idx.consolidate();
    disarm_all();
    assert!(
        fired(WriteFailpoint::WalReplaceDirSync),
        "the directory sync hook was reached"
    );
    assert!(
        matches!(fold, Ok(FinishOutcome::CommittedCleanupFailed(_))),
        "the fold committed with a cleanup failure: {fold:?}"
    );
    assert!(
        idx.auto_flush_fault().is_some(),
        "a fold with a cleanup failure cleared the fault"
    );
    assert_eq!(
        idx.get(2 * FLUSH - 1).unwrap(),
        Some(v(2 * FLUSH - 1)),
        "the folded row is served"
    );
}
