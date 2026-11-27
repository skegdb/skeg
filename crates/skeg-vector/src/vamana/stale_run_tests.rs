// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A fold whose retirement of the older run fails leaves that run on disk: a
//! reopen must not serve it above the base that holds the newer copy of its
//! rows. The vector a read returns and the version the index reports for the
//! row belong to the same write.

use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use super::tests::random_vectors;
use super::*;
use crate::QuantKind;

const DIM: usize = 16;
const ID: u64 = 51;

fn tier() -> QuantKind {
    QuantKind::TurboQuant { bits: 2 }
}

fn flush(idx: &mut DiskVamanaIndex, dir: &Path) {
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
}

/// Row `ID` written at version 1 and flushed, written at version 2 and
/// flushed: two runs, an empty WAL. The older run's directory refuses the
/// unlink of its marker while the fold retires its runs, and is writable
/// again before the index is closed.
///
/// Returns the vectors of the two writes and the outcome of the fold.
fn fold_that_cannot_retire_the_older_run(dir: &Path) -> (Vec<f32>, Vec<f32>, FinishOutcome) {
    let mut idx = DiskVamanaIndex::create_empty_with_tier(dir, DIM, 64, tier()).unwrap();
    idx.set_auto_flush(false);
    let (old, new) = (random_vectors(1, DIM, 11), random_vectors(1, DIM, 12));
    let fill = random_vectors(200, DIM, 5);
    for (i, v) in fill.chunks_exact(DIM).enumerate() {
        idx.insert_versioned(i as u64 + 100, v, VectorVersion::new(1))
            .unwrap();
    }
    idx.insert_versioned(ID, &old, VectorVersion::new(1))
        .unwrap();
    flush(&mut idx, dir);
    idx.insert_versioned(ID, &new, VectorVersion::new(2))
        .unwrap();
    flush(&mut idx, dir);
    assert_eq!(idx.run_count(), 2, "setup: the two copies are in two runs");
    assert_eq!(
        idx.delta_len(),
        0,
        "setup: nothing is left for the WAL to replay"
    );

    let older = dir.join(format!("run-{}", idx.run_dirs[0]));
    std::fs::set_permissions(&older, std::fs::Permissions::from_mode(0o555)).unwrap();
    let outcome = idx.consolidate();
    std::fs::set_permissions(&older, std::fs::Permissions::from_mode(0o755)).unwrap();
    let outcome = outcome.unwrap();
    assert!(
        older.join("run.ok").exists(),
        "setup: the older run kept its marker"
    );
    assert_eq!(
        idx.run_count(),
        0,
        "setup: the fold took the runs out of the served set"
    );
    (old, new, outcome)
}

#[test]
fn a_reopen_after_a_failed_retirement_serves_the_newest_copy() {
    let dir = tempfile::TempDir::new().unwrap();
    let (old, new, outcome) = fold_that_cannot_retire_the_older_run(dir.path());
    assert!(
        outcome.cleanup_error().is_some(),
        "setup: the fold reports the retirement it could not do"
    );

    let re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    let got = re.get(ID).unwrap().expect("row present");
    assert!(
        cosine_f32(&got, &new) > 0.999,
        "the read returned the copy of version 1 (cos to new {:.3}, to old {:.3}) \
         while the index reports version {}",
        cosine_f32(&got, &new),
        cosine_f32(&got, &old),
        re.version_of(ID).get()
    );
}

#[test]
fn a_failed_retirement_does_not_let_a_newer_run_go_before_an_older_one() {
    let dir = tempfile::TempDir::new().unwrap();
    let (_, _, outcome) = fold_that_cannot_retire_the_older_run(dir.path());
    assert!(outcome.cleanup_error().is_some());
    let marked = |seq: u64| {
        dir.path()
            .join(format!("run-{seq}"))
            .join("run.ok")
            .exists()
    };
    assert!(
        !marked(0) || marked(1),
        "the older run is still marked while the newer one is retired: a reopen serves it above the base"
    );
}

/// Row `ID` at version 1 in a run, at version 2 in the WAL; the fold puts
/// version 2 in the base, and the only run's retirement fails. The tail of
/// the WAL that held version 2 never reached the disk.
///
/// With `patch`, a delete patch of the new base runs before the retirement is
/// allowed again.
fn fold_that_cannot_retire_the_only_run_and_loses_the_wal_tail(
    dir: &Path,
    patch: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut idx = DiskVamanaIndex::create_empty_with_tier(dir, DIM, 64, tier()).unwrap();
    idx.set_auto_flush(false);
    let (old, new) = (random_vectors(1, DIM, 11), random_vectors(1, DIM, 12));
    let fill = random_vectors(200, DIM, 5);
    for (i, v) in fill.chunks_exact(DIM).enumerate() {
        idx.insert_versioned(i as u64 + 100, v, VectorVersion::new(1))
            .unwrap();
    }
    idx.insert_versioned(ID, &old, VectorVersion::new(1))
        .unwrap();
    flush(&mut idx, dir);
    let synced = std::fs::metadata(dir.join(DELTA_LOG_FILE)).unwrap().len();
    idx.insert_versioned(ID, &new, VectorVersion::new(2))
        .unwrap();

    let run = dir.join(format!("run-{}", idx.run_dirs[0]));
    std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o555)).unwrap();
    let outcome = idx.consolidate();
    if patch {
        for id in 100..150 {
            idx.delete_versioned(id, VectorVersion::new(5)).unwrap();
        }
        let job = idx
            .delete_patch_begin()
            .unwrap()
            .expect("dead base rows to patch out");
        let patched = idx.delete_patch_finish(job.build(dir).unwrap()).unwrap();
        assert!(
            patched.cleanup_error().is_some(),
            "setup: the run is still pending"
        );
    }
    std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(
        outcome.unwrap().cleanup_error().is_some(),
        "setup: the retirement failed"
    );
    assert!(
        run.join("run.ok").exists(),
        "setup: the run kept its marker"
    );
    drop(idx);
    let log = std::fs::OpenOptions::new()
        .write(true)
        .open(dir.join(DELTA_LOG_FILE))
        .unwrap();
    log.set_len(synced).unwrap();
    (old, new)
}

#[test]
fn a_run_the_base_absorbed_is_not_served_when_the_wal_tail_is_lost() {
    let dir = tempfile::TempDir::new().unwrap();
    let (old, new) = fold_that_cannot_retire_the_only_run_and_loses_the_wal_tail(dir.path(), false);

    let re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    let got = re.get(ID).unwrap().expect("row present");
    assert!(
        cosine_f32(&got, &new) > 0.999,
        "the read returned the copy of version 1 (cos to new {:.3}, to old {:.3}) \
         while the index reports version {}",
        cosine_f32(&got, &new),
        cosine_f32(&got, &old),
        re.version_of(ID).get()
    );
}

#[test]
fn a_run_flushed_after_a_reopen_outranks_the_floor_the_fold_left() {
    let dir = tempfile::TempDir::new().unwrap();
    let (_, new) = fold_that_cannot_retire_the_only_run_and_loses_the_wal_tail(dir.path(), false);
    let mut re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    let newest = random_vectors(1, DIM, 13);
    re.insert_versioned(ID, &newest, VectorVersion::new(3))
        .unwrap();
    flush(&mut re, dir.path());
    drop(re);

    let re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    let got = re.get(ID).unwrap().expect("row present");
    assert!(
        cosine_f32(&got, &newest) > 0.999,
        "the flushed run was dropped as folded"
    );
    assert!(cosine_f32(&got, &new) < 0.999);
}

#[test]
fn a_reopen_leaves_the_run_the_base_absorbed_on_disk() {
    let dir = tempfile::TempDir::new().unwrap();
    fold_that_cannot_retire_the_only_run_and_loses_the_wal_tail(dir.path(), false);
    let run = dir.path().join("run-0");

    let re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    assert_eq!(re.run_count(), 0, "the absorbed run is not served");
    assert!(
        run.join("run.ok").exists(),
        "the open retired a run before any fold certified the base that absorbed it"
    );
}

#[test]
fn a_delete_patch_keeps_the_floor_of_the_base_it_replaces() {
    let dir = tempfile::TempDir::new().unwrap();
    let (old, new) = fold_that_cannot_retire_the_only_run_and_loses_the_wal_tail(dir.path(), true);

    let re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    let got = re.get(ID).unwrap().expect("row present");
    assert!(
        cosine_f32(&got, &new) > 0.999,
        "the patched base lost the floor: the read returned version 1 (cos to new {:.3}, to old {:.3})",
        cosine_f32(&got, &new),
        cosine_f32(&got, &old)
    );
}
