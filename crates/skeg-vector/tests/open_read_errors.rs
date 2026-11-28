// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A read that fails is not a file that is absent. Reopening an index reads
//! its delta WAL and discovers its runs; each of these fixtures makes one of
//! those reads fail while everything else about the directory stays usable,
//! and the open must refuse rather than serve what it could see.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use skeg_vector::failpoint::{WriteFailpoint, arm, disarm_all, fired};
use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

const DIM: usize = 8;

fn row(i: u64) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((i as usize * 31 + j * 17) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

/// A base of 32 rows, one run of 8 rows (100..108), and 4 rows in the WAL
/// (200..204).
fn index_with_run_and_wal(dir: &Path) -> PathBuf {
    let ids: Vec<u64> = (0..32).collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| row(i)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    let mut idx = DiskVamanaIndex::open(dir).unwrap();
    idx.set_auto_flush(false);
    for id in 100..108 {
        idx.insert(id, &row(id)).unwrap();
    }
    let built = idx
        .flush_begin()
        .unwrap()
        .expect("a delta to flush")
        .build(dir)
        .unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    for id in 200..204 {
        idx.insert(id, &row(id)).unwrap();
    }
    drop(idx);
    let run = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.file_name().unwrap().to_string_lossy().starts_with("run-"))
        .expect("the flush left a run");
    // The fixture itself: all of it reopens.
    let idx = DiskVamanaIndex::open(dir).unwrap();
    assert_eq!(idx.len(), 44);
    assert_eq!((idx.run_count(), idx.delta_len()), (1, 4));
    run
}

struct Restore(PathBuf, u32);
impl Drop for Restore {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(self.1));
    }
}

fn chmod(p: &Path, mode: u32) -> Restore {
    let old = std::fs::metadata(p).unwrap().permissions().mode();
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap();
    Restore(p.to_path_buf(), old)
}

#[test]
fn a_wal_that_cannot_be_read_refuses_the_open() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    index_with_run_and_wal(&dir);
    // A directory in its place: the WAL exists and cannot be opened, for
    // every user.
    let wal = dir.join("delta.log");
    std::fs::remove_file(&wal).unwrap();
    std::fs::create_dir(&wal).unwrap();
    let err = DiskVamanaIndex::open(&dir)
        .err()
        .expect("an open that forgot the WAL's rows");
    assert_ne!(err.kind(), std::io::ErrorKind::NotFound, "{err}");
}

#[test]
fn a_directory_that_cannot_be_listed_refuses_the_open() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    index_with_run_and_wal(&dir);
    // Searchable, not listable: every file opened by name still opens.
    let _r = chmod(&dir, 0o300);
    let err = DiskVamanaIndex::open(&dir)
        .err()
        .expect("an open that could not see its runs");
    assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied, "{err}");
}

/// The listing of the runs alone failing: the chmod above is refused by an
/// earlier read of the same directory, which would hide a discovery that
/// ignored its own failure.
#[test]
fn a_run_listing_that_fails_refuses_the_open() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    index_with_run_and_wal(&dir);
    arm(WriteFailpoint::ReopenRunListing);
    let got = DiskVamanaIndex::open(&dir);
    let hit = fired(WriteFailpoint::ReopenRunListing);
    disarm_all();
    assert!(hit, "the point was never reached");
    let err = got.err().expect("an open that could not list its runs");
    assert!(err.to_string().contains("listing runs"), "{err}");
}

#[test]
fn an_unreadable_directory_entry_refuses_the_open() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    index_with_run_and_wal(&dir);
    arm(WriteFailpoint::ReopenRunEntry);
    let got = DiskVamanaIndex::open(&dir);
    let hit = fired(WriteFailpoint::ReopenRunEntry);
    disarm_all();
    assert!(hit, "the point was never reached");
    let err = got
        .err()
        .expect("an open that skipped an entry it could not read");
    assert!(err.to_string().contains("listing runs"), "{err}");
}

#[test]
fn a_run_marker_that_cannot_be_checked_refuses_the_open_and_keeps_the_run() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let run = index_with_run_and_wal(&dir);
    // A link to itself: whether `run.ok` exists cannot be known, for every
    // user.
    let marker = run.join("run.ok");
    let saved = std::fs::read(&marker).unwrap();
    std::fs::remove_file(&marker).unwrap();
    std::os::unix::fs::symlink("run.ok", &marker).unwrap();
    let err = DiskVamanaIndex::open(&dir)
        .err()
        .expect("an open that took an unknown marker for an absent one");
    assert!(err.to_string().contains("run.ok"), "{err}");
    assert!(
        marker.symlink_metadata().is_ok() && run.exists(),
        "the run was removed"
    );
    std::fs::remove_file(&marker).unwrap();
    std::fs::write(&marker, saved).unwrap();
    assert_eq!(
        DiskVamanaIndex::open(&dir).unwrap().len(),
        44,
        "the store is whole once readable again"
    );
}
