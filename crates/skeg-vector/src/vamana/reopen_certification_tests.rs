// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A `CURRENT` that a process renamed and died before certifying may or may
//! not be durable. What an open of that store may do depends on it: the old
//! base is what a power cut can bring back, and it needs the WAL records and
//! the runs the new base made redundant.

use std::collections::BTreeMap;
use std::path::Path;

use super::crash_model::Op;
use super::fsx::{Event, Fault, fail_next, record};
use super::tests::random_vectors;
use super::*;
use crate::QuantKind;
use crate::failpoint::{self, WriteFailpoint};

const DIM: usize = 16;
const ID: u64 = 51;

fn tier() -> QuantKind {
    QuantKind::TurboQuant { bits: 2 }
}

fn slot_named_by_current(dir: &Path) -> String {
    std::fs::read_to_string(dir.join(CURRENT_FILE)).unwrap()
}

/// Every file under `dir` with its bytes, and every directory.
fn snapshot(dir: &Path) -> BTreeMap<String, Option<Vec<u8>>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
            if p.is_dir() {
                out.insert(rel, None);
                stack.push(p);
            } else {
                out.insert(rel, Some(std::fs::read(&p).unwrap()));
            }
        }
    }
    out
}

/// A base that holds row `ID`, then a delete of it that is acknowledged
/// (synced) and folded into a new base whose `CURRENT` is renamed and not
/// certified. The process dies there.
///
/// Returns what `CURRENT` held before the fold, which a power cut would
/// bring back, and what it holds now.
fn store_with_an_uncertified_delete(dir: &Path) -> (String, String) {
    let mut idx = DiskVamanaIndex::create_empty_with_tier(dir, DIM, 64, tier()).unwrap();
    idx.set_auto_flush(false);
    let fill = random_vectors(200, DIM, 5);
    for (i, v) in fill.chunks_exact(DIM).enumerate() {
        idx.insert_versioned(i as u64 + 100, v, VectorVersion::new(1))
            .unwrap();
    }
    idx.insert_versioned(ID, &random_vectors(1, DIM, 11), VectorVersion::new(1))
        .unwrap();
    idx.consolidate().unwrap().expect_clean();
    let old = slot_named_by_current(dir);
    assert!(idx.delete_versioned(ID, VectorVersion::new(5)).unwrap());
    idx.sync_wal().unwrap();
    failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
    let out = idx.consolidate().unwrap();
    failpoint::disarm_all();
    assert!(
        failpoint::fired(WriteFailpoint::BaseCurrentDirSync),
        "window never entered"
    );
    assert!(
        out.cleanup_error().is_some(),
        "setup: the fold is not certified"
    );
    let new = slot_named_by_current(dir);
    assert_ne!(old, new, "setup: CURRENT names the new base");
    assert!(
        dir.join(format!("g{old}")).is_dir(),
        "setup: the old base is still there"
    );
    drop(idx);
    (old, new)
}

/// Compact the WAL of the reopened index; the sync of the directory after the
/// rename is refused, so the rename is not certified.
fn compact_with_the_rename_not_certified(idx: &mut DiskVamanaIndex) {
    failpoint::arm(WriteFailpoint::WalReplaceDirSync);
    let out = idx
        .compact_wal_when_idle()
        .expect("an idle index compacts after a reopen")
        .unwrap();
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::WalReplaceDirSync));
    assert!(out.cleanup_error().is_some());
}

fn the_row_stays_deleted(dir: &Path, what: &str) {
    let re = DiskVamanaIndex::open_with_tier(dir, tier()).unwrap();
    assert!(
        re.get(ID).unwrap().is_none(),
        "{what}: the deleted row came back"
    );
}

#[test]
fn a_reopen_certifies_current_before_it_changes_anything() {
    let dir = tempfile::TempDir::new().unwrap();
    let (old, new) = store_with_an_uncertified_delete(dir.path());
    let wal_before = std::fs::read(dir.path().join(DELTA_LOG_FILE)).unwrap();

    let recording = record(dir.path());
    let mut re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    let trace = recording.finish();
    let first = trace
        .events
        .iter()
        .find(|e| !matches!(e, Event::Failed { .. }))
        .expect("a writable open records its sync");
    assert_eq!(
        first,
        &Event::Did(Op::SyncDir { ino: 0 }),
        "the first thing a writable open does is certify the index directory"
    );

    // The rename of the compacted WAL is the one thing a power cut may lose
    // now; CURRENT is certain.
    compact_with_the_rename_not_certified(&mut re);
    drop(re);
    assert_eq!(slot_named_by_current(dir.path()), new);
    the_row_stays_deleted(dir.path(), "the compacted WAL");
    std::fs::write(dir.path().join(DELTA_LOG_FILE), &wal_before).unwrap();
    the_row_stays_deleted(dir.path(), "the WAL before the rename");
    assert!(dir.path().join(format!("g{old}")).is_dir());
}

#[test]
fn a_reopen_that_cannot_certify_current_changes_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    store_with_an_uncertified_delete(dir.path());
    let before = snapshot(dir.path());

    fail_next(Fault::DirSync);
    let refused = DiskVamanaIndex::open_with_tier(dir.path(), tier());
    assert!(
        refused.is_err(),
        "a writable open that cannot certify must fail"
    );
    drop(refused);
    assert_eq!(
        snapshot(dir.path()),
        before,
        "the refused open altered the store"
    );

    // The refusal is not remembered: the next open certifies and serves.
    the_row_stays_deleted(dir.path(), "the open after a refused one");
}

#[test]
fn a_read_only_open_does_not_certify_or_touch_the_disk() {
    let dir = tempfile::TempDir::new().unwrap();
    store_with_an_uncertified_delete(dir.path());
    let before = snapshot(dir.path());

    let recording = record(dir.path());
    let ro =
        DiskVamanaIndex::open_with_tier_full_read_only(dir.path(), tier(), false, false).unwrap();
    let trace = recording.finish();
    drop(ro);
    let changes: Vec<&Event> = trace
        .events
        .iter()
        .filter(|e| !matches!(e, Event::Failed { .. }))
        .collect();
    assert!(
        changes.is_empty(),
        "a read-only open did something: {changes:?}"
    );
    assert_eq!(snapshot(dir.path()), before);
}

/// An index whose WAL was replaced and whose rename is not certified: the
/// state "rename visible, durability to confirm". Returns the index and the
/// WAL a power cut that loses the rename brings back.
fn index_with_an_uncertified_wal_rename(dir: &Path) -> (DiskVamanaIndex, Vec<u8>) {
    let mut idx = DiskVamanaIndex::create_empty_with_tier(dir, DIM, 64, tier()).unwrap();
    idx.set_auto_flush(false);
    for id in 0..20u64 {
        idx.insert_versioned(id, &random_vectors(1, DIM, id), VectorVersion::new(1))
            .unwrap();
        assert!(idx.delete_versioned(id, VectorVersion::new(2)).unwrap());
    }
    idx.sync_wal().unwrap();
    let old_wal = std::fs::read(dir.join(DELTA_LOG_FILE)).unwrap();
    failpoint::arm(WriteFailpoint::WalReplaceDirSync);
    let out = idx.compact_wal_when_idle().expect("idle").unwrap();
    failpoint::disarm_all();
    assert!(
        out.cleanup_error().is_some(),
        "setup: the rename is not certified"
    );
    assert_ne!(
        std::fs::read(dir.join(DELTA_LOG_FILE)).unwrap(),
        old_wal,
        "setup: the WAL was replaced"
    );
    (idx, old_wal)
}

fn new_row() -> (u64, Vec<f32>) {
    (900, random_vectors(1, DIM, 900))
}

/// The directory sync fails again: `sync_wal` says so, and the power cut that
/// brings the old WAL back loses nothing the last successful sync covered.
#[test]
fn a_sync_wal_cannot_succeed_while_the_wal_rename_is_uncertified() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut idx, old_wal) = index_with_an_uncertified_wal_rename(dir.path());
    let (id, v) = new_row();
    failpoint::arm(WriteFailpoint::WalReplaceDirSync);
    let appended = idx.insert_versioned(id, &v, VectorVersion::new(1));
    let synced = idx.sync_wal();
    failpoint::disarm_all();
    assert!(
        appended.is_err() || synced.is_err(),
        "the write was admitted and covered while the rename of the WAL is not durable"
    );
    drop(idx);
    std::fs::write(dir.path().join(DELTA_LOG_FILE), &old_wal).unwrap();
    let re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    for id in 0..20u64 {
        assert!(
            re.get(id).unwrap().is_none(),
            "row {id}, deleted before the last sync, came back"
        );
    }
}

/// The directory sync succeeds: a write and a `sync_wal` that returns `Ok`
/// are recovered from the new WAL, whose rename is now durable.
#[test]
fn a_write_after_a_certified_wal_rename_is_recovered_from_the_new_wal() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut idx, _) = index_with_an_uncertified_wal_rename(dir.path());
    let (id, v) = new_row();
    idx.insert_versioned(id, &v, VectorVersion::new(1)).unwrap();
    idx.sync_wal().unwrap();
    drop(idx);
    let re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    assert!(
        re.get(id).unwrap().is_some(),
        "a covered write was not recovered"
    );
}

/// An append is refused, not admitted, while the rename cannot be certified,
/// and admitted again once it can.
#[test]
fn appends_wait_for_the_wal_rename_to_be_certified() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut idx, _) = index_with_an_uncertified_wal_rename(dir.path());
    let (id, v) = new_row();
    let (len, delta) = (idx.len(), idx.delta_len());
    failpoint::arm(WriteFailpoint::WalReplaceDirSync);
    assert!(idx.insert_versioned(id, &v, VectorVersion::new(1)).is_err());
    failpoint::disarm_all();
    assert!(
        idx.get(id).unwrap().is_none(),
        "a refused append reached the delta"
    );
    assert_eq!(
        (idx.len(), idx.delta_len()),
        (len, delta),
        "a refused append changed the index"
    );
    // The retry certifies the rename, then appends.
    idx.insert_versioned(id, &v, VectorVersion::new(1)).unwrap();
    idx.sync_wal().unwrap();
    drop(idx);
    let re = DiskVamanaIndex::open_with_tier(dir.path(), tier()).unwrap();
    assert!(
        re.get(id).unwrap().is_some(),
        "the retried write was not recovered"
    );
}

/// `sync_wal` covers a pending rename on its own, before any append.
#[test]
fn a_sync_wal_certifies_the_wal_rename_itself_or_fails() {
    let dir = tempfile::TempDir::new().unwrap();
    let (idx, _) = index_with_an_uncertified_wal_rename(dir.path());
    failpoint::arm(WriteFailpoint::WalReplaceDirSync);
    assert!(
        idx.sync_wal().is_err(),
        "sync_wal succeeded with the rename uncertified"
    );
    failpoint::disarm_all();
    idx.sync_wal().unwrap();
}

/// Once certified, the directory is not synced again for the same rename.
#[test]
fn a_certified_wal_rename_is_not_certified_again() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut idx, _) = index_with_an_uncertified_wal_rename(dir.path());
    let recording = record(dir.path());
    let (id, v) = new_row();
    idx.insert_versioned(id, &v, VectorVersion::new(1)).unwrap();
    idx.insert_versioned(id + 1, &v, VectorVersion::new(1))
        .unwrap();
    idx.sync_wal().unwrap();
    let trace = recording.finish();
    let syncs = trace
        .events
        .iter()
        .filter(|e| matches!(e, Event::Did(Op::SyncDir { .. })))
        .count();
    assert_eq!(
        syncs, 1,
        "the rename was certified more than once: {:?}",
        trace.events
    );
}
