// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A reclaim that has removed every dead value leaves no tombstone behind for
//! the keys that stay deleted, and a reclaim that did not get that far leaves
//! every one: a deleted key must never come back, whatever stopped the work.

use std::collections::BTreeSet;

use super::*;
use crate::failpoint::{ReclaimFailpoint, arm_reclaim_at, disarm_reclaim_at, file_key};
use tempfile::TempDir;

const SEGMENT: u64 = 4096;
const KEYS: u64 = 240;

fn key(i: u64) -> Vec<u8> {
    format!("k{i:05}").into_bytes()
}

fn kept(i: u64) -> bool {
    i % 4 == 0
}

/// Every key written, then every key but each fourth deleted: values spread
/// over several segments, their tombstones after them.
async fn deleted_thrice_in_four(dir: &Path) -> VLog {
    let v = VLog::open_with_max_segment(dir, SEGMENT).await.unwrap();
    for i in 0..KEYS {
        v.set(
            &key(i),
            format!("value-{i:05}").as_bytes(),
            Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    for i in (0..KEYS).filter(|i| !kept(*i)) {
        assert!(v.del(&key(i), Durability::Relaxed).await.unwrap());
    }
    v.flush().await.unwrap();
    assert!(v.inner.read_segments.borrow().len() > 6);
    v
}

fn tombstone_bytes(v: &VLog) -> u64 {
    v.inner
        .read_segments
        .borrow()
        .iter()
        .map(|s| s.tombs.get())
        .sum()
}

/// What a recovery from the log alone makes of the store as it is on disk.
async fn recovered_from_the_log(dir: &Path) -> BTreeSet<Vec<u8>> {
    let _ = std::fs::remove_file(dir.join("index.snapshot"));
    let v = VLog::open_with_max_segment(dir, SEGMENT).await.unwrap();
    assert!(
        v.recovery_cost().full_scan,
        "the fixture needs a scan of the log"
    );
    let mut live = BTreeSet::new();
    for i in 0..KEYS {
        if v.get(&key(i)).await.unwrap().is_some() {
            live.insert(key(i));
        }
    }
    live
}

fn want() -> BTreeSet<Vec<u8>> {
    (0..KEYS).filter(|i| kept(*i)).map(key).collect()
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() && entry.file_name() != "LOCK" {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

#[tokio::test]
async fn a_reclaim_leaves_no_tombstone_for_keys_whose_values_are_gone() {
    let dir = TempDir::new().unwrap();
    let v = deleted_thrice_in_four(dir.path()).await;
    assert!(tombstone_bytes(&v) > 0, "the fixture holds tombstones");
    v.reclaim_all_dead().await.unwrap();
    assert_eq!(
        tombstone_bytes(&v),
        0,
        "every value they buried is gone, and the tombstones are still counted"
    );
    assert_eq!(v.len(), want().len());
    drop(v);
    assert_eq!(
        recovered_from_the_log(dir.path()).await,
        want(),
        "a deleted key came back, or a kept one went"
    );
}

#[tokio::test]
async fn a_reclaim_that_failed_before_the_values_were_gone_keeps_every_tombstone() {
    let dir = TempDir::new().unwrap();
    let v = deleted_thrice_in_four(dir.path()).await;
    let before = tombstone_bytes(&v);
    // The first segment holding a dead value is the one whose removal fails:
    // its values stay on disk, and every tombstone that buries one must too.
    let first = v.inner.read_segments.borrow().first().unwrap().id;
    let key_of_first = {
        let segs = v.inner.read_segments.borrow();
        file_key(&segment_at(&segs, first).unwrap().file)
    };
    arm_reclaim_at(ReclaimFailpoint::SourceUnlink, key_of_first);
    let failed = v.reclaim_all_dead().await;
    disarm_reclaim_at(ReclaimFailpoint::SourceUnlink, key_of_first);
    assert!(failed.is_err(), "the fixture needs the removal to fail");
    assert_eq!(
        tombstone_bytes(&v),
        before,
        "a tombstone went while a value it buries is still on disk"
    );
    // The process dies here: what is on disk is what a restart finds.
    let copy = TempDir::new().unwrap();
    v.flush().await.unwrap();
    copy_dir(dir.path(), copy.path());
    assert_eq!(
        recovered_from_the_log(copy.path()).await,
        want(),
        "a deleted key came back after a reclaim that stopped part way"
    );
}

#[tokio::test]
async fn a_reclaim_that_failed_while_dropping_tombstones_leaves_the_keys_deleted() {
    let dir = TempDir::new().unwrap();
    let v = deleted_thrice_in_four(dir.path()).await;
    // A first reclaim removes every dead value and, with it, every tombstone
    // it can: what is armed afterwards fails the removal of whichever
    // segment the tombstones are still in.
    let sealed: Vec<u16> = v
        .inner
        .read_segments
        .borrow()
        .iter()
        .map(|s| s.id)
        .collect();
    let keys: Vec<_> = {
        let segs = v.inner.read_segments.borrow();
        sealed
            .iter()
            .map(|id| file_key(&segment_at(&segs, *id).unwrap().file))
            .collect()
    };
    // Every segment's removal fails once the values are gone: the drop of
    // the tombstones is the only work left to refuse.
    for k in &keys {
        arm_reclaim_at(ReclaimFailpoint::SourceRemovalSync, *k);
    }
    let _ = v.reclaim_all_dead().await;
    for k in &keys {
        disarm_reclaim_at(ReclaimFailpoint::SourceRemovalSync, *k);
    }
    let copy = TempDir::new().unwrap();
    v.flush().await.unwrap();
    copy_dir(dir.path(), copy.path());
    assert_eq!(
        recovered_from_the_log(copy.path()).await,
        want(),
        "a deleted key came back after a reclaim that failed on a removal"
    );
}

#[tokio::test]
async fn a_key_written_again_after_its_delete_survives_the_drop_of_its_tombstone() {
    let dir = TempDir::new().unwrap();
    let v = deleted_thrice_in_four(dir.path()).await;
    // Deleted, then written again: its tombstone is older than its value.
    v.set(&key(1), b"again", Durability::Relaxed).await.unwrap();
    v.flush().await.unwrap();
    v.reclaim_all_dead().await.unwrap();
    assert_eq!(tombstone_bytes(&v), 0);
    drop(v);
    let mut expected = want();
    expected.insert(key(1));
    assert_eq!(recovered_from_the_log(dir.path()).await, expected);
}

#[tokio::test]
async fn the_share_of_tombstones_is_what_a_reclaim_brings_to_nothing() {
    let dir = TempDir::new().unwrap();
    let v = deleted_thrice_in_four(dir.path()).await;
    let (tombs, used) = v.tombstone_bytes();
    assert!(tombs > 0 && used > tombs, "{tombs} of {used}");
    assert!(
        tombs * 4 > used,
        "three keys in four deleted: a quarter of the log at least is tombstones ({tombs} of {used})"
    );
    v.reclaim_all_dead().await.unwrap();
    assert_eq!(v.tombstone_bytes().0, 0);
}

#[test]
fn a_sweep_drops_what_was_stamped_before_the_reclaim_and_keeps_what_came_after() {
    let mut tally = ReclaimTally::reclaim();
    tally.sweep_before = Some(100);
    assert!(
        !tally.carries_tombstone(false, b"gone", 99, 1, 0),
        "a tombstone older than the reclaim, for a key still deleted, buries nothing"
    );
    assert!(
        tally.carries_tombstone(false, b"gone", 100, 1, 0),
        "stamped at the reclaim's start: its value may be in a segment never read"
    );
    assert!(
        tally.carries_tombstone(false, b"gone", 5_000, 9, 0),
        "a delete made while the reclaim ran keeps its tombstone"
    );
    assert!(
        !tally.carries_tombstone(true, b"back", 5_000, 9, 0),
        "a key that came back needs no tombstone, whenever it was stamped"
    );
}

#[test]
fn outside_a_sweep_the_newest_tombstone_of_a_deleted_key_is_still_carried() {
    let mut tally = ReclaimTally::reclaim();
    tally.note_tombstone(b"gone", 10, 1, 0);
    tally.note_tombstone(b"gone", 20, 2, 0);
    assert!(tally.carries_tombstone(false, b"gone", 20, 2, 0));
    assert!(!tally.carries_tombstone(false, b"gone", 10, 1, 0));
}

#[tokio::test]
async fn a_key_deleted_while_a_reclaim_runs_stays_deleted() {
    let dir = TempDir::new().unwrap();
    let v = deleted_thrice_in_four(dir.path()).await;
    // The first half has run; a kept key is deleted before the second does:
    // its value is on disk and its tombstone is newer than the reclaim.
    let (mut tally, started_at) = v.reclaim_rewrite().await.unwrap();
    // The values the rewrite kept are in a segment of their own, so that the
    // delete's tombstone lands in another: a sweep that took the tombstone
    // without the value leaves the value to come back.
    v.maybe_rotate(SEGMENT).await.unwrap();
    assert!(v.del(&key(0), Durability::Relaxed).await.unwrap());
    v.reclaim_sweep(&mut tally, started_at).await.unwrap();
    v.flush().await.unwrap();
    let copy = TempDir::new().unwrap();
    copy_dir(dir.path(), copy.path());
    let mut expected = want();
    expected.remove(&key(0));
    assert_eq!(
        recovered_from_the_log(copy.path()).await,
        expected,
        "the delete made during the reclaim was swept with the rest"
    );
}
