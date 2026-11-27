// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! One turn of the background compaction loop: a segment below the live
//! ratio first, then, once a store is mostly tombstones, a reclaim that
//! takes them out, no more often than its interval.
use super::*;
use tempfile::TempDir;

const KEYS: u32 = 240;

async fn mostly_deleted(dir: &TempDir) -> VLog {
    let vlog = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    for i in 0..KEYS {
        vlog.set(
            format!("k{i:05}").as_bytes(),
            format!("value-{i:05}").as_bytes(),
            skeg_core::Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    for i in (0..KEYS).filter(|i| i % 4 != 0) {
        vlog.del(
            format!("k{i:05}").as_bytes(),
            skeg_core::Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    vlog.flush().await.unwrap();
    vlog
}

#[tokio::test]
async fn a_store_that_is_mostly_tombstones_is_reclaimed_by_a_turn() {
    let dir = TempDir::new().unwrap();
    let vlog = mostly_deleted(&dir).await;
    let (before, _) = vlog.tombstone_bytes();
    assert!(before > 0);
    let mut last = None;
    // The values of the deleted keys are dead in their segments, below the
    // live ratio: that is the first thing a turn does, before any reclaim.
    assert!(
        matches!(
            compaction_turn(&vlog, &mut last).await.unwrap(),
            CompactionTurn::Compacted(_)
        ),
        "a segment below the live ratio waited for the reclaim"
    );
    assert!(last.is_none(), "a compaction armed the reclaim's interval");
    let mut turns = 0;
    // A turn compacts one segment below the ratio before it reclaims: the
    // loop gets to the reclaim on its own, within the segments there are.
    let reclaimed = loop {
        turns += 1;
        assert!(turns < 64, "no turn reclaimed a store of tombstones");
        if let CompactionTurn::Reclaimed = compaction_turn(&vlog, &mut last).await.unwrap() {
            break true;
        }
    };
    assert!(reclaimed);
    assert!(last.is_some(), "a reclaim did not arm its interval");
    assert_eq!(vlog.tombstone_bytes().0, 0, "the reclaim left tombstones");
    assert_eq!(vlog.len(), (KEYS / 4) as usize);
}

#[tokio::test]
async fn a_store_with_few_tombstones_is_left_to_the_compactor() {
    let dir = TempDir::new().unwrap();
    let vlog = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
    for i in 0..KEYS {
        vlog.set(
            format!("k{i:05}").as_bytes(),
            b"live",
            skeg_core::Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    vlog.del(b"k00001", skeg_core::Durability::Relaxed)
        .await
        .unwrap();
    // Written over, so that the tombstone's segment is sealed: tombstones are
    // counted in sealed segments only, and the share is what is under test.
    for i in (0..KEYS).filter(|i| *i != 1) {
        vlog.set(
            format!("k{i:05}").as_bytes(),
            b"live-again",
            skeg_core::Durability::Relaxed,
        )
        .await
        .unwrap();
    }
    vlog.flush().await.unwrap();
    let (tombstones, used) = vlog.tombstone_bytes();
    assert!(
        tombstones > 0 && tombstones * 4 < used,
        "the fixture needs a sealed tombstone under a quarter of the log: {tombstones} of {used}"
    );
    let mut last = None;
    // The compactor first: every segment below the live ratio goes, a turn
    // at a time, and what is left is for the reclaim to refuse.
    let mut turns = 0;
    loop {
        turns += 1;
        assert!(turns < 64, "the compactor never ran out of segments");
        match compaction_turn(&vlog, &mut last).await.unwrap() {
            CompactionTurn::Compacted(_) => {}
            CompactionTurn::Idle => break,
            CompactionTurn::Reclaimed => {
                panic!("one tombstone in a log of live values asked for a reclaim")
            }
        }
    }
    assert_eq!(
        compaction_turn(&vlog, &mut last).await.unwrap(),
        CompactionTurn::Idle
    );
}

#[tokio::test]
async fn a_reclaim_is_not_repeated_inside_its_interval() {
    let dir = TempDir::new().unwrap();
    let vlog = mostly_deleted(&dir).await;
    // Reclaimed a moment ago, as far as the loop knows: the store is still
    // mostly tombstones and the turn leaves it be.
    let mut last = Some(std::time::Instant::now() + TOMBSTONE_RECLAIM_INTERVAL);
    for _ in 0..8 {
        assert!(!matches!(
            compaction_turn(&vlog, &mut last).await.unwrap(),
            CompactionTurn::Reclaimed
        ));
    }
    assert!(vlog.tombstone_bytes().0 > 0);
}
