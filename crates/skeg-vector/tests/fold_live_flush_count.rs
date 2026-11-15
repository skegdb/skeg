// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The live count must include a flush not covered by a background fold.
#![cfg(unix)]

use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

#[test]
fn a_fold_counts_rows_in_a_flush_started_after_its_snapshot() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("index");
    let dim = 8;
    let ids: Vec<u64> = (0..64).collect();
    let vectors: Vec<f32> = ids
        .iter()
        .flat_map(|id| (0..dim).map(move |j| ((*id as usize * 8 + j) % 97) as f32 / 97.0 + 0.01))
        .collect();
    VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default())
        .save(&dir)
        .unwrap();
    let mut index = DiskVamanaIndex::open(&dir).unwrap();
    index.set_auto_flush(false);
    index.insert(1000, &[0.25; 8]).unwrap();
    let fold = index.consolidate_begin().unwrap().unwrap();
    // This id was not present when the fold took its snapshot.
    index.insert(2000, &[0.75; 8]).unwrap();
    let flush = index.flush_begin().unwrap().unwrap();
    let folded = fold.build(&dir).unwrap();
    index.consolidate_finish(folded).unwrap().expect_clean();
    assert_eq!(index.get(2000).unwrap(), Some(vec![0.75; 8]));
    assert_eq!(
        index.live_ids().len(),
        66,
        "fixture: both new ids remain live"
    );
    assert_eq!(index.len(), 66, "live count excludes a surviving flush row");
    let flushed = flush.build(&dir).unwrap();
    index.flush_finish(flushed).unwrap().expect_clean();
    assert_eq!(index.len(), 66, "finishing the flush preserves the count");
    drop(index);
    assert_eq!(DiskVamanaIndex::open(&dir).unwrap().len(), 66);
}

/// The same window in each shape the replay can meet: an overwrite of a base
/// row, a row deleted after the flush began, a flush abandoned after the
/// fold. The count is checked in memory first, then after a reopen.
fn fold_over_a_later_flush(case: &str) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("index");
    let dim = 8;
    let ids: Vec<u64> = (0..64).collect();
    let vectors: Vec<f32> = ids
        .iter()
        .flat_map(|id| (0..dim).map(move |j| ((*id as usize * 8 + j) % 97) as f32 / 97.0 + 0.01))
        .collect();
    VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default())
        .save(&dir)
        .unwrap();
    let mut index = DiskVamanaIndex::open(&dir).unwrap();
    index.set_auto_flush(false);
    index.insert(1000, &[0.25; 8]).unwrap();
    let fold = index.consolidate_begin().unwrap().unwrap();
    let mut live = 65;
    match case {
        "overwrite" => index.insert(3, &[0.5; 8]).unwrap(),
        "delete" | "abandon" => index.insert(2000, &[0.75; 8]).unwrap(),
        _ => unreachable!(),
    }
    if case != "overwrite" {
        live += 1;
    }
    let flush = index.flush_begin().unwrap().unwrap();
    if case == "delete" {
        assert!(index.delete(2000).unwrap());
        live -= 1;
    }
    index
        .consolidate_finish(fold.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    assert_eq!(index.live_ids().len(), live, "{case}: fixture");
    assert_eq!(index.len(), live, "{case}: live count after the fold");
    if case == "abandon" {
        drop(flush);
        index.insert(4000, &[0.9; 8]).unwrap();
        live += 1;
        assert_eq!(
            index.len(),
            live,
            "{case}: live count after the flush was abandoned"
        );
    } else {
        index
            .flush_finish(flush.build(&dir).unwrap())
            .unwrap()
            .expect_clean();
        assert_eq!(
            index.len(),
            live,
            "{case}: live count after the flush finished"
        );
    }
    drop(index);
    assert_eq!(
        DiskVamanaIndex::open(&dir).unwrap().len(),
        live,
        "{case}: live count after a reopen"
    );
}

#[test]
fn a_fold_counts_an_overwrite_in_a_later_flush_once() {
    fold_over_a_later_flush("overwrite");
}

#[test]
fn a_fold_does_not_count_a_row_deleted_from_a_later_flush() {
    fold_over_a_later_flush("delete");
}

#[test]
fn a_fold_counts_rows_of_a_later_flush_that_is_then_abandoned() {
    fold_over_a_later_flush("abandon");
}
