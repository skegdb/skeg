// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Connect the layer precedence contract to versioned writes and WAL replay.
#![cfg(unix)]

use skeg_vector::{DiskVamanaIndex, VectorVersion};

fn assert_current(index: &DiskVamanaIndex, vector: &[f32]) {
    assert_eq!(index.get(7).unwrap().as_deref(), Some(vector));
    let (hits, _) = index
        .search_filtered_hybrid_stats(vector, &[7], 1, 8)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 7);
    assert!((hits[0].1 - 1.0).abs() < 1e-5, "stale vector: {hits:?}");
}

#[test]
fn filtered_reads_preserve_version_and_equal_version_order_across_flush_and_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let mut index = DiskVamanaIndex::create_empty(temp.path(), 4, 32).unwrap();
    index.set_auto_flush(false);
    let old = [1.0, 0.0, 0.0, 0.0];
    let staged = [0.0, 1.0, 0.0, 0.0];
    let current = [0.0, 0.0, 1.0, 0.0];
    index
        .insert_versioned(7, &old, VectorVersion::new(10))
        .unwrap();
    index.consolidate().unwrap().expect_clean();
    index
        .insert_versioned(7, &staged, VectorVersion::new(20))
        .unwrap();
    let job = index.flush_begin().unwrap().unwrap();
    index
        .insert_versioned(7, &old, VectorVersion::new(19))
        .unwrap();
    assert!(!index.delete_versioned(7, VectorVersion::new(19)).unwrap());
    assert_current(&index, &staged);
    // Equal versions are legal: the latest write must win even though a
    // highest-version assertion alone cannot distinguish the two copies.
    index
        .insert_versioned(7, &current, VectorVersion::new(20))
        .unwrap();
    assert_current(&index, &current);
    index
        .flush_finish(job.build(temp.path()).unwrap())
        .unwrap()
        .expect_clean();
    assert_current(&index, &current);
    drop(index);
    let mut index = DiskVamanaIndex::open(temp.path()).unwrap();
    assert_current(&index, &current);
    index.delete_versioned(7, VectorVersion::new(21)).unwrap();
    index
        .insert_versioned(7, &old, VectorVersion::new(20))
        .unwrap();
    drop(index);
    let index = DiskVamanaIndex::open(temp.path()).unwrap();
    assert!(index.get(7).unwrap().is_none());
    assert!(
        index
            .search_filtered_hybrid_stats(&old, &[7], 1, 8)
            .unwrap()
            .0
            .is_empty()
    );
}
