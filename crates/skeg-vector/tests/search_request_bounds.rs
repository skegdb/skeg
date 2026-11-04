// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A result cannot contain more live rows than the index holds. Bound the
//! request to that fact before it participates in capacity arithmetic.

use skeg_vector::{DiskVamanaIndex, FlatIndex, QuantKind, VamanaConfig, VamanaIndex};

#[test]
fn in_memory_vamana_bounds_k_before_sizing_its_search_list() {
    let index = VamanaIndex::build(
        vec![1.0, 0.0, 0.0, 0.0],
        vec![7],
        4,
        &VamanaConfig::default(),
    );
    assert_eq!(index.search(&[1.0, 0.0, 0.0, 0.0], usize::MAX).len(), 1);
}

#[test]
fn flat_bounds_k_before_sizing_its_heap() {
    let mut index = FlatIndex::new(4, QuantKind::F32);
    index.insert(7, &[1.0, 0.0, 0.0, 0.0]);
    assert_eq!(index.search(&[1.0, 0.0, 0.0, 0.0], usize::MAX).len(), 1);
}

#[test]
fn disk_vamana_bounds_k_before_rerank_arithmetic() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut index = DiskVamanaIndex::create_empty(&dir.path().join("index"), 4, 100).unwrap();
    index.insert(7, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(
        index
            .search(&[1.0, 0.0, 0.0, 0.0], usize::MAX)
            .unwrap()
            .len(),
        1
    );
}
