// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Dense dimensions are persisted and also drive open-path allocations.
//! Both the API input and the on-disk header therefore need the same ceiling.

use std::io::{ErrorKind, Write};

use skeg_vector::{DiskVamanaIndex, MAX_VECTOR_DIM, QuantKind, VamanaConfig, VamanaIndex};

#[test]
fn the_engine_ceiling_itself_remains_usable() {
    let tmp = tempfile::TempDir::new().unwrap();
    let index =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), MAX_VECTOR_DIM, 64, QuantKind::Int8)
            .unwrap();
    assert_eq!(index.dim(), MAX_VECTOR_DIM);
}

#[test]
fn create_refuses_a_dimension_above_the_engine_ceiling_before_writing() {
    let tmp = tempfile::TempDir::new().unwrap();
    let index = tmp.path().join("index");
    let err =
        DiskVamanaIndex::create_empty_with_tier(&index, MAX_VECTOR_DIM + 1, 64, QuantKind::Int8)
            .err()
            .expect("an unbounded dimension controls open-path allocations");

    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
    assert!(err.to_string().contains("65536"), "{err}");
    assert!(
        !index.exists() || index.read_dir().unwrap().next().is_none(),
        "a rejected create left files behind"
    );
}

#[test]
fn open_refuses_an_oversized_persisted_dimension_before_allocating_for_it() {
    let tmp = tempfile::TempDir::new().unwrap();
    let index = tmp.path().join("index");
    let created = DiskVamanaIndex::create_empty_with_tier(&index, 8, 64, QuantKind::Int8).unwrap();
    drop(created);

    let oversized = u32::try_from(MAX_VECTOR_DIM + 1).unwrap().to_le_bytes();
    for file in ["graph.vmn", "vectors.bin"] {
        let path = index.join("g0").join(file);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[12..16].copy_from_slice(&oversized);
        let mut out = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        out.write_all(&bytes).unwrap();
        out.sync_all().unwrap();
    }

    let err = DiskVamanaIndex::open_with_tier_full(&index, QuantKind::Int8, false, false)
        .err()
        .expect("a persisted dimension must not choose an allocation size without a bound");
    assert_eq!(err.kind(), ErrorKind::InvalidData, "{err}");
    assert!(err.to_string().contains("65536"), "{err}");
}

#[test]
fn offline_build_refuses_the_same_oversized_dimension() {
    let dim = MAX_VECTOR_DIM + 1;
    let err = VamanaIndex::try_build(vec![0.0; dim], vec![7], dim, &VamanaConfig::default())
        .err()
        .expect("the offline builder must share the engine's dimension ceiling");
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
    assert!(err.to_string().contains("65536"), "{err}");
}

#[test]
fn quiver_checks_the_dimension_before_touching_the_dataset() {
    let panic = match std::panic::catch_unwind(|| {
        VamanaIndex::build_quiver_tq1(
            Vec::new(),
            vec![7],
            MAX_VECTOR_DIM + 8,
            &VamanaConfig::default(),
        )
    }) {
        Ok(_) => panic!("an oversized QuIVer build must refuse before reading its rows"),
        Err(panic) => panic,
    };
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("non-string panic");
    assert!(message.contains("65536"), "wrong first failure: {message}");
}
