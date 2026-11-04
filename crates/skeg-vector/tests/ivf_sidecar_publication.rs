// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Public-API regression checks for IVF sidecar publication and migration.
use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex};
use std::path::Path;

fn fixture(path: &Path) -> DiskVamanaIndex {
    let vectors = (0..64 * 8).map(|i| (i % 97) as f32 / 97.0).collect();
    VamanaIndex::build(vectors, (0..64).collect(), 8, &VamanaConfig::default())
        .save(path)
        .unwrap();
    DiskVamanaIndex::open(path).unwrap()
}

#[test]
fn legacy_sidecar_cleanup_failure_is_not_a_clean_base_commit() {
    let tmp = tempfile::tempdir().unwrap();
    let mut index = fixture(tmp.path());
    // Portable removal failure, without permission assumptions or global hooks.
    std::fs::create_dir(tmp.path().join("ivf.bin")).unwrap();
    index.insert(1_000, &[0.25; 8]).unwrap();
    let outcome = index.consolidate().unwrap();
    assert!(
        tmp.path().join("CURRENT").exists(),
        "base was not published"
    );
    assert!(
        tmp.path().join("ivf.bin").exists(),
        "failure fixture did not persist"
    );
    assert!(
        outcome.cleanup_error().is_some(),
        "base committed but obsolete sidecar removal failed: must report committed cleanup failure"
    );
}

#[test]
fn a_legacy_base_is_given_an_identity_before_its_router_reopens() {
    let tmp = tempfile::tempdir().unwrap();
    drop(fixture(tmp.path()));
    std::fs::remove_file(tmp.path().join("base.id")).unwrap();
    let mut index = DiskVamanaIndex::open(tmp.path()).unwrap();
    index.build_ivf(4, 2).unwrap().expect_clean();
    let id = std::fs::read(tmp.path().join("base.id")).unwrap();
    assert_eq!(id.len(), 16);
    let bytes = std::fs::read(tmp.path().join("ivf.bin")).unwrap();
    assert_eq!(&bytes[8..24], id.as_slice());
    drop(index);
    let reopened = DiskVamanaIndex::open(tmp.path()).unwrap();
    assert_eq!(format!("{:?}", reopened.ivf_sidecar_verdict()), "Adopted");
}

#[test]
fn a_malformed_base_identity_is_not_silently_replaced() {
    let tmp = tempfile::tempdir().unwrap();
    let mut index = fixture(tmp.path());
    std::fs::write(tmp.path().join("base.id"), b"bad").unwrap();
    let outcome = index.build_ivf(4, 2).unwrap();
    assert!(outcome.cleanup_error().is_some());
    assert_eq!(std::fs::read(tmp.path().join("base.id")).unwrap(), b"bad");
    assert!(!tmp.path().join("ivf.bin").exists());
}
