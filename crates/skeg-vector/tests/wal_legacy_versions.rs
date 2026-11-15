// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A delta WAL written before V3 (headerless V1, framed V2) records no
//! version. An index that opened on one keeps appending in that format until
//! the first whole rewrite of its WAL (a flush's compaction or a fold), so
//! versioned writes made in the meantime are replayed as LEGACY: a fold's
//! replay, or a reopen, then drops an overwrite as older than what it
//! replaces, and serves the replaced version. Stores built offline and
//! stores upgraded from 0.7 are the ones that open on such a WAL.
#![cfg(unix)]

use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex, VectorVersion};

const DIM: usize = 8;

fn vec_of(id: u64, version: u64) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((id as usize * 8 + j + version as usize * 13) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

#[test]
#[ignore = "known defect: versions are lost in a V1/V2 WAL until its first rewrite (upgrade path, N-A3)"]
fn an_overwrite_on_a_pre_v3_wal_survives_a_fold_begun_before_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let ids: Vec<u64> = (0..64).collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| vec_of(i, 1)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(&dir)
        .unwrap();
    let mut idx = DiskVamanaIndex::open(&dir).unwrap();
    idx.set_auto_flush(false);
    idx.insert_versioned(1006, &vec_of(1006, 8), VectorVersion::new(8))
        .unwrap();
    let job = idx.consolidate_begin().unwrap().expect("something to fold");
    idx.insert_versioned(1006, &vec_of(1006, 13), VectorVersion::new(13))
        .unwrap();
    let built = job.build(&dir).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    assert_eq!(
        idx.version_of(1006).get(),
        13,
        "the overwrite made during the fold was dropped"
    );
    drop(idx);
    let idx = DiskVamanaIndex::open(&dir).unwrap();
    assert_eq!(
        idx.version_of(1006).get(),
        13,
        "the overwrite was dropped by a reopen"
    );
}
