// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Certification belongs to the current base and survives later flushes.
#![cfg(all(unix, feature = "failpoints"))]

use skeg_vector::failpoint::{self, WriteFailpoint};
use skeg_vector::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

struct FaultGuard;

impl Drop for FaultGuard {
    fn drop(&mut self) {
        failpoint::disarm_all();
    }
}

fn fixture(dir: &std::path::Path) -> DiskVamanaIndex {
    let ids: Vec<u64> = (0..32).collect();
    let vectors = ids
        .iter()
        .flat_map(|id| (0..8).map(move |j| ((*id * 8 + j) % 97) as f32 / 97.0 + 0.01))
        .collect();
    VamanaIndex::build(vectors, ids, 8, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    let mut index = DiskVamanaIndex::open(dir).unwrap();
    index.set_auto_flush(false);
    index
}

fn a_successful_flush_discharges_the_base_debt(inline: bool) {
    let _faults = FaultGuard;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("index");
    let mut index = fixture(&dir);
    index.insert(1000, &[0.25; 8]).unwrap();
    let built = if inline {
        None
    } else {
        Some(
            index
                .consolidate_begin()
                .unwrap()
                .unwrap()
                .build(&dir)
                .unwrap(),
        )
    };
    failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
    let outcome = if inline {
        index.consolidate()
    } else {
        index.consolidate_finish(built.unwrap())
    };
    failpoint::disarm_all();
    assert!(failpoint::fired(WriteFailpoint::BaseCurrentDirSync));
    assert!(outcome.unwrap().cleanup_error().is_some());

    // A flush, not another base installation, pays the certification debt.
    index.insert(2000, &[0.5; 8]).unwrap();
    let flushed = index.flush_begin().unwrap().unwrap().build(&dir).unwrap();
    index.flush_finish(flushed).unwrap().expect_clean();

    // No new CURRENT has been installed. A later flush must not ask again
    // to certify this base. This distinguishes clearing the debt from
    // merely doing a successful sync and leaving the flag set.
    index.insert(3000, &[0.75; 8]).unwrap();
    let flushed = index.flush_begin().unwrap().unwrap().build(&dir).unwrap();
    failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
    let outcome = index.flush_finish(flushed);
    failpoint::disarm_all();
    assert!(
        outcome.is_ok(),
        "a certified base blocked a later flush: {outcome:?}"
    );
    assert!(!failpoint::fired(WriteFailpoint::BaseCurrentDirSync));
    outcome.unwrap().expect_clean();
    assert_eq!(index.len(), 35);
    drop(index);
    let reopened = DiskVamanaIndex::open(&dir).unwrap();
    assert_eq!(reopened.len(), 35);
    for (id, value) in [(1000, 0.25), (2000, 0.5), (3000, 0.75)] {
        assert_eq!(reopened.get(id).unwrap(), Some(vec![value; 8]));
    }
}

#[test]
fn a_flush_certifies_the_base_once_after_a_background_fold() {
    a_successful_flush_discharges_the_base_debt(false);
}

#[test]
fn a_flush_certifies_the_base_once_after_an_inline_fold() {
    a_successful_flush_discharges_the_base_debt(true);
}
