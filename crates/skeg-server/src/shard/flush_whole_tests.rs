// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A flush takes the whole delta. One that took a share would leave the rest
//! for its finish to copy into the rewritten WAL, under the index's lock,
//! once per flush.

use std::sync::Arc;

use skeg_vector::QuantKind;

use super::maintenance::{LsmState, Rung};
use super::{FLUSH_ROWS, VectorBackend, VectorEntry, Vindex, index_lock};

const DIM: usize = 256;

fn index(rows: u64) -> (tempfile::TempDir, VectorEntry) {
    let dir = tempfile::TempDir::new().unwrap();
    let vdir = dir.path().join("vindex-c");
    let mut idx = skeg_vector::DiskVamanaIndex::create_empty_with_tier(
        &vdir,
        DIM,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    idx.set_auto_flush(false);
    for id in 0..rows {
        let x = id as f32;
        let v: Vec<f32> = (0..DIM).map(|d| (x * 0.37 + d as f32).sin()).collect();
        idx.insert(id, &v).unwrap();
    }
    let arc = Arc::new(index_lock::IndexLock::new(
        "c",
        Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
    ));
    (dir, arc)
}

async fn delta_and_runs(arc: &VectorEntry) -> (usize, usize) {
    arc.with_read(|i| {
        (
            i.backend.delta_len(),
            LsmState::of(&i.backend, 0, false).runs,
        )
    })
    .await
}

/// A delta far past one flush's rows, as a load faster than the sweep
/// leaves: the sweep's flush takes all of it, so its finish rewrites the
/// WAL with only what was written during the build.
#[tokio::test]
async fn a_sweep_flush_takes_the_whole_delta() {
    let rows = 8 * FLUSH_ROWS as u64 + 100;
    let (dir, arc) = index(rows);
    let vdir = dir.path().join("vindex-c");
    let tick =
        super::maintenance::maintenance_tick_waiting(&arc, &vdir, 0, false, FLUSH_ROWS).await;
    assert_eq!(tick, Some(Rung::Flush));
    assert_eq!(delta_and_runs(&arc).await, (0, 1));
}
