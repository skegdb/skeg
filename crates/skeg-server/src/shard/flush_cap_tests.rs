// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A flush takes at most a bounded share of the delta. A load faster than
//! the sweep leaves a large delta; one flush of all of it would build a
//! graph as large as a fold's, beside it, for rows the fold also takes.

use std::sync::Arc;

use skeg_vector::QuantKind;

use super::maintenance::{LsmState, Rung};
use super::{
    FLUSH_BYTES, FLUSH_ROWS, VectorBackend, VectorEntry, Vindex, flush_rows_cap, index_lock,
};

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

#[test]
fn the_cap_is_a_byte_budget_never_below_one_flush() {
    assert_eq!(flush_rows_cap(1), FLUSH_BYTES / 4);
    assert_eq!(flush_rows_cap(FLUSH_BYTES), FLUSH_ROWS);
    assert_eq!(flush_rows_cap(0), FLUSH_BYTES / 4);
    let dim = FLUSH_BYTES / (4 * FLUSH_ROWS) / 2;
    assert_eq!(flush_rows_cap(dim), FLUSH_BYTES / (4 * dim));
    assert!(flush_rows_cap(dim) > FLUSH_ROWS);
}

/// A delta of three caps and a little more: the sweep's flush takes one cap,
/// the rest stays in the delta for the next.
#[tokio::test]
async fn a_sweep_flush_takes_at_most_the_cap() {
    let cap = flush_rows_cap(DIM);
    let rows = 3 * cap as u64 + 100;
    let (dir, arc) = index(rows);
    let vdir = dir.path().join("vindex-c");
    let tick =
        super::maintenance::maintenance_tick_waiting(&arc, &vdir, 0, false, FLUSH_ROWS).await;
    assert_eq!(tick, Some(Rung::Flush));
    assert_eq!(delta_and_runs(&arc).await, (rows as usize - cap, 1));
}

/// At the cap exactly, one flush takes the whole delta.
#[tokio::test]
async fn a_delta_of_one_cap_is_flushed_whole() {
    let cap = flush_rows_cap(DIM);
    let (dir, arc) = index(cap as u64);
    let vdir = dir.path().join("vindex-c");
    let tick =
        super::maintenance::maintenance_tick_waiting(&arc, &vdir, 0, false, FLUSH_ROWS).await;
    assert_eq!(tick, Some(Rung::Flush));
    assert_eq!(delta_and_runs(&arc).await, (0, 1));
}
