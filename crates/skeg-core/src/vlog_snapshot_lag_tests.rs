// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! [`VLog::snapshot_lag`]: how far the snapshot on disk is behind the index,
//! one for every write or delete since, and whether anything moved between
//! two looks.

use super::*;

async fn put(v: &VLog, key: &str) {
    v.set(key.as_bytes(), b"value", Durability::Relaxed)
        .await
        .unwrap();
}

#[tokio::test]
async fn the_lag_counts_every_change_since_the_snapshot() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    let empty = v.snapshot_lag();
    for i in 0..5 {
        put(&v, &format!("k{i}")).await;
    }
    assert_eq!(
        v.snapshot_lag().changes,
        empty.changes + 5,
        "with no snapshot yet, every write is behind"
    );

    v.write_snapshot().await.unwrap();
    assert_eq!(v.snapshot_lag().changes, 0, "a snapshot covers them all");

    put(&v, "k0").await;
    put(&v, "new").await;
    v.del(b"k1", Durability::Relaxed).await.unwrap();
    assert_eq!(
        v.snapshot_lag().changes,
        3,
        "an overwrite, a new key and a delete are one change each"
    );
}

#[tokio::test]
async fn the_state_moves_with_a_write_and_only_with_one() {
    let dir = tempfile::TempDir::new().unwrap();
    let v = VLog::open(dir.path()).await.unwrap();
    put(&v, "a").await;
    let before = v.snapshot_lag().state;
    assert_eq!(v.get(b"a").await.unwrap().as_deref(), Some(&b"value"[..]));
    v.write_snapshot().await.unwrap();
    assert_eq!(
        v.snapshot_lag().state,
        before,
        "a read and a snapshot change nothing a snapshot describes"
    );
    put(&v, "b").await;
    assert_ne!(v.snapshot_lag().state, before);
}
