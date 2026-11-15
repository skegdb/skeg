// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `VGET ... WITHPAYLOAD` on the shard set. Reads are parked at
//! `PayloadReadHolds` (before the payload read, keyed by id) or
//! `RowReadBeforeRecheck` (after it, keyed by index).

use bytes::Bytes;
use tempfile::TempDir;

use crate::failpoint::{
    SearchFailpoint, arm_search_gate_at, release_search_gate_at, search_reached_or_ended,
    wait_search_reached,
};
use crate::shard::{ShardError, ShardSet};

const DIM: usize = 8;

fn v(seed: f32) -> Vec<f32> {
    (0..DIM).map(|i| seed + i as f32 / 10.0).collect()
}

async fn open(dir: &TempDir, name: &str) -> ShardSet {
    let shards = ShardSet::open_mode_with_workers(
        dir.path(),
        2,
        false,
        skeg_vector::QuantKind::TurboQuant { bits: 2 },
        1,
    )
    .unwrap();
    shards.vindex_create(name, DIM as u32, 4, 1).await.unwrap();
    shards
}

#[tokio::test]
async fn a_row_reads_back_as_written_in_every_payload_state() {
    let dir = TempDir::new().unwrap();
    let s = open(&dir, "rr-states").await;
    let p = |b: &'static [u8]| Some(Bytes::from_static(b));

    s.vset("rr-states", 1, v(1.0), 0, None, p(b"lang=it"))
        .await
        .unwrap();
    let r = s.vget_with_payload("rr-states", 1).await.unwrap();
    assert_eq!(r.vector.as_deref(), Some(&v(1.0)[..]));
    assert_eq!(r.payload, p(b"lang=it"));
    assert!(r.version > 0);
    assert!(!crate::shard::IndexGeneration::new(r.generation).is_legacy());
    let first = r.version;

    // Without PAYLOAD the old payload is carried to the new version.
    s.vset("rr-states", 1, v(2.0), 0, None, None).await.unwrap();
    let r = s.vget_with_payload("rr-states", 1).await.unwrap();
    assert_eq!(
        (r.vector.as_deref(), r.payload.clone()),
        (Some(&v(2.0)[..]), p(b"lang=it"))
    );
    assert!(r.version > first);

    // An empty payload replaces it: stored, empty, not "none".
    s.vset("rr-states", 1, v(3.0), 0, None, p(b""))
        .await
        .unwrap();
    let r = s.vget_with_payload("rr-states", 1).await.unwrap();
    assert_eq!(r.payload, p(b""));

    // A row never given one has none.
    s.vset("rr-states", 2, v(4.0), 0, None, None).await.unwrap();
    assert_eq!(
        s.vget_with_payload("rr-states", 2).await.unwrap().payload,
        None
    );

    // Absent and deleted: no vector, no payload, the generation still said.
    let generation = r.generation;
    let unknown = s.vget_with_payload("rr-states", 99).await.unwrap();
    assert_eq!(
        (unknown.vector, unknown.payload, unknown.generation),
        (None, None, generation)
    );
    s.vdel("rr-states", 1, 0).await.unwrap();
    let gone = s.vget_with_payload("rr-states", 1).await.unwrap();
    assert_eq!(
        (gone.vector, gone.payload, gone.generation),
        (None, None, generation)
    );
}

#[tokio::test]
async fn a_missing_index_is_refused_as_vget_refuses_it() {
    let dir = TempDir::new().unwrap();
    let s = open(&dir, "rr-present").await;
    let plain = s.vget("rr-absent", 1).await.unwrap_err();
    let whole = s.vget_with_payload("rr-absent", 1).await.unwrap_err();
    assert_eq!(format!("{plain:?}"), format!("{whole:?}"));
}

/// Overwrite and reclaim before the payload read: the new row, never the old
/// vector without its payload.
#[tokio::test]
async fn an_overwrite_and_reclaim_before_the_payload_read_is_never_a_vector_without_its_payload() {
    let dir = TempDir::new().unwrap();
    let name = "rr-reclaim";
    let id = 7_100_001u64;
    let s = std::sync::Arc::new(open(&dir, name).await);
    s.vset(
        name,
        id,
        v(1.0),
        0,
        None,
        Some(Bytes::from_static(b"old=1")),
    )
    .await
    .unwrap();

    let key = id.to_string();
    arm_search_gate_at(SearchFailpoint::PayloadReadHolds, &key);
    let reader = tokio::spawn({
        let s = s.clone();
        async move { s.vget_with_payload(name, id).await }
    });
    wait_search_reached(SearchFailpoint::PayloadReadHolds, &key).await;
    s.vset(
        name,
        id,
        v(2.0),
        0,
        None,
        Some(Bytes::from_static(b"new=2")),
    )
    .await
    .unwrap();
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, &key);

    let r = reader.await.unwrap().unwrap();
    assert_eq!(r.vector.as_deref(), Some(&v(2.0)[..]));
    assert_eq!(r.payload, Some(Bytes::from_static(b"new=2")));
}

/// Overwrite after the payload read: the new row.
#[tokio::test]
async fn an_overwrite_after_the_payload_read_is_answered_with_the_new_row() {
    let dir = TempDir::new().unwrap();
    let name = "rr-after";
    let s = std::sync::Arc::new(open(&dir, name).await);
    s.vset(name, 3, v(1.0), 0, None, Some(Bytes::from_static(b"old=1")))
        .await
        .unwrap();
    let before = s.vget_with_payload(name, 3).await.unwrap().version;

    arm_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
    let reader = tokio::spawn({
        let s = s.clone();
        async move { s.vget_with_payload(name, 3).await }
    });
    wait_search_reached(SearchFailpoint::RowReadBeforeRecheck, name).await;
    s.vset(name, 3, v(2.0), 0, None, Some(Bytes::from_static(b"new=2")))
        .await
        .unwrap();
    release_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);

    let r = reader.await.unwrap().unwrap();
    assert_eq!(r.vector.as_deref(), Some(&v(2.0)[..]));
    assert_eq!(r.payload, Some(Bytes::from_static(b"new=2")));
    assert!(r.version > before);
}

/// Delete after the payload read: no row.
#[tokio::test]
async fn a_delete_after_the_payload_read_is_answered_as_no_row() {
    let dir = TempDir::new().unwrap();
    let name = "rr-delete";
    let s = std::sync::Arc::new(open(&dir, name).await);
    s.vset(name, 4, v(1.0), 0, None, Some(Bytes::from_static(b"old=1")))
        .await
        .unwrap();

    arm_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
    let reader = tokio::spawn({
        let s = s.clone();
        async move { s.vget_with_payload(name, 4).await }
    });
    wait_search_reached(SearchFailpoint::RowReadBeforeRecheck, name).await;
    s.vdel(name, 4, 0).await.unwrap();
    release_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);

    let r = reader.await.unwrap().unwrap();
    assert_eq!((r.vector, r.payload), (None, None));
}

/// DROP and CREATE sent during a whole-row read wait for it: the read answers
/// `NotFound`, then the drop completes, then the create.
#[tokio::test]
async fn a_drop_and_a_create_during_the_read_wait_for_it_in_order() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::failpoint::{PlacementFailpoint, arm_gate_at, release_gate_at, wait_reached};

    let dir = TempDir::new().unwrap();
    let name = "rr-recreate";
    let s = std::sync::Arc::new(open(&dir, name).await);
    s.vset(name, 5, v(1.0), 0, None, Some(Bytes::from_static(b"old=1")))
        .await
        .unwrap();
    let old = s.vget_with_payload(name, 5).await.unwrap();

    let order = std::sync::Arc::new(AtomicUsize::new(0));
    let finished = |order: &std::sync::Arc<AtomicUsize>| order.fetch_add(1, Ordering::SeqCst);

    arm_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
    let reader = tokio::spawn({
        let (s, order) = (s.clone(), order.clone());
        async move {
            let r = s.vget_with_payload(name, 5).await;
            (r, finished(&order))
        }
    });
    wait_search_reached(SearchFailpoint::RowReadBeforeRecheck, name).await;

    arm_gate_at(PlacementFailpoint::DropBeforeRouterState, name);
    let drop = tokio::spawn({
        let (s, order) = (s.clone(), order.clone());
        async move {
            let r = s.vindex_drop(name, 0).await;
            (r, finished(&order))
        }
    });
    wait_reached(PlacementFailpoint::DropBeforeRouterState, name).await;
    let create = tokio::spawn({
        let (s, order) = (s.clone(), order.clone());
        async move {
            let r = s.vindex_create(name, DIM as u32, 4, 1).await;
            (r, finished(&order))
        }
    });

    // The waits, shown on the locks themselves; asserted after the release
    // so a failure leaves nothing parked.
    let read_blocks_drop = s.placement_of(name).try_write().is_err();
    let drop_blocks_create = s.inner.catalog.try_lock().is_err();
    release_gate_at(PlacementFailpoint::DropBeforeRouterState, name);
    release_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
    assert!(
        read_blocks_drop,
        "the read holds the placement shared, so the drop cannot take it exclusively"
    );
    assert!(
        drop_blocks_create,
        "the drop holds the catalogue, so the create cannot start"
    );

    let (read, read_at) = reader.await.unwrap();
    let (dropped, drop_at) = drop.await.unwrap();
    let (created, create_at) = create.await.unwrap();
    assert!(matches!(read, Err(ShardError::NotFound { .. })), "{read:?}");
    dropped.unwrap();
    created.unwrap();
    assert_eq!(
        (read_at, drop_at, create_at),
        (0, 1, 2),
        "read, then drop, then create"
    );

    s.vset(name, 5, v(9.0), 0, None, Some(Bytes::from_static(b"new=9")))
        .await
        .unwrap();
    let fresh = s.vget_with_payload(name, 5).await.unwrap();
    assert_eq!(
        fresh.version, old.version,
        "the same version number names another row"
    );
    assert_ne!(
        fresh.generation, old.generation,
        "only the incarnation tells them apart"
    );
    assert_eq!(fresh.payload, Some(Bytes::from_static(b"new=9")));
}

/// A row that changes on every attempt: `RowKeptChanging` after three.
#[tokio::test]
async fn a_row_that_keeps_moving_is_busy_after_three_attempts() {
    let dir = TempDir::new().unwrap();
    let name = "rr-busy";
    let id = 7_100_002u64;
    let key = id.to_string();
    let s = std::sync::Arc::new(open(&dir, name).await);
    s.vset(name, id, v(0.0), 0, None, Some(Bytes::from_static(b"n=0")))
        .await
        .unwrap();

    arm_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
    let mut reader = tokio::spawn({
        let s = s.clone();
        async move { s.vget_with_payload(name, id).await }
    });
    for attempt in 1..=3u8 {
        search_reached_or_ended(SearchFailpoint::RowReadBeforeRecheck, name, &mut reader)
            .await
            .unwrap();
        if attempt < 3 {
            arm_search_gate_at(SearchFailpoint::PayloadReadHolds, &key);
        }
        let blob = Bytes::from(format!("n={attempt}"));
        s.vset(name, id, v(f32::from(attempt)), 0, None, Some(blob))
            .await
            .unwrap();
        release_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
        if attempt < 3 {
            search_reached_or_ended(SearchFailpoint::PayloadReadHolds, &key, &mut reader)
                .await
                .unwrap();
            arm_search_gate_at(SearchFailpoint::RowReadBeforeRecheck, name);
            release_search_gate_at(SearchFailpoint::PayloadReadHolds, &key);
        }
    }
    let got = reader.await.unwrap();
    assert!(
        matches!(got, Err(ShardError::RowKeptChanging { attempts: 3 })),
        "{got:?}"
    );
}
