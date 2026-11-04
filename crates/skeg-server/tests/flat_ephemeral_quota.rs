// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! An ephemeral index is not a way out of the tenant's limits.
//!
//! "Ephemeral" describes what survives a restart, and nothing else. The rows
//! are as real as any other while the process runs: they occupy memory, their
//! payload blobs occupy disk, and both belong to the tenant that wrote them.
//! A quota that skipped them would be a hole with an obvious shape - write to
//! a flat index, pay nothing - and the shape of the defects this release has
//! already produced twice, where a check asked what KIND of index it was
//! looking at instead of what it was doing.
//!
//! So each test below pairs the ephemeral index with a durable one under the
//! same limit and asserts they are treated alike, rather than asserting a
//! number the ephemeral path could reach on its own by accident.

use bytes::Bytes;
use skeg_server::shard::{Persistence, ShardSet};
use skeg_vector::QuantKind;

const DIM: usize = 4;
const TENANT: u128 = 0x2a;

fn vec_at(i: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[(i as usize) % DIM] = 1.0 + (i as f32);
    v
}

async fn open(dir: &std::path::Path) -> ShardSet {
    ShardSet::open_mode_with_workers(dir, 1, false, QuantKind::Int8, 1).unwrap()
}

async fn ephemeral(shards: &ShardSet, name: &str) {
    shards
        .vindex_create_with_persistence(name, DIM as u32, 0, 0, Persistence::Ephemeral)
        .await
        .expect("create ephemeral");
}

async fn durable(shards: &ShardSet, name: &str) {
    shards
        .vindex_create_with_persistence(name, DIM as u32, 1, 1, Persistence::Durable)
        .await
        .expect("create durable");
}

/// Rows in an ephemeral index count against `max_vectors` exactly as durable
/// ones do, and the ceiling is the tenant's - not the index's.
#[tokio::test]
async fn ephemeral_rows_are_charged_to_the_tenant_like_durable_ones() {
    let dir = tempfile::tempdir().unwrap();
    let shards = open(dir.path()).await;
    ephemeral(&shards, "cache").await;
    durable(&shards, "kept").await;

    for id in 0..3u64 {
        shards
            .vset("cache", id, vec_at(id), TENANT, Some(6), None)
            .await
            .expect("under the ceiling");
    }
    assert_eq!(
        shards.tenant_vector_count(TENANT),
        3,
        "rows in an ephemeral index were not charged to the tenant"
    );

    // The durable index shares the tenant's ceiling with the ephemeral one:
    // three more rows reach it, the seventh is refused. If the ephemeral
    // rows had been free, this would still be admitting them.
    for id in 0..3u64 {
        shards
            .vset("kept", id, vec_at(id), TENANT, Some(6), None)
            .await
            .expect("still under the ceiling");
    }
    let refused = shards
        .vset("kept", 99, vec_at(99), TENANT, Some(6), None)
        .await;
    assert!(
        refused.is_err(),
        "the ceiling counted only the durable rows: {refused:?}"
    );
    // And the refusal is not about which index was written to.
    let refused = shards
        .vset("cache", 99, vec_at(99), TENANT, Some(6), None)
        .await;
    assert!(
        refused.is_err(),
        "an ephemeral index admitted a write over the tenant's ceiling: {refused:?}"
    );
}

/// Dropping an ephemeral index returns its rows to the tenant, the way
/// dropping a durable one does. A charge with no matching credit would be a
/// ratchet: create, fill, drop, repeat, until a tenant that holds nothing is
/// refused everything.
#[tokio::test]
async fn dropping_an_ephemeral_index_credits_the_tenant_back() {
    let dir = tempfile::tempdir().unwrap();
    let shards = open(dir.path()).await;
    ephemeral(&shards, "cache").await;
    for id in 0..4u64 {
        shards
            .vset("cache", id, vec_at(id), TENANT, Some(4), None)
            .await
            .expect("under the ceiling");
    }
    assert_eq!(shards.tenant_vector_count(TENANT), 4);

    shards.vindex_drop("cache", TENANT).await.expect("drop");
    assert_eq!(
        shards.tenant_vector_count(TENANT),
        0,
        "a dropped ephemeral index kept the tenant's quota charged"
    );
    // Proof the credit is usable, not just a number: the same ceiling admits
    // a fresh set of rows.
    ephemeral(&shards, "cache").await;
    for id in 0..4u64 {
        shards
            .vset("cache", id, vec_at(id), TENANT, Some(4), None)
            .await
            .expect("the credited quota is spendable again");
    }
}

/// The payload blobs of an ephemeral index are ordinary KV keys on disk, so
/// they are charged against the tenant's disk limit. The index living in RAM
/// says nothing about where its payloads live.
#[tokio::test]
async fn ephemeral_payload_blobs_are_charged_against_the_disk_limit() {
    let dir = tempfile::tempdir().unwrap();
    let shards = open(dir.path()).await;
    ephemeral(&shards, "cache").await;

    let blob = Bytes::from(vec![b'x'; 4096]);
    let mut admitted = 0u64;
    let mut refusal = None;
    for id in 0..64u64 {
        match shards
            .vset_with_disk_limit(
                "cache",
                id,
                vec_at(id),
                TENANT,
                None,
                Some(32 * 1024),
                Some(blob.clone()),
            )
            .await
        {
            Ok(()) => admitted += 1,
            Err(e) => {
                refusal = Some(e);
                break;
            }
        }
    }
    let refusal = refusal.expect("a 32 KiB limit must stop 64 blobs of 4 KiB");
    assert!(
        admitted > 0,
        "the limit refused every write, so the test proves nothing about charging"
    );
    assert!(
        format!("{refusal}").contains("disk"),
        "the refusal must name the limit it hit, got: {refusal}"
    );
    // The blobs are on disk under the tenant's name, which is what the limit
    // was counting.
    assert!(
        shards.payload_blobs_held(TENANT, "cache").await.unwrap() > 0,
        "an ephemeral index staged no blobs, so the charge above was not its"
    );
}
