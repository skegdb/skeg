// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Payloads that are read together must answer like payloads read one by one.
//!
//! The reads a WITHPAYLOAD search issues are independent, so they overlap;
//! what must not overlap is the meaning. Three things are checked here that a
//! sequential loop got for free: the answer stays in the order of the hits
//! however the reads finish, a blob larger than the whole byte budget is still
//! read, and a search abandoned part-way gives back everything it was holding
//! - which the next search proves by not hanging.

use std::time::Duration;

use bytes::Bytes;
use skeg_server::failpoint::{
    SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
};
use skeg_server::shard::ShardSet;
use skeg_vector::QuantKind;

/// Generous against every deadline under test: a slow machine must not be
/// mistaken for a wedged budget.
const BOUND: Duration = Duration::from_secs(5);

/// Bigger than the shard's whole hot-key cache, which has two consequences
/// this file needs: the value is never cached, so reading it is a read, and
/// it is far past the payload byte budget, so it is admitted alone.
const OVERSIZE: usize = 40 << 20;

fn payload_for(id: u64) -> Bytes {
    // Distinct per id and long enough to be worth reading: the id is written
    // into the first bytes so a misplaced blob is a failed assertion, not a
    // coincidence.
    // Large enough that reading one is not a memory hit: the overlap only
    // engages once a read is slow enough to hide another behind it, so a
    // fixture of tiny blobs would test the sequential path instead.
    let mut blob = vec![0u8; 128 * 1024];
    blob[..8].copy_from_slice(&id.to_le_bytes());
    Bytes::from(blob)
}

async fn store_with(n: u64, oversize: &[u64]) -> (tempfile::TempDir, ShardSet) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    // One shard: the cache is per shard, and a test that has to empty it
    // should empty one of them rather than guess which rows landed where.
    let shards = ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::F32, 1)
        .expect("a one-shard store");
    shards.vindex_create("idx", 4, 0, 0).await.expect("create");
    for id in 0..n {
        let blob = if oversize.contains(&id) {
            let mut big = vec![7u8; OVERSIZE];
            big[..8].copy_from_slice(&id.to_le_bytes());
            Bytes::from(big)
        } else {
            payload_for(id)
        };
        shards
            .vset(
                "idx",
                id,
                vec![id as f32, 1.0, 0.0, 0.0],
                0,
                None,
                Some(blob),
            )
            .await
            .expect("a row with a payload");
    }
    (dir, shards)
}

/// Whatever order the reads finish in, every blob is the one its hit asked
/// for, and the hits are still ordered by score.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_payload_lands_on_its_own_hit() {
    let (_dir, shards) = store_with(200, &[]).await;
    let hits = tokio::time::timeout(
        BOUND,
        shards.vsearch("idx", vec![199.0, 1.0, 0.0, 0.0], 64, 128, 0, true, None),
    )
    .await
    .expect("the search answered")
    .expect("a search over 200 rows");

    assert_eq!(hits.len(), 64);
    for (id, _, blob) in &hits {
        let blob = blob.as_ref().expect("every row has a payload");
        assert_eq!(
            u64::from_le_bytes(blob[..8].try_into().unwrap()),
            *id,
            "a blob was attached to another hit"
        );
    }
    for pair in hits.windows(2) {
        assert!(
            pair[0].1 >= pair[1].1,
            "the answer is not in the order of the hits"
        );
    }
}

/// A blob bigger than the byte budget is read, not refused: the budget bounds
/// what the overlap adds, not what a query may return.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_blob_larger_than_the_budget_still_arrives() {
    let (_dir, shards) = store_with(12, &[11]).await;
    let hits = tokio::time::timeout(
        BOUND,
        shards.vsearch("idx", vec![11.0, 1.0, 0.0, 0.0], 12, 128, 0, true, None),
    )
    .await
    .expect("the search answered")
    .expect("a search over twelve rows");

    let big = hits
        .iter()
        .find(|(id, _, _)| *id == 11)
        .and_then(|(_, _, blob)| blob.as_ref())
        .expect("the oversized row came back");
    assert_eq!(big.len(), OVERSIZE);
    assert_eq!(hits.len(), 12, "the other rows came back too");
}

/// A search dropped while a read is outstanding releases what it held.
///
/// The blob is larger than the cache, so it is read rather than handed over,
/// and forty times the byte budget, so the admission for it is everything the
/// budget has. The read is parked, the search is abandoned there, and the
/// search that follows cannot start a read at all unless that admission came
/// back - so a leak shows up as this test waiting out its bound.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_abandoned_search_does_not_keep_the_budget() {
    let (_dir, shards) = store_with(4, &[3]).await;
    arm_search_gate_at(SearchFailpoint::PayloadReadHolds, "3");
    let searching = tokio::spawn({
        let shards = shards.clone();
        async move {
            shards
                .vsearch("idx", vec![3.0, 1.0, 0.0, 0.0], 4, 64, 0, true, None)
                .await
        }
    });
    wait_search_reached(SearchFailpoint::PayloadReadHolds, "3").await;
    searching.abort();
    let _ = searching.await;
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, "3");

    let hits = tokio::time::timeout(
        BOUND,
        shards.vsearch("idx", vec![3.0, 1.0, 0.0, 0.0], 4, 64, 0, true, None),
    )
    .await
    .expect("the budget is not held by a search that is gone")
    .expect("a search over four rows");
    assert_eq!(hits.len(), 4);
}

/// The blobs belong to the index that was searched. A name reused by a new
/// index answers with its own payloads or with none - never with the ones the
/// previous incarnation wrote.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_incarnation_does_not_answer_with_the_old_ones() {
    let (_dir, shards) = store_with(16, &[]).await;
    shards.vindex_drop("idx", 0).await.expect("drop");
    shards
        .vindex_create("idx", 4, 0, 0)
        .await
        .expect("recreate");
    for id in 0..16u64 {
        shards
            .vset("idx", id, vec![id as f32, 1.0, 0.0, 0.0], 0, None, None)
            .await
            .expect("a row without a payload");
    }
    let hits = tokio::time::timeout(
        BOUND,
        shards.vsearch("idx", vec![15.0, 1.0, 0.0, 0.0], 16, 64, 0, true, None),
    )
    .await
    .expect("the search answered")
    .expect("a search over the new index");

    assert_eq!(hits.len(), 16);
    for (id, _, blob) in &hits {
        assert!(
            blob.is_none(),
            "hit {id} answered with a blob the previous index wrote"
        );
    }
}
