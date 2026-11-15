// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Is the payload read credit genuinely shared across
//! shards, or only apparently so because every earlier test used one shard?
//!
//! `payload_overlap.rs` and `payload_overlap_lifetime.rs` both open a
//! single-shard store, so nothing else proves the credit sums bytes ACROSS
//! shards rather than being duplicated - or, worse, silently scoped - per
//! shard. On a multi-shard store one VSEARCH fans out to every shard holding
//! the vindex concurrently, which is exactly the shape that would expose a
//! per-shard credit.
//!
//! A read is admitted on the process's memory governor before it starts,
//! and a credit the governor cannot give is a refusal, not a wait. With room
//! for one read and not two, whichever shard is admitted first parks holding
//! the credit, and the other's read must be refused before it starts: its
//! gate - after admission in `read_within` - is never reached, and the
//! search is refused whole.

use std::time::Duration;

use bytes::Bytes;
use skeg_server::failpoint::{
    SearchFailpoint, arm_search_gate_at, fired_search_gate_at, release_search_gate_at,
    wait_search_reached,
};
use skeg_server::shard::{ShardSet, shard_for};
use skeg_vector::QuantKind;

const BOUND: Duration = Duration::from_secs(10);
/// Larger than the shard's hot-key cache (32 MiB): a write inserts write-
/// through, so anything smaller would be served straight from the cache -
/// no read, no admission, no gate - and this test would prove nothing.
const OVERSIZE: usize = 40 << 20;

/// What one read of an `OVERSIZE` payload is admitted for: its record and
/// its decode, each at least the value, and its job.
const ONE_READ: u64 = 2 * OVERSIZE as u64 + 512;

#[derive(Debug)]
struct Room(std::sync::atomic::AtomicU64);

impl skeg_server::memory::MemorySource for Room {
    fn headroom(&self) -> skeg_server::memory::Headroom {
        skeg_server::memory::Headroom::Known(self.0.load(std::sync::atomic::Ordering::Relaxed))
    }
}

fn uncached_payload(id: u64) -> Bytes {
    let mut blob = vec![0u8; OVERSIZE];
    blob[..8].copy_from_slice(&id.to_le_bytes());
    Bytes::from(blob)
}

/// The smallest id at or after `from` that hashes to `shard` on an
/// `n_shards`-way store - deterministic, so the test does not depend on
/// where ids happen to land.
fn id_on_shard(from: u64, shard: usize, n_shards: usize) -> u64 {
    (from..)
        .find(|id| shard_for(&id.to_le_bytes(), n_shards) == shard)
        .expect("some id hashes to every shard")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_holding_the_shared_credit_refuses_the_other_shards_read() {
    use std::sync::atomic::Ordering;
    const SHARDS: usize = 2;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let room = std::sync::Arc::new(Room(std::sync::atomic::AtomicU64::new(1 << 40)));
    let governor = std::sync::Arc::new(
        skeg_server::memory::MemoryGovernor::new(room.clone(), None, Some(0)).expect("a governor"),
    );
    let shards = ShardSet::open_mode_full_governed(
        dir.path(),
        SHARDS,
        false,
        QuantKind::F32,
        1,
        false,
        false,
        governor.clone(),
    )
    .expect("a two-shard store");
    shards.vindex_create("v", 4, 0, 0).await.expect("create");

    let on_zero = id_on_shard(0, 0, SHARDS);
    let on_one = id_on_shard(0, 1, SHARDS);
    for id in [on_zero, on_one] {
        shards
            .vset(
                "v",
                id,
                vec![id as f32, 1.0, 0.0, 0.0],
                0,
                None,
                Some(uncached_payload(id)),
            )
            .await
            .expect("a row with an oversized payload");
    }
    // Filler rows on each shard so k=10 has enough live candidates and the
    // two oversized rows are not the only thing either shard returns.
    for shard in 0..SHARDS {
        for at in 0..4u64 {
            let id = id_on_shard(1000 + at * 17, shard, SHARDS);
            shards
                .vset("v", id, vec![id as f32, 1.0, 0.0, 0.0], 0, None, None)
                .await
                .expect("a filler row");
        }
    }
    // Room for one read and the containers of both searches, not for two
    // reads.
    room.0.store(
        governor.reserved_bytes() + ONE_READ + (8 << 20),
        Ordering::Relaxed,
    );

    let zero_key = on_zero.to_string();
    let one_key = on_one.to_string();
    arm_search_gate_at(SearchFailpoint::PayloadReadHolds, &zero_key);
    arm_search_gate_at(SearchFailpoint::PayloadReadHolds, &one_key);
    let searching = tokio::spawn({
        let shards = shards.clone();
        async move {
            shards
                .vsearch(
                    "v",
                    vec![on_zero as f32, 1.0, 0.0, 0.0],
                    10,
                    64,
                    0,
                    true,
                    None,
                )
                .await
                .map(|hits| hits.len())
        }
    });
    // Whichever shard is admitted first parks holding the credit; which one
    // is a race.
    let (first, second) = tokio::select! {
        () = wait_search_reached(SearchFailpoint::PayloadReadHolds, &zero_key) => (&zero_key, &one_key),
        () = wait_search_reached(SearchFailpoint::PayloadReadHolds, &one_key) => (&one_key, &zero_key),
    };
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, first);
    let searched = tokio::time::timeout(BOUND, searching)
        .await
        .expect("the search answered")
        .expect("the task did not panic");
    // The search is over: no read of it is left to start.
    let started = fired_search_gate_at(SearchFailpoint::PayloadReadHolds, second);
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, second);
    assert!(
        !started,
        "row {second} was admitted to read while row {first}'s read held the credit: \
         the credit is not actually shared across shards"
    );
    let refused = searched.expect_err("a search over two reads' worth of credit answered");
    assert!(
        refused.to_string().contains("memory"),
        "refused, but not for memory: {refused}"
    );
}
