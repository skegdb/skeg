//! A6b.5 cross-audit: is the payload read budget genuinely shared across
//! shards, or only apparently so because every earlier test used one shard?
//!
//! `payload_overlap.rs` and `payload_overlap_audit.rs` both open a
//! single-shard store, so nothing so far has ever proven the budget sums
//! bytes ACROSS shards rather than being duplicated - or, worse, silently
//! scoped - per shard. On a multi-shard store one VSEARCH fans out to every
//! shard holding the vindex concurrently, which is exactly the shape that
//! would expose a per-shard budget: admission on shard 1 has to wait behind
//! shard 0's parked read if, and only if, they share one budget.
//!
//! The signal is not timing on the whole search - it is whether shard 1's
//! OWN read gate is reached at all while shard 0's read is parked holding
//! the budget. `read_within`'s gate sits after admission succeeds, so a
//! shard still waiting for budget never reaches it.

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
/// no read, no admission, no gate - and this test would prove nothing. Also
/// larger than the whole process-wide byte budget (1 MiB), so admitting one
/// of these leaves no room for another without waiting.
const OVERSIZE: usize = 40 << 20;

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
async fn a_parked_read_on_one_shard_blocks_admission_on_another() {
    const SHARDS: usize = 2;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let shards = ShardSet::open_mode_with_workers(dir.path(), SHARDS, false, QuantKind::F32, 1)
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
        }
    });
    // Whichever shard is admitted first parks holding the whole byte
    // budget; which one is a race. `read_within` gates AFTER admission
    // succeeds, so the other's gate firing would mean its admission went
    // through independently - only possible if the two shards do not share
    // one budget.
    let (first, second) = tokio::select! {
        () = wait_search_reached(SearchFailpoint::PayloadReadHolds, &zero_key) => (&zero_key, &one_key),
        () = wait_search_reached(SearchFailpoint::PayloadReadHolds, &one_key) => (&one_key, &zero_key),
    };

    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !fired_search_gate_at(SearchFailpoint::PayloadReadHolds, second),
        "row {second} was admitted to read while row {first}'s read held the whole \
         budget: the budget is not actually shared across shards"
    );

    release_search_gate_at(SearchFailpoint::PayloadReadHolds, first);
    // Now that the first read has released its bytes, the other shard's
    // admission can proceed and its gate is reached in turn.
    wait_search_reached(SearchFailpoint::PayloadReadHolds, second).await;
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, second);

    let hits = tokio::time::timeout(BOUND, searching)
        .await
        .expect("the search answered")
        .expect("the task did not panic")
        .expect("a search over both shards");
    assert_eq!(hits.len(), 10);
    for &want in &[on_zero, on_one] {
        let found = hits
            .iter()
            .find(|&&(row_id, _, _)| row_id == want)
            .and_then(|(_, _, b)| b.as_ref())
            .expect("payload present");
        assert_eq!(
            u64::from_le_bytes(found[..8].try_into().unwrap()),
            want,
            "row {want} answered with another row's payload"
        );
    }
}
