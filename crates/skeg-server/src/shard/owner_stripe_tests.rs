// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Writes to different ids take different stripes, so they do not queue
//! behind each other: every VSET holds its id's stripe for a whole round
//! trip to the shard, and an id that shares a stripe waits for that trip.
use super::*;
use tempfile::TempDir;

#[tokio::test]
async fn writes_in_flight_on_different_ids_rarely_share_a_stripe() {
    let dir = TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    // Four clients, each with a full VMSET window in flight.
    let in_flight = 4 * VMSET_INFLIGHT as u64;
    let mut holders: HashMap<*const tokio::sync::Mutex<()>, u32> = HashMap::new();
    for id in 0..in_flight {
        *holders
            .entry(std::ptr::from_ref(shards.owner_stripe("idx", id)))
            .or_default() += 1;
    }
    let shared: u32 = holders.values().filter(|&&n| n > 1).sum();
    assert!(
        u64::from(shared) * 10 < in_flight,
        "{shared} of {in_flight} writes in flight share their stripe with another id \
         and wait for its round trip"
    );
    shards.shutdown().await.unwrap();
}
