// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A converted index's rows on credits of their own: held until each row is
//! answered, and while its shard still holds it once its writer is gone.

use std::time::Duration;

use std::collections::BTreeMap;

use crate::convert::budget::Budget;
use crate::failpoint::PlacementFailpoint::ConvertedWriteHeld as HELD;
use crate::failpoint::{arm_gate_at, release_gate_at, wait_reached};
use crate::shard::{ShardSet, kv_write_bytes, row_write_bytes, tombstone_write_bytes};

/// The gate armed for `name`, released however the test ends.
struct Gate(&'static str);

impl Gate {
    fn arm(name: &'static str) -> Self {
        arm_gate_at(HELD, name);
        Self(name)
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        release_gate_at(HELD, self.0);
    }
}

/// A store being converted, with one index of `dim`, on `budget`.
async fn destination(budget: &Budget, name: &str, dim: u32) -> (tempfile::TempDir, ShardSet) {
    let d = tempfile::TempDir::new().unwrap();
    std::fs::write(
        d.path().join(crate::conversion_marker::CONVERTING),
        b"a conversion in progress\n",
    )
    .unwrap();
    let s = ShardSet::open_for_conversion(d.path(), 2, false, budget.governor()).unwrap();
    s.vindex_create_scoped(name, dim, 4, 1).await.unwrap();
    (d, s)
}

async fn reached(name: &str) {
    tokio::time::timeout(Duration::from_secs(10), wait_reached(HELD, name))
        .await
        .expect("no row of the batch reached its shard");
}

/// The budget back at `before` once the shards have reaped their tasks.
async fn drained(budget: &Budget, before: u64) {
    let end = std::time::Instant::now() + Duration::from_secs(10);
    while budget.reserved() != before && std::time::Instant::now() < end {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        budget.reserved(),
        before,
        "a row's credit outlived its shard's work"
    );
}

/// `n` rows of `dim`, each with a payload of `payload` bytes when it has one
/// (an empty one when `payload` is zero).
fn rows(
    name: &str,
    n: u64,
    dim: usize,
    payload: Option<usize>,
) -> (BTreeMap<u64, Vec<u32>>, BTreeMap<(String, u64), Vec<u8>>) {
    let vectors = (1..=n)
        .map(|id| (id, vec![(id as f32).to_bits(); dim]))
        .collect();
    let payloads = payload.map_or_else(BTreeMap::new, |p| {
        (1..=n)
            .map(|id| ((name.to_owned(), id), vec![7u8; p]))
            .collect()
    });
    (vectors, payloads)
}

/// Rows a shard worker holds: the write is not over, and the held row's
/// credit stays, until it is answered; then every credit is back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_row_keeps_its_credit_until_it_is_answered() {
    let budget = Budget::new(1 << 32).unwrap();
    let name = "batch-credit";
    let (_d, s) = destination(&budget, name, 4).await;
    let (vectors, payloads) = rows(name, 8, 4, Some(0));
    let row = row_write_bytes(name, 4, Some(0)).unwrap();
    let before = budget.reserved();

    let gate = Gate::arm(name);
    let mut write = Box::pin(super::write_rows(&s, &budget, name, &vectors, &payloads, 0));
    tokio::select! {
        r = &mut write => panic!("the write ended with a row still held: {r:?}"),
        () = reached(name) => {}
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut write)
            .await
            .is_err(),
        "the write ended with a row still held"
    );
    assert!(
        budget.reserved() >= before + row,
        "the held row's credit went before it was answered"
    );

    drop(gate);
    tokio::time::timeout(Duration::from_secs(10), write)
        .await
        .expect("the write did not end")
        .unwrap();
    // Each credit comes back when its shard reaps the row's task, just after
    // it answered.
    drained(&budget, before).await;
    s.shutdown().await.unwrap();
}

/// A batch abandoned while its shard holds one of its rows (its conversion's
/// thread panicked, say, and the process lives on): the row's vector and
/// payload are still in the shard until it is done with them, and stay
/// charged until then.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_abandoned_batch_s_row_stays_charged_until_its_shard_lets_it_go() {
    let budget = Budget::new(1 << 32).unwrap();
    let name = "batch-abandoned";
    let dim = 256u32;
    let payload = 32 << 10;
    let (_d, s) = destination(&budget, name, dim).await;
    let (vectors, payloads) = rows(name, 4, dim as usize, Some(payload));
    let row = row_write_bytes(name, dim as usize, Some(payload)).unwrap();
    let before = budget.reserved();

    let gate = Gate::arm(name);
    let mut write = Box::pin(super::write_rows(&s, &budget, name, &vectors, &payloads, 0));
    tokio::select! {
        r = &mut write => panic!("the write ended with a row still held: {r:?}"),
        () = reached(name) => {}
    }
    // Dropped as an unwinding thread drops it.
    drop(write);
    let held = budget.reserved() - before;
    assert!(
        held >= row,
        "a row held in its shard after its batch was abandoned: {held} charged for a row of {row}"
    );

    drop(gate);
    drained(&budget, before).await;
    s.shutdown().await.unwrap();
}

/// A tombstone's write abandoned while its shard holds it: the credit went to
/// the shard with the request, and comes back when the shard reaps the task.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_abandoned_tombstone_stays_charged_until_its_shard_lets_it_go() {
    let budget = Budget::new(1 << 32).unwrap();
    let name = "tombstone-abandoned";
    let (_d, s) = destination(&budget, name, 4).await;
    let bytes = tombstone_write_bytes(name).unwrap();
    let before = budget.reserved();

    let gate = Gate::arm(name);
    let credit = budget
        .charge("a converted tombstone", bytes)
        .unwrap()
        .into_reservation();
    let mut write = Box::pin(s.vdel_converted(name, 7, 0, 1, credit));
    tokio::select! {
        r = &mut write => panic!("the tombstone ended while held: {r:?}"),
        () = reached(name) => {}
    }
    drop(write);
    assert!(
        budget.reserved() >= before + bytes,
        "a tombstone held in its shard lost its credit when its writer was dropped"
    );

    drop(gate);
    drained(&budget, before).await;
    s.shutdown().await.unwrap();
}

/// A KV record's write abandoned while its shard holds it: the credit went
/// with the request and comes back when the shard reaps the task. The gate is
/// the empty key's, taken alone.
#[test]
fn an_abandoned_record_stays_charged_until_its_shard_lets_it_go() {
    let _kv_gate = crate::failpoint::CONVERTED_KV_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let budget = Budget::new(1 << 32).unwrap();
    let (_d, s) = rt.block_on(destination(&budget, "unused", 4));
    let (key, value) = (
        bytes::Bytes::from_static(b"a-record"),
        bytes::Bytes::from(vec![7u8; 32 << 10]),
    );
    let bytes = kv_write_bytes(key.len(), value.len()).unwrap();
    let before = budget.reserved();

    let gate = Gate::arm("");
    rt.block_on(async {
        let credit = budget
            .charge("a converted record", bytes)
            .unwrap()
            .into_reservation();
        let mut write = Box::pin(s.set_converted(key, value, credit));
        tokio::select! {
            r = &mut write => panic!("the record ended while held: {r:?}"),
            () = reached("") => {}
        }
        drop(write);
    });
    assert!(
        budget.reserved() >= before + bytes,
        "a record held in its shard lost its credit when its writer was dropped"
    );
    drop(gate);
    rt.block_on(drained(&budget, before));
    rt.block_on(s.shutdown()).unwrap();
}

/// A store being converted takes only converted writes, each on the credit
/// of what it carries: an ordinary write, whose data no credit covers, is
/// refused before it reaches a shard, and nothing is written or charged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ordinary_write_is_refused_by_a_store_being_converted() {
    use skeg_core::Durability;
    let budget = Budget::new(1 << 32).unwrap();
    let name = "ordinary";
    let (_d, s) = destination(&budget, name, 4).await;
    let before = budget.reserved();
    let refused = |what: &str, ok: bool| {
        assert!(
            !ok,
            "{what}: an ordinary write was taken by a store being converted"
        )
    };
    refused(
        "vset",
        s.vset(name, 1, vec![1.0, 0.0, 0.0, 0.0], 0, None, None)
            .await
            .is_ok(),
    );
    refused("vdel", s.vdel(name, 1, 0).await.is_ok());
    refused("set", s.set(b"k", b"v", Durability::Relaxed).await.is_ok());
    refused(
        "mset",
        s.mset(&[(&b"k"[..], &b"v"[..])], Durability::Relaxed)
            .await
            .is_ok(),
    );
    refused("del", s.del(b"k", Durability::Relaxed).await.is_ok());
    drained(&budget, before).await;
    s.shutdown().await.unwrap();
}
