// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! E05 worker-lifetime regressions. Run with --features failpoints and
//! --ignored --test-threads=1. These test contracts, not timing performance.
use bytes::Bytes;
use skeg_server::failpoint::{
    SearchFailpoint, arm_search_gate_at, fired_search_gate_at, release_search_gate_at,
    wait_search_reached,
};
use skeg_server::shard::ShardSet;
use skeg_vector::QuantKind;
use std::time::Duration;

const BOUND: Duration = Duration::from_secs(3);

/// Larger than the shard's hot-key cache, so the value is never cached and a
/// search has to READ it. A cached blob is handed back without a read, which
/// is what this gate parks: with a small payload the control below would be
/// asking whether a read it never makes has begun.
const UNCACHED: usize = 40 << 20;

fn uncached_payload() -> Bytes {
    let mut blob = vec![0u8; UNCACHED];
    blob[..13].copy_from_slice(b"audit-payload");
    Bytes::from(blob)
}

struct Gate(SearchFailpoint, String);
impl Gate {
    fn new(point: SearchFailpoint, key: impl Into<String>) -> Self {
        let key = key.into();
        arm_search_gate_at(point, &key);
        Self(point, key)
    }
    fn release(&self) {
        release_search_gate_at(self.0, &self.1);
    }
    async fn reached(&self) {
        wait_search_reached(self.0, &self.1).await;
    }
}
impl Drop for Gate {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Stop {
    None,
    Deadline,
    Cancel,
}

async fn late_payload_read(stop: Stop, name: &'static str, id: u64) -> bool {
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open_mode_with_workers(dir.path(), 1, false, QuantKind::F32, 1).unwrap();
    shards.vindex_create(name, 4, 0, 0).await.unwrap();
    shards
        .vset(
            name,
            id,
            vec![1.0, 0.0, 0.0, 0.0],
            0,
            None,
            Some(uncached_payload()),
        )
        .await
        .unwrap();
    shards.set_vsearch_deadline(if stop == Stop::Deadline {
        Duration::from_millis(200)
    } else {
        BOUND * 4
    });
    // All workers are parked BEFORE attach. The read gate proves whether a
    // new payload operation starts after the caller has actually gone away.
    let worker_gate = Gate::new(SearchFailpoint::ShardHoldsTheReply, name);
    let read_gate = Gate::new(SearchFailpoint::PayloadReadHolds, id.to_string());
    let mut searching = Some(tokio::spawn({
        let shards = shards.clone();
        async move {
            shards
                .vsearch(name, vec![1.0, 0.0, 0.0, 0.0], 1, 16, 0, true, None)
                .await
        }
    }));
    tokio::time::timeout(BOUND, worker_gate.reached())
        .await
        .expect("the worker never reached its gate");
    match stop {
        Stop::Deadline => {
            let result = tokio::time::timeout(BOUND, searching.take().unwrap())
                .await
                .unwrap()
                .unwrap();
            assert!(
                matches!(result, Err(skeg_server::shard::ShardError::Storage(ref text)) if text.contains("did not answer")),
                "the real coordinator deadline did not fire: {result:?}"
            );
        }
        Stop::Cancel => {
            let searching = searching.take().unwrap();
            searching.abort();
            assert!(searching.await.unwrap_err().is_cancelled());
        }
        Stop::None => {}
    }
    worker_gate.release();
    let reached = tokio::time::timeout(BOUND, read_gate.reached())
        .await
        .is_ok();
    let fired = fired_search_gate_at(read_gate.0, &read_gate.1);
    read_gate.release(); // cleanup only AFTER observing whether a read began
    if stop == Stop::None {
        let result = tokio::time::timeout(BOUND, searching.take().unwrap())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(result.len(), 1);
        let blob = result[0].2.as_ref().expect("the payload came back");
        assert_eq!(blob.len(), UNCACHED);
        assert_eq!(&blob[..8], b"audit-pa");
    }
    reached && fired
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "E05 audit: keyed gates and worker lifetime, run explicitly"]
async fn control_a_live_search_reaches_the_payload_read() {
    assert!(late_payload_read(Stop::None, "audit-e05-control", 920071).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "E05 regression: worker must observe coordinator deadline"]
async fn expired_search_starts_no_new_payload_read() {
    assert!(
        !late_payload_read(Stop::Deadline, "audit-e05-deadline", 920072).await,
        "the worker started a payload read after the coordinator deadline returned"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "E05 regression: worker must observe caller cancellation"]
async fn cancelled_search_starts_no_new_payload_read() {
    assert!(
        !late_payload_read(Stop::Cancel, "audit-e05-cancel", 920073).await,
        "the worker started a payload read after the caller was cancelled"
    );
}
