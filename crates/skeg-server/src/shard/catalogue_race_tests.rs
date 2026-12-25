// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A request that meets an index while a CREATE or DROP of it has reached
//! some shards and not the others: it waits for that operation and answers
//! from the state it leaves, the whole index or none of it, never a fault.
//!
//! The operation is held on shard 1 after shard 0 has finished, so the
//! request is sent while the index is on exactly one of two shards.

use std::sync::Arc;
use std::time::Duration;

use tempfile::TempDir;

use crate::failpoint::PlacementFailpoint::{self, RecodeBuild, VindexCreateHeld, VindexDropHeld};
use crate::failpoint::{arm_gate_at, release_gate_at, wait_reached};
use crate::shard::{ShardError, ShardReq, ShardResp, ShardSet, VindexPresence};

const NAME: &str = "racing";
const DIM: u32 = 8;

fn store(dir: &TempDir) -> Arc<ShardSet> {
    Arc::new(
        ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap(),
    )
}

async fn present_on(s: &ShardSet, shard: usize) -> bool {
    let req = ShardReq::VindexExists {
        name: NAME.to_owned(),
    };
    match s.call(shard, req).await.unwrap() {
        ShardResp::VindexExists(VindexPresence::Present) => true,
        ShardResp::VindexExists(VindexPresence::Absent) => false,
        _ => panic!("shard {shard}: not a presence answer"),
    }
}

async fn until_shard_0(s: &ShardSet, present: bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    while present_on(s, 0).await != present {
        assert!(
            tokio::time::Instant::now() < deadline,
            "shard 0 never got there"
        );
        tokio::task::yield_now().await;
    }
}

/// A store whose CREATE of `NAME` is done on shard 0 and held on shard 1.
struct Held {
    s: Arc<ShardSet>,
    op: tokio::task::JoinHandle<Result<(), ShardError>>,
    gate: PlacementFailpoint,
    key: String,
    _dir: TempDir,
}

impl Held {
    async fn create() -> Self {
        let dir = TempDir::new().unwrap();
        let s = store(&dir);
        let key = dir.path().join("shard-1").display().to_string();
        arm_gate_at(VindexCreateHeld, &key);
        let op = tokio::spawn({
            let s = s.clone();
            async move { s.vindex_create(NAME, DIM, 4, 1).await }
        });
        wait_reached(VindexCreateHeld, &key).await;
        until_shard_0(&s, true).await;
        Self {
            s,
            op,
            gate: VindexCreateHeld,
            key,
            _dir: dir,
        }
    }

    async fn drop() -> Self {
        let dir = TempDir::new().unwrap();
        let s = store(&dir);
        s.vindex_create(NAME, DIM, 4, 1).await.unwrap();
        let key = dir.path().join("shard-1").display().to_string();
        arm_gate_at(VindexDropHeld, &key);
        let op = tokio::spawn({
            let s = s.clone();
            async move { s.vindex_drop(NAME, 0).await }
        });
        wait_reached(VindexDropHeld, &key).await;
        until_shard_0(&s, false).await;
        Self {
            s,
            op,
            gate: VindexDropHeld,
            key,
            _dir: dir,
        }
    }

    /// Run `request` against the held store, then let the operation finish.
    async fn meet<T: Send + 'static>(
        &self,
        request: impl std::future::Future<Output = T> + Send + 'static,
    ) -> T {
        let request = tokio::spawn(request);
        // Time for the request to reach the shards before the operation goes
        // on. Too short only lets a broken build pass; a fixed one answers
        // the same either way.
        tokio::time::sleep(Duration::from_millis(50)).await;
        release_gate_at(self.gate, &self.key);
        request.await.unwrap()
    }

    async fn finish(self) {
        self.op.await.unwrap().unwrap();
    }
}

fn query() -> Vec<f32> {
    (0..DIM).map(|i| 1.0 + i as f32).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn info_during_a_create_reports_the_created_index() {
    let held = Held::create().await;
    let s = held.s.clone();
    let info = held
        .meet(async move { s.vindex_info_scoped(NAME).await })
        .await;
    held.finish().await;
    let row = info
        .unwrap()
        .expect("the create finished, so the index exists");
    assert_eq!(row.dim, DIM);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_search_during_a_create_searches_the_created_index() {
    let held = Held::create().await;
    let s = held.s.clone();
    let hits = held
        .meet(async move { s.vsearch(NAME, query(), 1, 0, 0, false, None).await })
        .await;
    held.finish().await;
    assert!(hits.unwrap().hits.is_empty(), "a new index holds no rows");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_consolidate_during_a_create_runs_on_the_created_index() {
    let held = Held::create().await;
    let s = held.s.clone();
    let done = held
        .meet(async move { s.vindex_consolidate(NAME).await })
        .await;
    held.finish().await;
    done.unwrap();
}

/// An alter waiting for the catalogue lock holds each shard's heavy permit, so
/// a consolidate must not wait for a permit while it holds that lock.
#[tokio::test(flavor = "multi_thread")]
async fn a_consolidate_and_an_alter_behind_a_create_both_finish() {
    let held = Held::create().await;
    arm_gate_at(RecodeBuild, &held.key);
    let alter = tokio::spawn({
        let s = held.s.clone();
        async move {
            let change = skeg_vector::contract::ContractChange {
                space: Some(skeg_vector::Space::Dot),
                ..Default::default()
            };
            s.vindex_alter_scoped(NAME, change).await
        }
    });
    // The alter queues for the catalogue lock before the consolidate does.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let consolidate = tokio::spawn({
        let s = held.s.clone();
        async move { s.vindex_consolidate(NAME).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    release_gate_at(held.gate, &held.key);
    wait_reached(RecodeBuild, &held.key).await;
    // Time for the consolidate to ask again while the codes are built.
    tokio::time::sleep(Duration::from_millis(50)).await;
    release_gate_at(RecodeBuild, &held.key);
    let both = async { (alter.await.unwrap(), consolidate.await.unwrap()) };
    let (altered, consolidated) = tokio::time::timeout(Duration::from_secs(30), both)
        .await
        .expect("the alter and the consolidate wait for each other");
    held.finish().await;
    altered.unwrap();
    consolidated.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn info_during_a_drop_reports_no_index() {
    let held = Held::drop().await;
    let s = held.s.clone();
    let info = held
        .meet(async move { s.vindex_info_scoped(NAME).await })
        .await;
    held.finish().await;
    assert!(info.unwrap().is_none(), "the drop finished");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_search_during_a_drop_finds_no_index() {
    let held = Held::drop().await;
    let s = held.s.clone();
    let hits = held
        .meet(async move { s.vsearch(NAME, query(), 1, 0, 0, false, None).await })
        .await;
    held.finish().await;
    assert!(
        matches!(hits, Err(ShardError::NotFound { .. })),
        "{:?}",
        hits.map(|a| a.hits.len())
    );
}
