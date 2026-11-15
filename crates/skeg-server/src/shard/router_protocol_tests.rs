// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The router sidecar on the real path: a routed index keeps its router unless
//! something outside the store removes it.

use super::tests::set_shard_writable;
use super::*;
use crate::failpoint::{WriteFailpoint as W, arm, arm_at, disarm, disarm_at, fired, fired_at};
use crate::router::router_path;
use tempfile::TempDir;

const NAME: &str = "rs";
const ROWS: u64 = 400;

/// Two orthogonal clusters, ids interleaved so hash placement mixes them.
fn row(id: u64) -> Vec<f32> {
    let mut v = vec![0.05f32; 8];
    v[(id % 2) as usize] = 1.0;
    v
}

fn open(dir: &Path, shards: usize) -> ShardSet {
    ShardSet::open_mode_with_workers(
        dir,
        shards,
        false,
        skeg_vector::QuantKind::TurboQuant { bits: 2 },
        1,
    )
    .unwrap()
}

async fn filled(dir: &Path, n: usize) -> ShardSet {
    let shards = open(dir, n);
    shards.vindex_create(NAME, 8, 4, 1).await.unwrap();
    for id in 0..ROWS {
        shards.vset(NAME, id, row(id), 0, None, None).await.unwrap();
    }
    shards
}

async fn every_row_served(shards: &ShardSet, when: &str) {
    for id in 0..ROWS {
        let got = shards.vget(NAME, id).await.unwrap();
        assert_eq!(got.as_deref(), Some(&row(id)[..]), "{when}: row {id}");
    }
    let hits = shards
        .vsearch(NAME, row(3), 5, 0, 0, false, None)
        .await
        .unwrap();
    let mut ids: Vec<u64> = hits.iter().map(|&(id, _, _)| id).collect();
    ids.dedup();
    assert_eq!(ids.len(), hits.len().min(5), "{when}: a row answered twice");
    assert!(
        ids.iter().all(|id| id % 2 == 1),
        "{when}: wrong cluster {ids:?}"
    );
}

/// A failure at any step of the save ends the reshard before any row moves.
/// The store serves every row in that uptime and after a reopen, and a retry
/// converges. A failed directory sync leaves the new router on disk beside
/// rows it never placed: the next open takes it, and the rows are still found.
#[tokio::test]
async fn a_save_failing_at_any_step_moves_nothing_and_a_retry_converges() {
    for (step, renamed) in [
        (W::RouterWrite, false),
        (W::RouterFileSync, false),
        (W::RouterRename, false),
        (W::RouterDirSync, true),
    ] {
        let dir = TempDir::new().unwrap();
        let shards = filled(dir.path(), 2).await;
        let path = router_path(dir.path(), NAME);
        let key = path.to_string_lossy().into_owned();

        arm_at(step, &key);
        // A move would fire this one and answer with its own error.
        arm(W::ReshardDestinationWrite);
        let refused = shards.reshard(NAME, 0.25, 10, 0).await;
        disarm(W::ReshardDestinationWrite);
        disarm_at(step, &key);

        assert!(fired_at(step, &key), "{step:?}: never reached");
        let why = refused
            .expect_err("a failed save must end the reshard")
            .to_string();
        assert!(why.contains("router save failed"), "{step:?}: {why}");
        assert!(
            !fired(W::ReshardDestinationWrite),
            "{step:?}: a row moved past a failed save"
        );
        assert_eq!(path.exists(), renamed, "{step:?}: the sidecar");
        assert!(
            shards.router(NAME).is_none(),
            "{step:?}: a router in memory no file promised"
        );
        every_row_served(&shards, "in the same uptime").await;
        drop(shards);

        let shards = open(dir.path(), 2);
        assert_eq!(
            shards.router(NAME).is_some(),
            renamed,
            "{step:?}: after the reopen"
        );
        every_row_served(&shards, "after the reopen").await;

        assert!(
            shards.reshard(NAME, 0.25, 10, 0).await.is_ok(),
            "{step:?}: the retry"
        );
        assert!(
            path.exists() && !path.with_extension("bin.tmp").exists(),
            "{step:?}: the retry's files"
        );
        every_row_served(&shards, "after the retry").await;
        drop(shards);
        every_row_served(&open(dir.path(), 2), "after the retry and a reopen").await;
    }
}

/// A temporary, torn or whole, is not a sidecar: ignored by the open beside no
/// router and beside an old one, and replaced by the next reshard.
#[tokio::test]
async fn a_temporary_is_never_taken_for_a_sidecar() {
    for routed in [false, true] {
        for keep in [0usize, 1, 40, usize::MAX] {
            let dir = TempDir::new().unwrap();
            let shards = filled(dir.path(), 2).await;
            let path = router_path(dir.path(), NAME);
            if routed {
                shards.reshard(NAME, 0.25, 10, 0).await.unwrap();
            }
            let epoch = shards.router(NAME).map(|r| r.epoch);
            // The real bytes of a later router.
            let later = TempDir::new().unwrap();
            let router = crate::router::Router {
                k: 2,
                dim: 8,
                epoch: 99,
                generation: registered_dims(dir.path(), 2).unwrap()[NAME].unwrap().1,
                centroids: vec![0.5; 16],
            };
            let bytes = router_path(later.path(), NAME);
            router.save(&bytes).unwrap();
            let bytes = std::fs::read(&bytes).unwrap();
            drop(shards);

            std::fs::write(
                path.with_extension("bin.tmp"),
                &bytes[..keep.min(bytes.len())],
            )
            .unwrap();
            let shards = open(dir.path(), 2);
            assert_eq!(
                shards.router(NAME).map(|r| r.epoch),
                epoch,
                "{keep} bytes kept: the router"
            );
            every_row_served(&shards, "beside a temporary").await;

            shards.reshard(NAME, 0.25, 10, 0).await.unwrap();
            assert!(
                !path.with_extension("bin.tmp").exists(),
                "the reshard left the temporary"
            );
            every_row_served(&shards, "after the reshard").await;
        }
    }
}

/// The router is durable before the first move, so a crash among the moves
/// finds it: every row served after the reopen, once, and a retry converges.
#[tokio::test]
async fn a_crash_among_the_moves_finds_the_router() {
    let dir = TempDir::new().unwrap();
    let shards = filled(dir.path(), 2).await;
    arm(W::ReshardSourceDelete);
    assert!(
        shards.reshard(NAME, 0.25, 10, 0).await.is_err(),
        "fixture: stopped among the moves"
    );
    disarm(W::ReshardSourceDelete);
    assert!(fired(W::ReshardSourceDelete), "fixture: no move reached");
    drop(shards);

    let shards = open(dir.path(), 2);
    assert!(
        shards.router(NAME).is_some(),
        "the router came after the moves"
    );
    every_row_served(&shards, "after the crash").await;
    shards.reshard(NAME, 0.25, 10, 0).await.unwrap();
    every_row_served(&shards, "after the retry").await;
}

/// A drop refused by every shard removed nothing, and its caller was told so.
/// The router stays with the rows it placed: in that uptime, after a reopen,
/// and until a drop that does happen.
#[tokio::test]
async fn a_drop_refused_by_every_shard_keeps_the_router() {
    let dir = TempDir::new().unwrap();
    let shards = filled(dir.path(), 2).await;
    assert!(
        shards.reshard(NAME, 0.25, 10, 0).await.unwrap() > 0,
        "fixture: rows moved"
    );
    let path = router_path(dir.path(), NAME);

    for shard in 0..2 {
        set_shard_writable(dir.path(), shard, false);
    }
    let refused = shards.vindex_drop(NAME, 0).await;
    for shard in 0..2 {
        set_shard_writable(dir.path(), shard, true);
    }
    assert!(refused.is_err(), "fixture: no shard can commit the removal");

    assert!(shards.router(NAME).is_some(), "the router left memory");
    assert!(
        path.exists(),
        "the sidecar was removed from an index that is whole"
    );
    every_row_served(&shards, "in the same uptime").await;
    drop(shards);

    let shards = open(dir.path(), 2);
    assert!(shards.router(NAME).is_some(), "the reopen lost the router");
    every_row_served(&shards, "after the reopen").await;

    shards.vindex_drop(NAME, 0).await.unwrap();
    assert!(!path.exists(), "a drop that happened left the sidecar");
}

/// Refused by some shards, the index is partly gone and the next open finishes
/// the drop: its router goes now, or a recreated name would inherit it.
#[tokio::test]
async fn a_drop_refused_by_some_shards_removes_the_router() {
    let dir = TempDir::new().unwrap();
    let shards = filled(dir.path(), 2).await;
    shards.reshard(NAME, 0.25, 10, 0).await.unwrap();

    set_shard_writable(dir.path(), 0, false);
    let refused = shards.vindex_drop(NAME, 0).await;
    set_shard_writable(dir.path(), 0, true);
    assert!(
        refused.is_err(),
        "fixture: one shard cannot commit the removal"
    );

    assert!(
        shards.router(NAME).is_none(),
        "the router of a partly dropped index stayed in memory"
    );
    assert!(
        !router_path(dir.path(), NAME).exists(),
        "the sidecar of a partly dropped index stayed"
    );
    drop(shards);

    let shards = open(dir.path(), 2);
    assert!(
        shards
            .vindex_list()
            .await
            .unwrap()
            .iter()
            .all(|r| r.name != NAME),
        "the open did not finish the drop"
    );
}

/// The limit the manual states: a sidecar removed from outside the store opens
/// unrouted with no error, and a read misses rows a reshard moved. No row is
/// lost: a reshard finds them all and puts them back in reach.
#[tokio::test]
async fn a_sidecar_removed_from_outside_opens_unrouted_and_a_reshard_repairs_it() {
    let dir = TempDir::new().unwrap();
    let shards = filled(dir.path(), 2).await;
    assert!(
        shards.reshard(NAME, 0.25, 10, 0).await.unwrap() > 0,
        "fixture: rows moved"
    );
    drop(shards);
    std::fs::remove_file(router_path(dir.path(), NAME)).unwrap();

    let shards = open(dir.path(), 2);
    assert!(shards.router(NAME).is_none());
    let mut missed = 0;
    for id in 0..ROWS {
        missed += usize::from(shards.vget(NAME, id).await.unwrap().is_none());
    }
    assert!(
        missed > 0,
        "every row still in reach: the manual's limit is wrong"
    );

    shards.reshard(NAME, 0.25, 10, 0).await.unwrap();
    every_row_served(&shards, "after the repairing reshard").await;
}
