// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A clean shutdown leaves the log snapshot and the payload indexes current,
//! so the next open replays nothing and rebuilds no payload index from the
//! log, however soon after the last write the store was stopped.
use super::*;
use tempfile::TempDir;

#[tokio::test]
async fn a_clean_shutdown_leaves_nothing_to_replay_or_rebuild() {
    let dir = TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards.vindex_create("stopped", 4, 1, 1).await.unwrap();
    for id in 0..32u64 {
        shards
            .vset(
                "stopped",
                id,
                vec![1.0, id as f32, 0.0, 0.0],
                0,
                None,
                Some(Bytes::from(format!("tag=t{}", id % 4))),
            )
            .await
            .unwrap();
    }
    let shard_dir = dir.path().join("shard-0");
    let payload = shard_dir.join("vindex-stopped").join("payload.idx");
    assert!(
        !payload.exists(),
        "the fixture must stop before any periodic pass wrote the payload index"
    );
    shards.shutdown().await.unwrap();
    drop(shards);

    assert!(
        payload.exists(),
        "the shutdown left no payload index: the next open rebuilds it from the log"
    );
    let vlog = VLog::open(&shard_dir).await.unwrap();
    let recovered = vlog
        .recovered_from()
        .expect("the shutdown left no log snapshot: the next open replays the whole log");
    assert!(
        recovered.tail_keys.is_empty(),
        "the snapshot the shutdown left misses {} keys written before it",
        recovered.tail_keys.len()
    );
}

/// A store that goes quiet after a load is saved without waiting for the
/// regular pass or a shutdown: a crash from then on has nothing to replay.
#[tokio::test]
async fn a_store_gone_quiet_after_a_load_is_saved_while_it_runs() {
    let dir = TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    shards.vindex_create("loaded", 4, 1, 1).await.unwrap();
    for id in 0..(2 * QUIET_SNAPSHOT_MIN_CHANGES) {
        shards
            .vset(
                "loaded",
                id,
                vec![1.0, id as f32, 0.0, 0.0],
                0,
                None,
                Some(Bytes::from(format!("tag=t{}", id % 4))),
            )
            .await
            .unwrap();
    }
    let payload = dir
        .path()
        .join("shard-0")
        .join("vindex-loaded")
        .join("payload.idx");
    assert!(!payload.exists(), "nothing has saved the load yet");

    let probe = shards.snapshot_probe_for_test();
    let passes = || probe.passes.load(std::sync::atomic::Ordering::Acquire);
    let before = passes();
    // The first look learns where the store is, the second finds it unmoved.
    for _ in 0..2 {
        probe.quiet.notify_one();
        tokio::task::yield_now().await;
    }
    tokio::time::timeout(Duration::from_secs(10), async {
        while passes() == before {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the quiet store was never saved");
    assert!(
        payload.exists(),
        "the pass a quiet store is owed left no payload index"
    );
    shards.shutdown().await.unwrap();
}
