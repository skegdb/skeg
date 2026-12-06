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
