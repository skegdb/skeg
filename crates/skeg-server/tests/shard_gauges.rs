// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The gauges each shard contributes to are the sum over the shards, and
//! they are current without anyone asking for `SKEG.STATS`. One test in this
//! file: the gauges belong to the process.

use std::time::{Duration, Instant};

use skeg_core::Durability;
use skeg_server::shard::ShardSet;

fn gauge(name: &str) -> u64 {
    let body = skeg_telemetry::stats::dump_text();
    body.lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no {name}"))
        .parse()
        .unwrap()
}

async fn becomes(name: &str, want: u64) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while gauge(name) != want {
        assert!(
            Instant::now() < deadline,
            "{name} is {}, not {want}",
            gauge(name)
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn shard_gauges_add_up_and_refresh_on_their_own() {
    const ROWS: u64 = 40;
    let dir = tempfile::tempdir().unwrap();
    let shards = ShardSet::open(dir.path(), 4).unwrap();
    shards.vindex_create("a", 4, 0, 0).await.unwrap();
    for id in 0..ROWS {
        let row = vec![1.0, id as f32, 0.0, 0.0];
        shards.vset("a", id, row, 0, None, None).await.unwrap();
    }
    becomes("skeg_vindex_vectors", ROWS).await;
    assert_eq!(gauge("skeg_vlog_segments_live"), 4);

    // The bytes the keys point at, not what the value cache holds of them.
    let value = vec![7u8; 100_000];
    let empty = gauge("skeg_vlog_live_bytes");
    for key in ["k1", "k2", "k3"] {
        shards
            .set(key.as_bytes(), &value, Durability::Relaxed)
            .await
            .unwrap();
    }
    shards.stats().await.unwrap();
    let three = gauge("skeg_vlog_live_bytes") - empty;
    assert!((300_000..330_000).contains(&three), "{three}");
    shards
        .set(b"k1", &value, Durability::Relaxed)
        .await
        .unwrap();
    shards.stats().await.unwrap();
    assert_eq!(gauge("skeg_vlog_live_bytes") - empty, three);
    shards.del(b"k2", Durability::Relaxed).await.unwrap();
    shards.stats().await.unwrap();
    assert_eq!(gauge("skeg_vlog_live_bytes") - empty, three / 3 * 2);

    // A reopened store has nothing in its value cache, and the same bytes on
    // disk.
    let before = gauge("skeg_vlog_live_bytes");
    shards.shutdown().await.unwrap();
    drop(shards);
    let shards = ShardSet::open(dir.path(), 4).unwrap();
    shards.stats().await.unwrap();
    assert_eq!(gauge("skeg_vlog_live_bytes"), before);
    shards.vindex_create("b", 4, 0, 0).await.unwrap();
    for id in 0..ROWS {
        let row = vec![1.0, id as f32, 0.0, 0.0];
        shards.vset("b", id, row, 0, None, None).await.unwrap();
    }

    shards.stats().await.unwrap();
    // Asking again adds nothing, and a closed store leaves nothing behind.
    shards.stats().await.unwrap();
    assert_eq!(gauge("skeg_vindex_vectors"), ROWS);
    shards.shutdown().await.unwrap();
    for name in [
        "skeg_vindex_vectors",
        "skeg_vindex_heap_bytes",
        "skeg_vlog_segments_live",
        "skeg_vlog_total_bytes",
        "skeg_vlog_live_bytes",
    ] {
        assert_eq!(gauge(name), 0, "{name}");
    }
}
