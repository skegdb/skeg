// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a reshard page actually costs, now that a page bounds what it
//! EXAMINES rather than only what it emits (E08).
//!
//! Six targeted points, not a full matrix: a reshard where most rows still
//! have to move, an immediate second reshard where almost none do (the
//! router retrains on the same seed and data, so it lands on nearly the same
//! split), the presence of id 0 in both, time and bytes per page, GET/SET
//! latency sampled while a large reshard runs, and how many pages a reshard
//! takes to finish as the population grows.
//!
//! `harness = false`, custom main, wall-clock ms. Public API only - no
//! router is injected; the two shapes come from running the same trainer
//! twice, which is also what an operator does in practice.

use std::time::{Duration, Instant};

use skeg_core::group_commit::Durability;
use skeg_server::shard::ShardSet;
use skeg_telemetry::Counter;
use tempfile::TempDir;

const SHARDS: usize = 2;
const DIM: u32 = 4;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// A store with `rows` vectors, id 0 included, in two well-separated
/// clusters (by id parity) so `balanced_kmeans` finds a real, reproducible
/// split rather than an arbitrary one. Placement before any router exists is
/// by hash of id, uncorrelated with parity, so the first reshard has real
/// work to do.
async fn store_with(rows: u64) -> (TempDir, ShardSet) {
    let dir = TempDir::new().expect("tempdir");
    let shards =
        ShardSet::open_mode_with_workers(dir.path(), SHARDS, false, skeg_vector::QuantKind::F32, 1)
            .expect("a store");
    shards.vindex_create("v", DIM, 0, 0).await.expect("create");
    for id in 0..rows {
        let x = if id % 2 == 0 { 0.0 } else { 1000.0 };
        shards
            .vset("v", id, vec![x, 1.0, 0.0, 0.0], 0, None, None)
            .await
            .expect("a row");
    }
    (dir, shards)
}

/// One reshard call: moved rows, wall time, and the page/examine counters'
/// delta, which cover this call alone because nothing else touches them
/// concurrently in this process.
async fn run_reshard(shards: &ShardSet) -> (u64, f64, u64, u64) {
    let pages_before = skeg_telemetry::counter_value(Counter::ReshardPagesServed);
    let ids_before = skeg_telemetry::counter_value(Counter::ReshardIdsExamined);
    let started = Instant::now();
    let moved = shards.reshard("v", 0.25, 10, 0).await.expect("reshard");
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    let pages = skeg_telemetry::counter_value(Counter::ReshardPagesServed) - pages_before;
    let ids = skeg_telemetry::counter_value(Counter::ReshardIdsExamined) - ids_before;
    (moved, elapsed, pages, ids)
}

/// GET/SET p50/p99, sampled 200 times.
async fn kv_latency(shards: &ShardSet, pace: bool) -> (f64, f64) {
    let mut times = Vec::with_capacity(200);
    for i in 0..200u32 {
        let key = format!("k:{i:06}").into_bytes();
        let at = Instant::now();
        shards
            .set(&key, b"probe-value", Durability::Relaxed)
            .await
            .expect("set");
        let _ = shards.get(&key).await.expect("get");
        times.push(at.elapsed().as_secs_f64() * 1e6);
        if pace {
            tokio::time::sleep(Duration::from_micros(200)).await;
        }
    }
    times.sort_by(f64::total_cmp);
    (percentile(&times, 0.50), percentile(&times, 0.99))
}

fn main() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        println!("reshard page cost, {SHARDS} shards, dim {DIM}");

        // 1, 2, 4, 6: rows that still have to move (first reshard), rows
        // already positioned (immediate second reshard), and whether the
        // per-page cost and the page count track the population honestly.
        println!(
            "\n  {:>8} {:>8} {:>8} {:>8} {:>12} {:>10} {:>12} {:>10}",
            "rows", "pass", "moved", "pages", "ids exam.", "ms total", "bytes mvd", "us/page"
        );
        for rows in [200u64, 2_000, 20_000] {
            let (_dir, shards) = store_with(rows).await;
            for pass in ["1st", "2nd", "3rd", "4th"] {
                let (moved, ms, pages, ids) = run_reshard(&shards).await;
                let bytes = moved * u64::from(DIM) * 4;
                println!(
                    "  {rows:>8} {pass:>8} {moved:>8} {pages:>8} {ids:>12} {ms:>10.1} {bytes:>12} {:>10.1}",
                    ms * 1000.0 / pages.max(1) as f64
                );
            }
            // 3: id 0 is never lost, whichever cluster the trainer put it in.
            let still_there = shards.vget("v", 0).await.expect("vget id 0");
            assert!(still_there.is_some(), "id 0 vanished at {rows} rows");
        }

        // 5: KV latency with and without a concurrent reshard, on a
        // population large enough that the reshard does not finish before
        // the probe does.
        let (dir, shards) = store_with(300_000).await;
        let baseline = kv_latency(&shards, true).await;
        let reshard_task = {
            let shards = shards.clone();
            tokio::spawn(async move {
                let _ = run_reshard(&shards).await;
            })
        };
        let under_load = kv_latency(&shards, false).await;
        reshard_task.await.expect("reshard task");
        drop(dir);
        println!(
            "\n  KV p50/p99 us, paced, no reshard:     {:>8.0} / {:>8.0}",
            baseline.0, baseline.1
        );
        println!(
            "  KV p50/p99 us, unpaced, during reshard: {:>8.0} / {:>8.0}",
            under_load.0, under_load.1
        );
    });
}
