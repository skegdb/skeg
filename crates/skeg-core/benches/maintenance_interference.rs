// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What do requests cost while maintenance runs?
//!
//! Maintenance is not free just because it happens elsewhere: it competes for
//! the disk and the CPU, and if it blocks the thread that answers, it competes
//! for that too. Same store, same keys, two windows - one quiet, one with a
//! reclaim running - and the reclaim's own drain rate beside them, because a
//! maintenance that keeps latency low by doing nothing has not helped.
//!
//! `harness = false`, custom main, per-request times kept.

use std::time::Instant;

use skeg_core::group_commit::Durability;
use skeg_core::vlog::VLog;
use tempfile::TempDir;

const KEYS: u32 = 20_000;
const VALUE: &[u8] = &[7u8; 512];
const REQUESTS: usize = 4_000;
const SEGMENT: u64 = 4 << 20;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let at = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[at]
}

/// Half the keys rewritten, so the sealed segments hold dead bytes worth
/// reclaiming and live records that have to be carried out of them.
async fn store_with_work(dir: &std::path::Path) -> VLog {
    let v = VLog::open_with_max_segment(dir, SEGMENT).await.unwrap();
    for i in 0..KEYS {
        v.set(format!("k{i:06}").as_bytes(), VALUE, Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in (1..KEYS).step_by(2) {
        v.set(format!("k{i:06}").as_bytes(), b"small", Durability::Relaxed)
            .await
            .unwrap();
    }
    v.flush().await.unwrap();
    v
}

async fn drive(v: &VLog, label: &str) -> (Vec<f64>, Vec<f64>) {
    let mut gets = Vec::with_capacity(REQUESTS);
    let mut sets = Vec::with_capacity(REQUESTS);
    for i in 0..REQUESTS {
        let key = format!("k{:06}", (i as u32 * 7) % KEYS);
        let at = Instant::now();
        let _ = v.get(key.as_bytes()).await.unwrap();
        gets.push(at.elapsed().as_secs_f64() * 1e3);

        let at = Instant::now();
        v.set(format!("w{i:06}").as_bytes(), VALUE, Durability::Kernel)
            .await
            .unwrap();
        sets.push(at.elapsed().as_secs_f64() * 1e3);
    }
    gets.sort_by(f64::total_cmp);
    sets.sort_by(f64::total_cmp);
    println!(
        "  {label:<22} GET p50 {:>7.3} p99 {:>7.3}   SET p50 {:>7.3} p99 {:>7.3} ms",
        percentile(&gets, 0.50),
        percentile(&gets, 0.99),
        percentile(&sets, 0.50),
        percentile(&sets, 0.99),
    );
    (gets, sets)
}

fn main() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("{KEYS} keys of {} B, {REQUESTS} GET+SET pairs", VALUE.len());

    rt.block_on(async {
        // Quiet: the same work, with nothing else running.
        let quiet_dir = TempDir::new().unwrap();
        let quiet = store_with_work(quiet_dir.path()).await;
        // Warm-up, thrown away: the first touch of a segment is a disk read.
        let _ = drive(&quiet, "(warm-up)").await;
        let _ = drive(&quiet, "quiet").await;

        // Maintenance alone: what the reclaim costs when nothing competes
        // with it. Without this the "during" figure has nothing to be
        // compared against - a reclaim sharing the disk with 4,000 durable
        // writes takes as long as they do, and that is not its own rate.
        let alone_dir = TempDir::new().unwrap();
        let alone = store_with_work(alone_dir.path()).await;
        let at = Instant::now();
        let stats = alone.reclaim_all_dead_stats().await.unwrap();
        let alone_s = at.elapsed().as_secs_f64();
        println!(
            "  reclaim alone:        {} segments, {:.1} MB read, {:.1} MB given back, \
             {alone_s:.2} s ({:.1} MB/s)",
            stats.completed_segments,
            stats.scanned_bytes as f64 / 1e6,
            stats.reclaimed_bytes as f64 / 1e6,
            stats.reclaimed_bytes as f64 / 1e6 / alone_s,
        );

        // Busy: a reclaim of the whole store runs beside the requests.
        let busy_dir = TempDir::new().unwrap();
        let busy = store_with_work(busy_dir.path()).await;
        let _ = drive(&busy, "(warm-up)").await;
        // The maintenance times itself: joining two futures and reading the
        // clock afterwards measures whichever finished last, which is the
        // requests.
        let maintenance = async {
            let at = Instant::now();
            let stats = busy.reclaim_all_dead_stats().await.unwrap();
            (stats, at.elapsed().as_secs_f64())
        };
        let requests = drive(&busy, "during maintenance");
        let ((stats, elapsed), _) = tokio::join!(maintenance, requests);
        println!(
            "  reclaim while serving: {} segments, {:.1} MB read, {:.1} MB given back, \
             {elapsed:.2} s ({:.1} MB/s, and the requests took the same window)",
            stats.completed_segments,
            stats.scanned_bytes as f64 / 1e6,
            stats.reclaimed_bytes as f64 / 1e6,
            stats.reclaimed_bytes as f64 / 1e6 / elapsed,
        );
    });
}
