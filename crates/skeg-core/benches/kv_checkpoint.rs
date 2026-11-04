// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! GET, durable SET and `set_many`, at the sizes a checkpoint compares.
//!
//! Medians and spread, not minima: the minimum is the luckiest round, and a
//! write that is usually slower is not made faster by having once been quick.
//! `N = 1000` is here because a comparison against 0.7.2 left a suspicion
//! there that was never explained.
//!
//! `harness = false`, custom main.

use std::time::Instant;

use skeg_core::group_commit::Durability;
use skeg_core::vlog::VLog;
use tempfile::TempDir;

const ROUNDS: usize = 9;
const VALUE: &[u8] = &[7u8; 512];

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn report(label: &str, unit: &str, mut times: Vec<f64>) {
    times.sort_by(f64::total_cmp);
    println!(
        "  {label:<24} p50 {:>9.3} p90 {:>9.3} max {:>9.3} {unit}",
        percentile(&times, 0.50),
        percentile(&times, 0.90),
        times[times.len() - 1],
    );
}

fn main() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("kv checkpoint, {ROUNDS} rounds");

    rt.block_on(async {
        for n in [10usize, 100, 1_000, 10_000] {
            let mut batched = Vec::with_capacity(ROUNDS);
            for _ in 0..ROUNDS {
                let dir = TempDir::new().unwrap();
                let v = VLog::open(dir.path()).await.unwrap();
                let keys: Vec<Vec<u8>> = (0..n).map(|i| format!("k{i:06}").into_bytes()).collect();
                let pairs: Vec<(&[u8], &[u8])> =
                    keys.iter().map(|k| (k.as_slice(), VALUE)).collect();
                let at = Instant::now();
                v.set_many(&pairs, Durability::Kernel).await.unwrap();
                batched.push(at.elapsed().as_secs_f64() * 1e3);
            }
            report(&format!("set_many n={n}"), "ms", batched);
        }

        // One durable write at a time, and a warm read of what it wrote.
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0..1_000u32 {
            v.set(format!("k{i:06}").as_bytes(), VALUE, Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        // Warm-up, thrown away.
        for i in 0..200u32 {
            let _ = v.get(format!("k{i:06}").as_bytes()).await.unwrap();
        }

        let mut writes = Vec::with_capacity(200);
        for i in 0..200u32 {
            let at = Instant::now();
            v.set(format!("w{i:06}").as_bytes(), VALUE, Durability::Kernel)
                .await
                .unwrap();
            writes.push(at.elapsed().as_secs_f64() * 1e3);
        }
        report("durable set", "ms", writes);

        // Microseconds: a warm read is served from memory, and reporting it in
        // milliseconds would round every number to zero.
        let mut reads = Vec::with_capacity(2_000);
        for i in 0..2_000u32 {
            let key = format!("k{:06}", i % 200);
            let at = Instant::now();
            let got = v.get(key.as_bytes()).await.unwrap();
            reads.push(at.elapsed().as_secs_f64() * 1e6);
            assert!(got.is_some());
        }
        report("warm get", "us", reads);
    });
}
