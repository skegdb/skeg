// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What writing a snapshot costs, at two key shapes.
//!
//! A snapshot is written on a timer, on every shard, for the life of the
//! process: what it costs in time and in memory is paid over and over. Short
//! keys make the file mostly entries; long ones make it mostly key bytes, and
//! the two shapes stress different parts of the same loop.
//!
//! `harness = false`, custom main, min-of-rounds.

use std::time::Instant;

use skeg_core::index::IndexEntry;
use skeg_core::snapshot;
use tempfile::TempDir;

const ROUNDS: usize = 5;

fn entries(count: usize, key_len: usize) -> Vec<(Vec<u8>, IndexEntry)> {
    (0..count)
        .map(|i| {
            let mut key = vec![b'k'; key_len];
            key[..8].copy_from_slice(&(i as u64).to_le_bytes());
            (
                key,
                IndexEntry {
                    fingerprint: i as u32,
                    segment_id: 1,
                    _pad: 0,
                    offset: (i as u32) * 128,
                    size: 128,
                },
            )
        })
        .collect()
}

fn rss_kib() -> u64 {
    let pid = std::process::id().to_string();
    std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0)
}

fn main() {
    println!("snapshot write, min of {ROUNDS} rounds");
    println!(
        "  {:>8} {:>9} {:>12} {:>12} {:>10}",
        "keys", "key bytes", "file B", "write ms", "MB/s"
    );
    for (count, key_len) in [(200_000, 16), (20_000, 256), (2_000, 4096)] {
        let entries = entries(count, key_len);
        let dir = TempDir::new().unwrap();
        let mut best = f64::MAX;
        for _ in 0..ROUNDS {
            let at = Instant::now();
            snapshot::write(dir.path(), 1, 4096, 99, &entries).unwrap();
            best = best.min(at.elapsed().as_secs_f64() * 1e3);
        }
        let file = std::fs::metadata(snapshot::snapshot_path(dir.path()))
            .unwrap()
            .len();
        println!(
            "  {count:>8} {key_len:>9} {file:>12} {best:>12.3} {:>10.1}",
            file as f64 / 1e6 / (best / 1e3)
        );
    }
    println!("  RSS at the end: {} MiB", rss_kib() / 1024);
}
