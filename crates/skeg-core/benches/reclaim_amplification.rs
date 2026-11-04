// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What does reclaiming dead bytes cost, and what does the cost depend on?
//!
//! `SKEG.RECLAIM` answers with the bytes it gave back. The work is reading
//! and rewriting every segment that holds a dead record, and a segment holds
//! live records too, which have to be written again somewhere else. Two
//! ratios say how much that is:
//!
//!   scan amplification  = bytes read    / bytes freed
//!   write amplification = bytes written / bytes freed
//!
//! Both are measured here against the two things that ought to matter: how
//! much of the store is dead, and whether the dead records sit together or
//! are spread through it. The byte counts come from the reclaim's own
//! receipt, so they are the numbers `/metrics` publishes.
//!
//! At the `VLog`, not at a shard set: the segment size is a parameter here,
//! and with the server's default cap a store this size is one segment per
//! shard, where the two layouts cannot differ.
//!
//! `harness = false`, custom main. The store is rebuilt for every run.

use std::time::Instant;

use skeg_core::group_commit::Durability;
use skeg_core::vlog::VLog;
use tempfile::TempDir;

/// Records per store, and the value each one carries.
const KEYS: u32 = 4_000;
const VALUE: &[u8] = b"a-value-of-known-length-for-the-bench";
/// Small enough that the store is many segments, so a layout can differ.
const SEG: u64 = 8 * 1024;
const RUNS: usize = 5;

/// Where the dead records are.
#[derive(Clone, Copy)]
enum Layout {
    /// Deleted in one consecutive run of the write order: their dead bytes
    /// land in a few segments and leave the rest untouched.
    Together,
    /// Deleted evenly through the write order, so most segments hold a few
    /// dead records among live ones.
    Spread,
}

impl Layout {
    fn name(self) -> &'static str {
        match self {
            Layout::Together => "together",
            Layout::Spread => "spread",
        }
    }

    /// Is key `i` one of the `percent` to delete?
    fn doomed(self, i: u32, percent: u32) -> bool {
        match self {
            Layout::Together => i < KEYS * percent / 100,
            Layout::Spread => percent > 0 && i % (100 / percent.max(1)) == 0,
        }
    }
}

/// How the store was brought up before the reclaim.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Start {
    /// Written and reclaimed in one go.
    Live,
    /// Snapshot, close, reopen, then reclaim: the receipt has to be the same,
    /// because a snapshot spares recovery the segments it covers and has to
    /// carry what they hold.
    Reopened,
}

impl Start {
    fn name(self) -> &'static str {
        match self {
            Start::Live => "live",
            Start::Reopened => "reopened",
        }
    }
}

async fn one_run(
    dir: &TempDir,
    percent: u32,
    layout: Layout,
    start: Start,
) -> (u64, u64, u64, f64) {
    let v = VLog::open_with_max_segment(dir.path(), SEG).await.unwrap();
    for i in 0..KEYS {
        v.set(format!("k{i:06}").as_bytes(), VALUE, Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in (0..KEYS).filter(|&i| layout.doomed(i, percent)) {
        v.del(format!("k{i:06}").as_bytes(), Durability::Relaxed)
            .await
            .unwrap();
    }
    v.flush().await.unwrap();
    let v = if start == Start::Reopened {
        v.write_snapshot().await.unwrap();
        drop(v);
        let v = VLog::open_with_max_segment(dir.path(), SEG).await.unwrap();
        // Otherwise the row would be measuring a full scan under the wrong
        // label: a snapshot refused at the door recovers like no snapshot.
        assert!(v.recovered_from().is_some(), "the snapshot was not used");
        v
    } else {
        v
    };
    let t0 = Instant::now();
    let stats = v.reclaim_all_dead_stats().await.unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    (
        // The read cost of the pass, which is what scan amplification is
        // about: a segment read to check its tombstones and then left alone
        // was still read.
        stats.scanned_bytes,
        stats.destination_bytes,
        stats.reclaimed_bytes,
        ms,
    )
}

fn median_and_spread(mut xs: Vec<f64>) -> (f64, f64) {
    xs.sort_by(f64::total_cmp);
    let spread = xs.last().copied().unwrap_or(0.0) - xs.first().copied().unwrap_or(0.0);
    (xs[xs.len() / 2], spread)
}

fn main() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    println!(
        "reclaim amplification ({KEYS} keys, {} B values, {SEG} B segments, {RUNS} runs)\n",
        VALUE.len()
    );
    println!(
        "   {:>6}  {:>9}  {:>9}  {:>10}  {:>10}  {:>10}  {:>7}  {:>7}  {:>9}  {:>7}",
        "dead %",
        "layout",
        "start",
        "read B",
        "written B",
        "freed B",
        "scan x",
        "write x",
        "median ms",
        "spread"
    );
    for layout in [Layout::Together, Layout::Spread] {
        for &percent in &[1u32, 10, 50] {
            for start in [Start::Live, Start::Reopened] {
                let mut runs = Vec::with_capacity(RUNS);
                for _ in 0..RUNS {
                    let dir = TempDir::new().unwrap();
                    runs.push(rt.block_on(one_run(&dir, percent, layout, start)));
                }
                let (ms, spread) = median_and_spread(runs.iter().map(|r| r.3).collect());
                // The byte counts are deterministic for a layout, so the median
                // run's receipt stands for all of them.
                let (read, written, freed, _) = runs[runs.len() / 2];
                let ratio = |x: u64| {
                    if freed == 0 {
                        f64::NAN
                    } else {
                        x as f64 / freed as f64
                    }
                };
                println!(
                    "   {percent:>6}  {:>9}  {:>9}  {read:>10}  {written:>10}  {freed:>10}  {:>7.2}  {:>7.2}  {ms:>9.1}  {spread:>7.1}",
                    layout.name(),
                    start.name(),
                    ratio(read),
                    ratio(written)
                );
            }
        }
    }
}
