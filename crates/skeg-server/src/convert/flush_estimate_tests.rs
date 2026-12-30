// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The flush's estimate against the heap one flush really holds, at its
//! peak over begin, build, reopen and finish, rows written while it builds
//! (rewritten by its finish into the WAL): for each disk tier a store can
//! write, small and large dims, each placement, a global pool of one
//! worker and of many, a begin limited to part of the delta, and the rows
//! a dropped job gives back. Peaks are the process's, so one test at a time:
//!
//! `cargo test -p skeg-server --lib convert::flush_estimate_tests -- --include-ignored --test-threads=1`

use crate::counting_allocator::{process_live_bytes, process_peak_bytes, process_reset_peak};
use skeg_vector::{DiskVamanaIndex, Placement, QuantKind};

const TIERS: [QuantKind; 4] = [
    QuantKind::Int8,
    QuantKind::TurboQuant { bits: 1 },
    QuantKind::TurboQuant { bits: 2 },
    QuantKind::TurboQuant { bits: 4 },
];
const PLACEMENTS: [Placement; 3] = [
    Placement {
        mmap_tier: false,
        mmap_graph: false,
    },
    Placement {
        mmap_tier: true,
        mmap_graph: false,
    },
    Placement {
        mmap_tier: false,
        mmap_graph: true,
    },
];

fn row(id: u64, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|i| ((id as usize * 31 + i) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

fn index(
    dir: &std::path::Path,
    dim: usize,
    tier: QuantKind,
    placement: Placement,
    rows: std::ops::Range<u64>,
) -> DiskVamanaIndex {
    let mut idx = DiskVamanaIndex::create_empty_placed(dir, dim, 64, tier, placement).unwrap();
    idx.set_auto_flush(false);
    for id in rows {
        idx.insert(id, &row(id, dim)).unwrap();
    }
    idx
}

/// One flush of at most `limit` rows, the rows `during` written and the
/// ids `deleted` deleted while it builds: the heap it held at its peak over
/// what was live before it, less what those writes hold in the delta and
/// the tombstones and what the new run's row cache took from the query
/// cache's own budget, and the estimate taken before its begin.
fn flush(
    idx: &mut DiskVamanaIndex,
    dir: &std::path::Path,
    limit: usize,
    during: std::ops::Range<u64>,
    deleted: std::ops::Range<u64>,
) -> (u64, u64) {
    let estimate = idx.flush_working_set_bytes(
        limit,
        during.end.saturating_sub(during.start) as usize,
        deleted.end.saturating_sub(deleted.start) as usize,
    );
    let dim = idx.dim();
    let cached = idx.memory_breakdown().query_cache_heap;
    let base = process_live_bytes();
    process_reset_peak();
    let job = idx
        .flush_begin_at_most(limit)
        .unwrap()
        .expect("rows to flush");
    let before = process_live_bytes();
    for id in during {
        idx.insert(id, &row(id, dim)).unwrap();
    }
    for id in deleted {
        assert!(idx.delete(id).unwrap(), "{id} deleted");
    }
    let written = process_live_bytes().saturating_sub(before);
    let built = job.build(dir).unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    let cache = idx
        .memory_breakdown()
        .query_cache_heap
        .saturating_sub(cached);
    let held = process_peak_bytes()
        .saturating_sub(base)
        .saturating_sub(written) as u64;
    (held.saturating_sub(cache), estimate)
}

fn check(what: &str, peak: u64, estimate: u64) {
    println!(
        "FLUSH-ESTIMATE {what} peak={peak} estimate={estimate} ratio={:.2}",
        estimate as f64 / peak.max(1) as f64
    );
    assert!(
        estimate >= peak,
        "{what}: a peak of {peak} B over an estimate of {estimate} B"
    );
}

#[test]
#[ignore = "process peaks: cargo test -p skeg-server --lib convert::flush_estimate_tests -- --include-ignored --test-threads=1"]
fn a_flush_holds_no_more_than_its_estimate() {
    for &dim in &[32usize, 256, 768] {
        for tier in TIERS {
            for placement in PLACEMENTS {
                for threads in [1usize, 16] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let d = tempfile::TempDir::new().unwrap();
                    let dir = d.path().join("vindex-docs");
                    let mut idx = index(&dir, dim, tier, placement, 0..1024);
                    let (peak, estimate) =
                        pool.install(|| flush(&mut idx, &dir, usize::MAX, 0..0, 0..0));
                    check(
                        &format!("whole dim={dim} tier={tier:?} {placement:?} threads={threads}"),
                        peak,
                        estimate,
                    );
                    for id in 1024..2048 {
                        idx.insert(id, &row(id, dim)).unwrap();
                    }
                    let (peak, estimate) =
                        pool.install(|| flush(&mut idx, &dir, 1024, 2048..3072, 0..0));
                    check(
                        &format!("written dim={dim} tier={tier:?} {placement:?} threads={threads}"),
                        peak,
                        estimate,
                    );
                }
            }
        }
    }
}

/// Part of the delta: the begin takes `limit` rows through staging tables
/// of its own and leaves the rest; the run holds no more than the limit.
#[test]
#[ignore = "process peaks: cargo test -p skeg-server --lib convert::flush_estimate_tests -- --include-ignored --test-threads=1"]
fn a_limited_flush_takes_no_more_than_its_limit_and_holds_no_more_than_its_estimate() {
    for tier in TIERS {
        let d = tempfile::TempDir::new().unwrap();
        let dir = d.path().join("vindex-docs");
        let mut idx = index(&dir, 256, tier, PLACEMENTS[0], 0..1500);
        let (peak, estimate) = flush(&mut idx, &dir, 1024, 0..0, 0..0);
        check(&format!("limited tier={tier:?}"), peak, estimate);
        assert_eq!(idx.run_rows(), 1024, "{tier:?}");
        assert_eq!(idx.delta_len(), 1500 - 1024, "{tier:?}");
    }
}

/// A job dropped after its begin: its rows come back at the next begin
/// with the rows written since, and the estimate taken before that begin
/// covers both, within the limit.
#[test]
#[ignore = "process peaks: cargo test -p skeg-server --lib convert::flush_estimate_tests -- --include-ignored --test-threads=1"]
fn the_rows_of_a_dropped_flush_are_flushed_within_the_limit_and_the_estimate() {
    for tier in TIERS {
        let d = tempfile::TempDir::new().unwrap();
        let dir = d.path().join("vindex-docs");
        let mut idx = index(&dir, 256, tier, PLACEMENTS[0], 0..1024);
        drop(
            idx.flush_begin_at_most(1024)
                .unwrap()
                .expect("rows to flush"),
        );
        assert_eq!(idx.delta_len(), 0, "the dropped job's rows are staged");
        for id in 1024..1100 {
            idx.insert(id, &row(id, 256)).unwrap();
        }
        let (peak, estimate) = flush(&mut idx, &dir, 1024, 0..0, 0..0);
        check(&format!("dropped tier={tier:?}"), peak, estimate);
        assert_eq!(idx.run_rows(), 1024, "{tier:?}");
        assert_eq!(idx.delta_len(), 1100 - 1024, "{tier:?}");
    }
}

/// A small flush and many rows written while it builds: its finish, which
/// rewrites them into the WAL beside the run, is its peak.
#[test]
#[ignore = "process peaks: cargo test -p skeg-server --lib convert::flush_estimate_tests -- --include-ignored --test-threads=1"]
fn a_small_flush_finishing_over_a_large_delta_holds_no_more_than_its_estimate() {
    for tier in TIERS {
        let d = tempfile::TempDir::new().unwrap();
        let dir = d.path().join("vindex-docs");
        let mut idx = index(&dir, 256, tier, PLACEMENTS[0], 0..256);
        let (peak, estimate) = flush(&mut idx, &dir, 256, 256..4352, 0..0);
        check(&format!("finish tier={tier:?}"), peak, estimate);
    }
}

/// A small flush and many rows of an earlier run deleted while it builds:
/// its finish, which rewrites their tombstones into the WAL beside the
/// run, is its peak.
#[test]
#[ignore = "process peaks: cargo test -p skeg-server --lib convert::flush_estimate_tests -- --include-ignored --test-threads=1"]
fn a_small_flush_finishing_over_many_tombstones_holds_no_more_than_its_estimate() {
    const RUN: u64 = 32_768;
    for tier in TIERS {
        let d = tempfile::TempDir::new().unwrap();
        let dir = d.path().join("vindex-docs");
        let mut idx = index(&dir, 32, tier, PLACEMENTS[0], 0..RUN);
        let built = idx
            .flush_begin()
            .unwrap()
            .expect("rows to flush")
            .build(&dir)
            .unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        for id in RUN..RUN + 256 {
            idx.insert(id, &row(id, 32)).unwrap();
        }
        let (peak, estimate) = flush(&mut idx, &dir, 256, 0..0, 0..RUN);
        check(&format!("tombstones tier={tier:?}"), peak, estimate);
        assert_eq!(idx.tombstone_count(), RUN as usize, "{tier:?}");
    }
}

/// At a flush's rows and at large dimensions, where the blocks the codes are
/// made from are cut by bytes and not by rows.
#[test]
#[ignore = "process peaks: cargo test -p skeg-server --lib convert::flush_estimate_tests -- --include-ignored --test-threads=1"]
fn a_flush_at_large_dimensions_holds_no_more_than_its_estimate_and_near_it() {
    for (dim, tier) in [
        (1024, QuantKind::TurboQuant { bits: 2 }),
        (3072, QuantKind::TurboQuant { bits: 4 }),
        (3072, QuantKind::TurboQuant { bits: 1 }),
        (3072, QuantKind::Int8),
    ] {
        let d = tempfile::TempDir::new().unwrap();
        let dir = d.path().join("vindex-docs");
        let mut idx = index(&dir, dim, tier, PLACEMENTS[0], 0..4096);
        let (peak, estimate) = flush(&mut idx, &dir, usize::MAX, 0..0, 0..0);
        check(&format!("large dim={dim} tier={tier:?}"), peak, estimate);
        assert!(
            peak < (4096 * dim * 4) as u64,
            "{dim} {tier:?}: {peak} held, as much as the vectors"
        );
        assert!(
            estimate < 2 * peak,
            "{dim} {tier:?}: {estimate} asked for a peak of {peak}"
        );
    }
}
