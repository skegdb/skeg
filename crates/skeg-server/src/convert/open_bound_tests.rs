// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! An index's open, at its known tier, against the heap the open really
//! holds at its peak: for each disk tier a store can write, small and large
//! dims, a base, runs and a WAL of inserts and deletes, the TurboQuant cache
//! present and removed, read-only and writable, each placement. Peaks are
//! the process's, so one test at a time:
//!
//! `cargo test -p skeg-server --lib convert::open_bound_tests -- --include-ignored --test-threads=1`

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

fn flush(idx: &mut DiskVamanaIndex, dir: &std::path::Path, limit: usize) {
    while let Some(job) = idx.flush_begin_at_most(limit).unwrap() {
        let built = job.build(dir).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
    }
}

/// The shapes a store leaves: rows only in the WAL; runs of at most 1024
/// rows (as a conversion leaves them) under a WAL of inserts and deletes; a
/// base folded from runs, a run over it, and a WAL.
fn shape(dir: &std::path::Path, dim: usize, tier: QuantKind, what: &str) {
    let mut idx = DiskVamanaIndex::create_empty_placed(dir, dim, 64, tier, PLACEMENTS[0]).unwrap();
    idx.set_auto_flush(false);
    let insert = |idx: &mut DiskVamanaIndex, ids: std::ops::Range<u64>| {
        for id in ids {
            idx.insert(id, &row(id, dim)).unwrap();
        }
    };
    match what {
        "a WAL" => insert(&mut idx, 0..1500),
        "runs and a WAL" => {
            insert(&mut idx, 0..3000);
            flush(&mut idx, dir, 1024);
            insert(&mut idx, 3000..3500);
            for id in (0..3000).step_by(7) {
                assert!(idx.delete(id).unwrap());
            }
        }
        "a base, a run and a WAL" => {
            insert(&mut idx, 0..2500);
            flush(&mut idx, dir, 1024);
            if let Some(job) = idx.consolidate_begin().unwrap() {
                let built = job.build(dir).unwrap();
                let _ = idx.consolidate_finish(built).unwrap();
            }
            insert(&mut idx, 2500..3200);
            flush(&mut idx, dir, 1024);
            insert(&mut idx, 3200..3400);
            for id in (0..3200).step_by(5) {
                assert!(idx.delete(id).unwrap());
            }
        }
        other => unreachable!("{other}"),
    }
}

fn remove_tier_caches(dir: &std::path::Path) {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        for e in std::fs::read_dir(&at).unwrap() {
            let e = e.unwrap();
            if e.file_type().unwrap().is_dir() {
                stack.push(e.path());
            } else if e.file_name() == "tier.cache.bin" {
                std::fs::remove_file(e.path()).unwrap();
            }
        }
    }
}

/// The heap one open held at its peak over what was live before it, less
/// what its row caches took from the query cache's own budget.
fn open(dir: &std::path::Path, tier: QuantKind, placement: Placement, read_only: bool) -> u64 {
    let base = process_live_bytes();
    process_reset_peak();
    let opener = if read_only {
        DiskVamanaIndex::open_with_tier_full_read_only
    } else {
        DiskVamanaIndex::open_with_tier_full
    };
    let idx = opener(dir, tier, placement.mmap_tier, placement.mmap_graph).unwrap();
    let cache = idx.memory_breakdown().query_cache_heap;
    let held = process_peak_bytes().saturating_sub(base) as u64;
    drop(idx);
    held.saturating_sub(cache)
}

#[test]
#[ignore = "process peaks: cargo test -p skeg-server --lib convert::open_bound_tests -- --include-ignored --test-threads=1"]
fn an_open_at_its_known_tier_holds_no_more_than_its_bound() {
    let mut wrong = Vec::new();
    for &dim in &[32usize, 256, 768] {
        for tier in TIERS {
            for what in ["a WAL", "runs and a WAL", "a base, a run and a WAL"] {
                let d = tempfile::TempDir::new().unwrap();
                shape(d.path(), dim, tier, what);
                // Read-only opens change nothing; a writable one may write
                // the cache a removed one is taken from again.
                for cached in [true, false] {
                    for read_only in [true, false] {
                        for placement in PLACEMENTS {
                            if !cached {
                                remove_tier_caches(d.path());
                            }
                            let bound = skeg_vector::open_heap_bound_for(d.path(), tier).unwrap();
                            let peak = open(d.path(), tier, placement, read_only);
                            let label = format!(
                                "{tier:?} dim={dim} {what} cached={cached} {placement:?} read_only={read_only}"
                            );
                            println!(
                                "OPEN-BOUND {label} peak={peak} bound={bound} ratio={:.2}",
                                bound as f64 / peak.max(1) as f64
                            );
                            if peak > bound {
                                wrong.push(format!(
                                    "{label}: a peak of {peak} B over a bound of {bound} B"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Shapes where one term of the bound leads the open's peak: many runs
/// kept side by side (int8 at dim 768: their sum, not the largest), one
/// large base at a small dim (its graph file, read whole), and a
/// `TurboQuant` segment beside a stale cache larger than it (read whole,
/// then refused).
#[test]
#[ignore = "process peaks: cargo test -p skeg-server --lib convert::open_bound_tests -- --include-ignored --test-threads=1"]
fn an_open_whose_peak_one_term_leads_holds_no_more_than_its_bound() {
    let mut wrong = Vec::new();
    let cases: [(&str, usize, QuantKind); 3] = [
        ("eight runs", 768, QuantKind::Int8),
        ("one large base", 32, QuantKind::Int8),
        ("a stale cache", 32, QuantKind::TurboQuant { bits: 2 }),
    ];
    for (what, dim, tier) in cases {
        for read_only in [true, false] {
            let d = tempfile::TempDir::new().unwrap();
            let mut idx =
                DiskVamanaIndex::create_empty_placed(d.path(), dim, 64, tier, PLACEMENTS[0])
                    .unwrap();
            idx.set_auto_flush(false);
            let rows: u64 = match what {
                "eight runs" => 8 * 1024,
                "one large base" => 8192,
                _ => 512,
            };
            for id in 0..rows {
                idx.insert(id, &row(id, dim)).unwrap();
            }
            flush(&mut idx, d.path(), 1024);
            if what != "eight runs"
                && let Some(job) = idx.consolidate_begin().unwrap()
            {
                let built = job.build(d.path()).unwrap();
                let _ = idx.consolidate_finish(built).unwrap();
            }
            drop(idx);
            if what == "a stale cache" {
                stale_caches(d.path(), 16 << 20);
            }
            let bound = skeg_vector::open_heap_bound_for(d.path(), tier).unwrap();
            let peak = open(d.path(), tier, PLACEMENTS[0], read_only);
            let label = format!("{tier:?} dim={dim} {what} read_only={read_only}");
            println!(
                "OPEN-BOUND {label} peak={peak} bound={bound} ratio={:.2}",
                bound as f64 / peak.max(1) as f64
            );
            if peak > bound {
                wrong.push(format!(
                    "{label}: a peak of {peak} B over a bound of {bound} B"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Every segment's tier cache replaced by `len` bytes no open accepts.
fn stale_caches(dir: &std::path::Path, len: usize) {
    let mut stack = vec![dir.to_path_buf()];
    let mut found = 0;
    while let Some(at) = stack.pop() {
        for e in std::fs::read_dir(&at).unwrap() {
            let e = e.unwrap();
            if e.file_type().unwrap().is_dir() {
                stack.push(e.path());
            } else if e.file_name() == "tier.cache.bin" {
                std::fs::write(e.path(), vec![0u8; len]).unwrap();
                found += 1;
            }
        }
    }
    assert!(found > 0, "no tier cache to make stale");
}

/// A tier the bound does not qualify keeps the bound from the files alone.
#[test]
fn an_unqualified_tier_keeps_the_files_bound() {
    let d = tempfile::TempDir::new().unwrap();
    shape(d.path(), 32, QuantKind::Int8, "runs and a WAL");
    let files = skeg_vector::open_heap_bound(d.path()).unwrap();
    for tier in [
        QuantKind::Pq { m: 8, k: 16 },
        QuantKind::F32,
        QuantKind::Binary,
    ] {
        assert_eq!(
            skeg_vector::open_heap_bound_for(d.path(), tier).unwrap(),
            files,
            "{tier:?}"
        );
    }
}
