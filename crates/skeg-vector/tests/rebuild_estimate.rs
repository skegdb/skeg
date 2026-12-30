// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The memory a rebuild reserves before it starts covers what it then holds,
//! and does not count vectors it reads from disk.
//!
//! The heap is counted for the whole process, so this file is its own binary
//! with one test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use skeg_vector::{DiskVamanaIndex, MaintenanceKind, QuantKind};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn add(bytes: usize) {
    let now = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: every call goes to `System` unchanged; only counters are added.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        add(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // Both blocks are live while the contents move.
        add(new_size);
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

const ROWS: u64 = 900;

fn put(idx: &mut DiskVamanaIndex, dim: usize, ids: std::ops::Range<u64>) {
    for id in ids {
        let mut x = id.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let v: Vec<f32> = (0..dim)
            .map(|_| {
                x ^= x >> 29;
                x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        idx.insert(id, &v).unwrap();
    }
}

fn flush(idx: &mut DiskVamanaIndex, dir: &std::path::Path) {
    let job = idx.flush_begin().unwrap().unwrap();
    idx.flush_finish(job.build(dir).unwrap())
        .unwrap()
        .expect_clean();
}

/// Run a job of `kind` and check its reservation against the most it held,
/// its begin and finish included.
fn covered(
    idx: &mut DiskVamanaIndex,
    what: &str,
    kind: MaintenanceKind,
    run: impl FnOnce(&mut DiskVamanaIndex),
) {
    let reserved = idx.maintenance_working_set_bytes(kind) as usize;
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    run(idx);
    let held = PEAK.load(Ordering::SeqCst) - before;
    println!("{what}: held {held}, reserved {reserved}");
    assert!(
        held <= reserved,
        "{what}: held {held}, reserved only {reserved}"
    );
}

#[test]
fn a_rebuild_reserves_what_it_holds_and_no_vectors() {
    // What one more row adds: its links and its code, never its vector.
    let dim = 1024;
    let tmp = tempfile::tempdir().unwrap();
    let idx = DiskVamanaIndex::create_empty_with_tier(
        &tmp.path().join("v"),
        dim,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    // Powers of two, where the hash tables grow in step with the rows.
    let (few, many) = (1 << 16, 1 << 18);
    let row = (idx.rewrite_working_set_bytes(many) - idx.rewrite_working_set_bytes(few))
        / (many - few) as u64;
    assert!(
        row < (dim * 4) as u64,
        "{row} bytes reserved for each row, more than its vector"
    );

    let tiers = [
        QuantKind::TurboQuant { bits: 2 },
        QuantKind::TurboQuant { bits: 4 },
        QuantKind::Int8,
    ];
    for (dim, tier) in [8, 96].into_iter().flat_map(|d| tiers.map(|t| (d, t))) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("v");
        let mut idx = DiskVamanaIndex::create_empty_with_tier(&dir, dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        let name = |job: &str| format!("{job}, dim {dim}, {tier:?}");

        for part in 0..3 {
            put(&mut idx, dim, part * ROWS / 3..(part + 1) * ROWS / 3);
            covered(&mut idx, &name("flush"), MaintenanceKind::Flush, |idx| {
                flush(idx, &dir)
            });
        }
        covered(
            &mut idx,
            &name("runs merge"),
            MaintenanceKind::RunsMerge,
            |idx| {
                let job = idx.merge_runs_begin().unwrap().unwrap();
                let built = job.build(&dir).unwrap();
                idx.merge_runs_finish(built).unwrap().expect_clean();
            },
        );
        let consolidate = |idx: &mut DiskVamanaIndex| {
            let job = idx.consolidate_begin().unwrap().unwrap();
            let built = job.build(&dir).unwrap();
            idx.consolidate_finish(built).unwrap().expect_clean();
        };
        covered(
            &mut idx,
            &name("full fold"),
            MaintenanceKind::Consolidate,
            consolidate,
        );
        put(&mut idx, dim, ROWS..ROWS + 200);
        flush(&mut idx, &dir);
        put(&mut idx, dim, ROWS + 200..ROWS + 400);
        covered(
            &mut idx,
            &name("fold"),
            MaintenanceKind::Consolidate,
            consolidate,
        );
        put(&mut idx, dim, ROWS + 400..ROWS + 600);
        flush(&mut idx, &dir);
        for id in 0..100 {
            idx.delete(id).unwrap();
        }
        covered(
            &mut idx,
            &name("delete patch"),
            MaintenanceKind::DeletePatch,
            |idx| {
                let job = idx.delete_patch_begin().unwrap().unwrap();
                let built = job.build(&dir).unwrap();
                idx.delete_patch_finish(built).unwrap().expect_clean();
            },
        );
    }
}
