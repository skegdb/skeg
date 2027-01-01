// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The memory a rebuild reserves before it starts covers what it then holds,
//! and does not count vectors it reads from disk.
//!
//! The heap is counted for the whole process, so this file is its own binary
//! whose tests run in turn, under one lock.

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

static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
fn a_part_flush_reserves_the_records_of_the_deletes_it_leaves() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (dim, rows, part) = (8, 200_u64, 64_usize);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(&dir, dim, 64, QuantKind::TurboQuant { bits: 2 })
            .unwrap();
    idx.set_auto_flush(false);
    put(&mut idx, dim, 0..200_000);
    for id in rows..200_000 {
        idx.delete(id).unwrap();
    }
    let reserved = idx.flush_working_set_bytes(part, rows as usize, 0) as usize;
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let job = idx.flush_begin_at_most(part).unwrap().unwrap();
    let built = job.build(&dir).unwrap();
    let build = PEAK.load(Ordering::SeqCst) - before;
    assert!(build <= reserved, "held {build}, reserved {reserved}");
    idx.flush_finish(built).unwrap().expect_clean();
}

#[test]
fn a_part_flush_copies_none_of_the_rows_it_leaves() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (dim, rows, part) = (1024, 8000_u64, 64_usize);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(&dir, dim, 64, QuantKind::TurboQuant { bits: 2 })
            .unwrap();
    idx.set_auto_flush(false);
    put(&mut idx, dim, 0..rows);
    let left = (rows as usize - part) * dim * 4;

    let reserved = idx.flush_working_set_bytes(part, rows as usize, 0) as usize;
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let job = idx.flush_begin_at_most(part).unwrap().unwrap();
    let built = job.build(&dir).unwrap();
    // The job writes the log of the rows left.
    let build = PEAK.load(Ordering::SeqCst) - before;
    assert!(build <= reserved, "held {build}, reserved {reserved}");
    // The end alone.
    let end = LIVE.load(Ordering::SeqCst);
    PEAK.store(end, Ordering::SeqCst);
    idx.flush_finish(built).unwrap().expect_clean();
    let finish = PEAK.load(Ordering::SeqCst) - end;
    assert!(
        finish < left / 8,
        "the end held {finish}, the rows left {left}"
    );
    assert!(end - before + finish <= reserved, "reserved {reserved}");
    // Nor is any of them asked for: more rows left cost their record alone.
    let more = idx.flush_working_set_bytes(part, 1 << 20, 0);
    let most = idx.flush_working_set_bytes(part, 1 << 21, 0);
    assert!(
        most - more < (dim as u64 * 4 / 8) << 20,
        "{more} then {most}"
    );

    // Every row left is in the log that was written.
    drop(idx);
    let idx = DiskVamanaIndex::open(&dir).unwrap();
    assert_eq!(idx.live_ids().len(), rows as usize);
    assert_eq!(idx.delta_len(), rows as usize - part);
}

/// The rows a flush or a fold takes are the delta's own, counted there: one
/// more of them costs its links and its code, never a second vector.
#[test]
fn a_job_reserves_no_vector_of_the_rows_it_shares() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Past the rows a tier encodes at once and the writes a fold's finish
    // expects: neither grows further.
    let (dim, few) = (512, 8192_u64);
    let tmp = tempfile::tempdir().unwrap();
    let tier = QuantKind::TurboQuant { bits: 2 };
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(&tmp.path().join("v"), dim, 64, tier).unwrap();
    idx.set_auto_flush(false);
    let kinds = [MaintenanceKind::Flush, MaintenanceKind::Consolidate];
    put(&mut idx, dim, 0..few);
    let before = kinds.map(|k| idx.maintenance_working_set_bytes(k));
    put(&mut idx, dim, few..2 * few);
    for (kind, before) in kinds.into_iter().zip(before) {
        let row = (idx.maintenance_working_set_bytes(kind) - before) / few;
        assert!(row < dim as u64 * 4, "{kind:?}: {row} bytes for each row");
    }
}

/// A row deleted or written again while a job holds it stays in memory, and
/// in what the index says it holds, until the job ends.
#[test]
fn rows_kept_alive_by_a_job_stay_counted_until_it_ends() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (dim, rows) = (1024, 400_u64);
    let vectors = rows as usize * dim * 4;
    let tier = QuantKind::TurboQuant { bits: 2 };
    let open = |dir: &std::path::Path| {
        let mut idx = DiskVamanaIndex::create_empty_with_tier(dir, dim, 64, tier).unwrap();
        idx.set_auto_flush(false);
        put(&mut idx, dim, 0..rows);
        idx
    };
    let holds = |idx: &DiskVamanaIndex, vectors: usize, what: &str| {
        let counted = idx.resident_bytes();
        assert!(counted >= vectors, "{what}: {counted} of {vectors}");
    };
    let freed = |idx: &DiskVamanaIndex, vectors: usize, what: &str| {
        let counted = idx.resident_bytes();
        assert!(counted < vectors + vectors / 4, "{what}: {counted} left");
    };
    for again in [false, true] {
        let write = |idx: &mut DiskVamanaIndex| {
            if again {
                put(idx, dim, 0..rows);
            } else {
                for id in 0..rows {
                    idx.delete(id).unwrap();
                }
            }
        };
        let live = if again { vectors } else { 0 };

        let tmp = tempfile::tempdir().unwrap();
        let mut idx = open(&tmp.path().join("v"));
        let job = idx.flush_begin().unwrap().unwrap();
        write(&mut idx);
        holds(&idx, live + vectors, "flush");
        drop(job);

        let tmp = tempfile::tempdir().unwrap();
        let mut idx = open(&tmp.path().join("v"));
        let job = idx.consolidate_begin().unwrap().unwrap();
        write(&mut idx);
        holds(&idx, live + vectors, "fold");
        drop(job);
        freed(&idx, live.max(vectors / 4), "fold");
    }

    // A flush whose rows a fold publishes meanwhile, then stopped.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = open(&dir);
    let flush = idx.flush_begin().unwrap().unwrap();
    let fold = idx.consolidate_begin().unwrap().unwrap();
    idx.consolidate_finish(fold.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    holds(&idx, vectors, "flush after a fold");
    drop(flush);
    freed(&idx, vectors / 2, "flush after a fold");

    // A fold whose rows a flush begun earlier publishes meanwhile.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = open(&dir);
    let flush = idx.flush_begin().unwrap().unwrap();
    let fold = idx.consolidate_begin().unwrap().unwrap();
    idx.flush_finish(flush.build(&dir).unwrap())
        .unwrap()
        .expect_clean();
    holds(&idx, vectors, "fold after a flush");
    drop(fold);
    freed(&idx, vectors / 2, "fold after a flush");
    // The next job starts its own count.
    put(&mut idx, dim, 0..1);
    let next = idx.flush_begin().unwrap().unwrap();
    freed(&idx, vectors / 2, "the next flush");
    drop(next);

    // A flush dropped, its rows written again while a fold holds them.
    let tmp = tempfile::tempdir().unwrap();
    let mut idx = open(&tmp.path().join("v"));
    let flush = idx.flush_begin().unwrap().unwrap();
    let fold = idx.consolidate_begin().unwrap().unwrap();
    put(&mut idx, dim, 0..rows);
    drop(flush);
    let next = idx.flush_begin().unwrap().unwrap();
    holds(&idx, 2 * vectors, "fold after a dropped flush");
    drop((fold, next));
}

#[test]
fn a_rebuild_reserves_what_it_holds_and_no_vectors() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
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
    // A build from nothing holds a byte per dimension to compare rows by.
    assert!(
        row > dim as u64,
        "{row} bytes reserved for each row, less than its codes"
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
