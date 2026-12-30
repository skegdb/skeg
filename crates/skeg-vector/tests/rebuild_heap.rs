// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a rebuild holds on the heap above the index it rebuilds, at its
//! highest: one editable graph, never a second one beside it.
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
        // A resize is counted by its difference: the system resizes a large
        // block in place.
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        add(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

const DIM: usize = 8;
const ROWS: u64 = 6000;
/// One row of a graph being edited: its degree and room for 64 links.
const EDITABLE: usize = 260;

fn put(idx: &mut DiskVamanaIndex, ids: std::ops::Range<u64>) {
    for id in ids {
        let mut x = id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let v: Vec<f32> = (0..DIM)
            .map(|_| {
                x ^= x >> 29;
                x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        idx.insert(id, &v).unwrap();
    }
}

/// What was live each time the engine asked for freed memory to be returned.
static RETURNED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Run `f` and return what it held at its highest above what was live before
/// it, in bytes per row.
fn above<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let out = f();
    let held = PEAK.load(Ordering::SeqCst) - before;
    (out, held / ROWS as usize)
}

#[test]
fn a_rebuild_holds_one_editable_graph() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(&dir, DIM, 64, QuantKind::TurboQuant { bits: 2 })
            .unwrap();
    idx.set_auto_flush(false);
    skeg_vector::install_return_freed_memory(|| {
        let live = LIVE.load(Ordering::SeqCst);
        RETURNED.lock().unwrap().push(live);
    })
    .unwrap();
    let mut before = Vec::new();

    put(&mut idx, 0..ROWS);
    let job = idx.consolidate_begin().unwrap().unwrap();
    before.push(LIVE.load(Ordering::SeqCst));
    let (built, full) = above(|| job.build(&dir).unwrap());
    idx.consolidate_finish(built).unwrap().expect_clean();

    put(&mut idx, ROWS..ROWS + 200);
    let (job, fold_begin) = above(|| idx.consolidate_begin().unwrap().unwrap());
    before.push(LIVE.load(Ordering::SeqCst));
    let (built, fold) = above(|| job.build(&dir).unwrap());
    idx.consolidate_finish(built).unwrap().expect_clean();

    for id in 0..200 {
        idx.delete(id).unwrap();
    }
    let (job, patch_begin) = above(|| idx.delete_patch_begin().unwrap().unwrap());
    before.push(LIVE.load(Ordering::SeqCst));
    let (built, patch) = above(|| job.build(&dir).unwrap());
    idx.delete_patch_finish(built).unwrap().expect_clean();

    let reserved = idx.maintenance_working_set_bytes(MaintenanceKind::Ivf) as usize;
    let job = idx.ivf_begin(0, 8).unwrap().unwrap();
    let (_, router) = above(|| {
        let built = job.build().unwrap();
        idx.ivf_finish(built).unwrap().expect_clean();
    });

    let seen = format!(
        "bytes per row: full {full}, fold {fold_begin} + {fold}, delete patch {patch_begin} + {patch}, router {router}"
    );
    println!("{seen}");
    for begin in [fold_begin, patch_begin] {
        assert!(begin < EDITABLE / 2, "a begin copied the graph; {seen}");
    }
    for build in [full, fold, patch] {
        assert!(
            build < EDITABLE * 5 / 4,
            "a second graph at the peak; {seen}"
        );
    }

    assert!(
        router < DIM * 4,
        "the router read the rows onto the heap; {seen}"
    );
    assert!(
        router * ROWS as usize <= reserved,
        "{reserved} reserved; {seen}"
    );
    // Once per rebuild, and only when the graph it built is gone.
    let returned = RETURNED.lock().unwrap();
    assert_eq!(returned.len(), before.len());
    for (at, was) in returned.iter().zip(before) {
        let held = at.saturating_sub(was) / ROWS as usize;
        assert!(held < EDITABLE / 2, "{held} bytes per row still live");
    }
}
