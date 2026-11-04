// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_precision_loss)]
//! What the index itself costs in memory, counted rather than observed.
//!
//! The `mxbai_100k` bank reports the process's resident set, and that number
//! is mostly its own fixture: it loads the whole 1,723 MiB corpus into a
//! `Vec<f32>` and holds it for the run, so what `ps` reports is that vector
//! minus whatever the operating system decided to compress - which is why the
//! same build measured 1,111 MiB one round and 529 the next. Neither number
//! is about the index.
//!
//! This one drops the corpus before it measures, and counts bytes at the
//! allocator instead of asking the kernel what is resident. The same source
//! compiles against 0.7.2, so the two are measured the same way.
//!
//! `harness = false`, custom main.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use skeg_vector::{DiskVamanaIndex, QuantKind};

const N: usize = 100_000;
const QUERIES: usize = 1_000;
const DIM: usize = 1024;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Allocations at least this big are remembered by address, so that what is
/// still live at the end can be grouped by size. Below it they are counted
/// and no more: a million small allocations would cost more to track than the
/// question is worth, and the megabytes being chased here are not made of
/// them - the answer is checked against the plain total either way.
const TRACK_FROM: usize = 4096;

/// Live large allocations: address to size. Behind a mutex, and entered only
/// with `TRACKING` clear, because a map that allocates cannot be the thing
/// that records allocations.
static LARGE: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
}

fn track<R>(f: impl FnOnce(&mut HashMap<usize, usize>) -> R) -> Option<R> {
    TRACKING.with(|inside| {
        if inside.get() {
            return None;
        }
        inside.set(true);
        let mut held = LARGE.lock().ok()?;
        let map = held.get_or_insert_with(HashMap::new);
        let out = f(map);
        drop(held);
        inside.set(false);
        Some(out)
    })
}

/// Counts what is allocated and what the high-water mark was. Process-wide
/// and approximate at the edges (a racing thread can move both between the
/// add and the compare); this bank is single-threaded where it measures.
struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
            if layout.size() >= TRACK_FROM {
                track(|map| map.insert(p as usize, layout.size()));
            }
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        if layout.size() >= TRACK_FROM {
            track(|map| map.remove(&(ptr as usize)));
        }
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            let live = LIVE.load(Ordering::Relaxed) + new_size - layout.size();
            LIVE.store(live, Ordering::Relaxed);
            PEAK.fetch_max(live, Ordering::Relaxed);
            if layout.size() >= TRACK_FROM {
                track(|map| map.remove(&(ptr as usize)));
            }
            if new_size >= TRACK_FROM {
                track(|map| map.insert(p as usize, new_size));
            }
        }
        p
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn live_mib() -> f64 {
    LIVE.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
}

fn peak_mib() -> f64 {
    PEAK.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
}

fn reset_peak() {
    PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// The corpus, in the same minimal `.npy` reading the other bank uses.
fn load_npy(path: &str) -> Option<(Vec<f32>, usize, usize)> {
    let bytes = std::fs::read(path).ok()?;
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + header_len]).ok()?;
    let shape = header.split("'shape': (").nth(1)?.split(')').next()?;
    let mut dims = shape
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok());
    let rows = dims.next()?;
    let cols = dims.next()?;
    let start = 10 + header_len;
    let floats = (bytes.len() - start) / 4;
    let mut data = Vec::with_capacity(floats);
    for chunk in bytes[start..].chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Some((data, rows, cols))
}

fn main() {
    let corpus = std::env::var("SKEG_CORPUS").expect("SKEG_CORPUS: path to the corpus .npy");
    let Some((data, rows, cols)) = load_npy(&corpus) else {
        eprintln!("corpus not readable at {corpus}");
        return;
    };
    assert_eq!(cols, DIM);
    assert!(rows >= N + QUERIES, "corpus holds {rows} vectors");

    let dir: PathBuf = std::env::var("MXBAI_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("mxbai-index-memory"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tier = QuantKind::TurboQuant { bits: 2 };

    // The queries are copied out so the corpus can go before anything is
    // measured: 1,000 vectors, 3.9 MiB, and they are counted like everything
    // else - the report says how much of the total they are.
    let queries: Vec<Vec<f32>> = (0..QUERIES)
        .map(|q| data[(N + q) * DIM..(N + q + 1) * DIM].to_vec())
        .collect();
    let queries_mib = (QUERIES * DIM * 4) as f64 / (1024.0 * 1024.0);

    {
        let mut idx = DiskVamanaIndex::create_empty_with_tier(&dir, DIM, 300, tier).unwrap();
        for id in 0..N {
            idx.insert(id as u64, &data[id * DIM..(id + 1) * DIM])
                .unwrap();
        }
        let _ = idx.consolidate().unwrap();
    }
    // Everything the bank itself was holding, gone before a number is taken.
    drop(data);
    let base = live_mib();

    let idx = DiskVamanaIndex::open_with_tier(&dir, tier).unwrap();
    let opened = live_mib();

    reset_peak();
    let at = Instant::now();
    // Repeat the sweep to tell a pool from a leak: what is held after one
    // pass and after several is the same number for the first, and is not
    // for the second.
    let rounds: usize = std::env::var("SKEG_MEM_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    for _ in 0..rounds {
        for l in [64usize, 128, 256] {
            for q in &queries {
                let _ = idx.search_with_l(q, 10, l).unwrap();
            }
        }
    }
    let served = at.elapsed().as_secs_f64();
    let after = live_mib();
    let peak = peak_mib();

    println!(
        "index memory, {N} vectors, dim {DIM}, tq2, {QUERIES} queries x 3 values of L x {rounds}"
    );
    println!(
        "  held before the index is opened  {base:>9.1} MiB  (of which the queries are {queries_mib:.1})"
    );
    println!("  held with the index open         {opened:>9.1} MiB");
    println!("  held after the queries           {after:>9.1} MiB");
    println!("  peak while serving them          {peak:>9.1} MiB");
    println!(
        "  the index itself                 {:>9.1} MiB",
        opened - base
    );
    println!("  searching took                   {served:>9.1} s");

    // What is still held, by size: a difference of megabytes is a shape, and
    // a shape is a place to look.
    let mut by_size: Vec<(usize, usize, usize)> = {
        let mut counted: HashMap<usize, (usize, usize)> = HashMap::new();
        track(|map| {
            for size in map.values() {
                let entry = counted.entry(*size).or_insert((0, 0));
                entry.0 += 1;
                entry.1 += *size;
            }
        });
        counted
            .into_iter()
            .map(|(size, (count, total))| (total, size, count))
            .collect()
    };
    by_size.sort_unstable_by_key(|&(total, _, _)| std::cmp::Reverse(total));
    let tracked: usize = by_size.iter().map(|(total, _, _)| total).sum();
    println!(
        "  live allocations of {TRACK_FROM} bytes or more: {:.1} MiB of the {after:.1} held",
        tracked as f64 / (1024.0 * 1024.0)
    );
    for (total, size, count) in by_size.iter().take(12) {
        println!(
            "    {:>9.2} MiB  {count:>7} x {size:>9} B",
            *total as f64 / (1024.0 * 1024.0)
        );
    }
}
