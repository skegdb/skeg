// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_precision_loss)]
// Workload helpers are compiled for review, but only the special build runs them.
#![cfg_attr(not(skeg_rerank_bench), allow(dead_code))]
//! What the re-rank row cache buys, and where it buys nothing.
//!
//! The cache holds f32 rows the re-rank read, keyed by row, direct-mapped. It
//! pays only when a row is read again, so the thing to vary is not `k` but
//! WHICH ROWS a query touches: queries that repeat, queries that cluster near
//! each other, and queries spread over the corpus. The width of the re-rank
//! (`k`, `L`) changes how many rows each query asks for, so it varies too.
//!
//! Two states are reported separately, because they answer different
//! questions: the FIRST pass after the index is opened, where the cache is
//! initially empty (but may hit within that pass), and the steady state afterwards.
//!
//! The budget itself comes from `SKEG_RERANK_CACHE_MB`, read once by the
//! library at segment open. Paired rounds inject it privately without changing
//! the environment; ordinary cells use the externally supplied budget.
//!
//! What this bank does NOT control is the operating system's own page cache:
//! the vectors file is warm here. A read the OS answers from RAM is cheap
//! whether or not skeg cached the row. This does not establish cold-I/O performance.
//!
//! Private test-only benchmark; no public configuration API.

#[cfg(skeg_rerank_bench)]
use std::path::PathBuf;
use std::time::Instant;

use crate::{DiskVamanaIndex, QuantKind};
use skeg_telemetry::Counter;

const N: usize = 100_000;
const DIM: usize = 1024;
/// Queries per measured pass, whatever shape they take.
const QUERIES: usize = 1_000;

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
    let mut data = Vec::with_capacity((bytes.len() - start) / 4);
    for chunk in bytes[start..].chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Some((data, rows, cols))
}

/// The query sets, each `QUERIES` long and each touching rows differently.
fn shapes(data: &[f32], rows: usize) -> Vec<(&'static str, Vec<Vec<f32>>)> {
    let vector = |i: usize| data[i * DIM..(i + 1) * DIM].to_vec();
    let spare = rows - N;
    assert!(
        spare >= QUERIES,
        "corpus has {spare} vectors past the index"
    );

    // Spread: every query is a different unseen vector.
    let spread: Vec<Vec<f32>> = (0..QUERIES).map(|q| vector(N + q)).collect();

    // Repeated: a hundred queries asked ten times each, the shape a cache
    // cannot fail to help if it helps at all.
    let repeated: Vec<Vec<f32>> = (0..QUERIES).map(|q| vector(N + (q % 100))).collect();

    // Clustered: a hundred centres, each with nine near-duplicates - a
    // coordinate nudged - so the answers overlap without the queries being
    // equal. This is what a real workload looks like when it is not uniform.
    let mut clustered = Vec::with_capacity(QUERIES);
    for q in 0..QUERIES {
        let mut v = vector(N + (q % 100));
        if q >= 100 {
            let at = (q * 37) % DIM;
            v[at] += 0.02 * ((q % 9) as f32 + 1.0);
        }
        clustered.push(v);
    }

    vec![
        ("spread", spread),
        ("clustered", clustered),
        ("repeated", repeated),
    ]
}

struct Pass {
    p50: f64,
    p99: f64,
    qps: f64,
    rows: u64,
    hits: u64,
    misses: u64,
}

fn run(idx: &DiskVamanaIndex, queries: &[Vec<f32>], k: usize, l: usize) -> Pass {
    let hits0 = skeg_telemetry::counter_value(Counter::RerankCacheHits);
    let misses0 = skeg_telemetry::counter_value(Counter::RerankCacheMisses);
    let mut rows = 0u64;
    let mut times = Vec::with_capacity(queries.len());
    let started = Instant::now();
    for q in queries {
        let at = Instant::now();
        let (_, stats) = idx.search_with_l_stats(q, k, l).unwrap();
        times.push(at.elapsed().as_secs_f64() * 1e6);
        rows += stats.map_or(0, |s| s.rerank_reads);
    }
    let wall = started.elapsed().as_secs_f64();
    times.sort_by(f64::total_cmp);
    Pass {
        p50: times[times.len() / 2],
        p99: times[(times.len() * 99) / 100],
        qps: queries.len() as f64 / wall,
        rows,
        hits: skeg_telemetry::counter_value(Counter::RerankCacheHits) - hits0,
        misses: skeg_telemetry::counter_value(Counter::RerankCacheMisses) - misses0,
    }
}

/// What one re-ranked row costs to read, with the operating system's cache
/// holding the file and with a no-cache hint (not verified eviction).
///
/// The row cache saves a read and pays locking and shared ownership, so what
/// it is worth depends entirely on what the read it saves costs - and that is
/// a property of the machine and of how cold the file is, not of the index.
/// `F_NOCACHE` here is set on THIS BANK's own descriptor: nothing in the
/// engine changes. This does not establish the cost of a cold read.
#[allow(unsafe_code)] // Test-only F_NOCACHE on an owned file descriptor.
fn read_cost(dir: &std::path::Path, rows: usize) -> (f64, f64) {
    use std::os::unix::fs::FileExt;
    #[cfg(target_os = "macos")]
    use std::os::unix::io::AsRawFd;

    /// What the engine skips before row zero.
    const HEADER: u64 = 4096;

    // The base segment's own directory, whatever the index named it.
    let path = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path().join("vectors.bin"))
        .find(|p| p.exists())
        .expect("the index has a segment with vectors");
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut offsets = Vec::with_capacity(rows);
    for _ in 0..rows {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // Past the header, at the stride the engine reads at.
        offsets.push(HEADER + (state % N as u64) * (DIM as u64) * 4);
    }

    let time = |file: &std::fs::File| -> f64 {
        let mut buf = vec![0u8; DIM * 4];
        let at = Instant::now();
        for &offset in &offsets {
            file.read_exact_at(&mut buf, offset).unwrap();
        }
        at.elapsed().as_secs_f64() * 1e6 / rows as f64
    };

    let warm = std::fs::File::open(&path).unwrap();
    // Touched first, so "warm" means warm.
    let _ = time(&warm);
    let warm_us = time(&warm);

    let cold = std::fs::File::open(&path).unwrap();
    #[cfg(target_os = "macos")]
    // SAFETY: F_NOCACHE on a descriptor this function owns; the argument is
    // the flag this call takes, and the result is checked.
    unsafe {
        assert_eq!(
            libc::fcntl(cold.as_raw_fd(), libc::F_NOCACHE, 1),
            0,
            "F_NOCACHE was refused"
        );
    }
    let cold_us = time(&cold);
    (warm_us, cold_us)
}

/// Open, replace empty row caches with the explicit budget, warm, then time.
/// Opening and cache reconfiguration are outside the measured query interval;
/// this experiment measures neither opening cost nor allocation peaks.
fn round(
    dir: &std::path::Path,
    tier: QuantKind,
    budget: usize,
    queries: &[Vec<f32>],
    k: usize,
    l: usize,
) -> f64 {
    let mut idx = DiskVamanaIndex::open_with_tier(dir, tier).unwrap();
    validate_fixture(&idx, N, DIM).expect("reopened fixture must match the reported workload");
    configure_budget(&mut idx, budget);
    for q in queries.iter().take(200) {
        let _ = idx.search_with_l(q, k, l).unwrap();
    }
    run(&idx, queries, k, l).p50
}

/// A/A then A/B, alternating which side goes first, in one process.
///
/// A/A is not a formality: it measures what two identical configurations
/// differ by here. This is a descriptive control, not a universal noise
/// threshold or a statistical equivalence test.
fn protocol(dir: &std::path::Path, tier: QuantKind, shapes: &[(&'static str, Vec<Vec<f32>>)]) {
    const ROUNDS: usize = 8;
    println!(
        "  {:>10} {:>5} {:>5} {:>8} {:>9} {:>9} {:>9}",
        "shape", "k", "L", "pair", "median %", "worst %", "p50 us"
    );
    for (shape, queries) in shapes {
        for (k, l) in [(10usize, 64usize), (10, 256)] {
            for (name, left, right) in [
                ("8 vs 8", 8usize, 8usize),
                ("8 vs 0", 8, 0),
                ("32 vs 0", 32, 0),
            ] {
                let mut diffs = Vec::with_capacity(ROUNDS);
                let mut lefts = Vec::with_capacity(ROUNDS);
                let pairs = measure_pairs(
                    ROUNDS,
                    left,
                    right,
                    &format!("PAIR shape={shape} k={k} L={l}"),
                    |budget| round(dir, tier, budget, queries, k, l),
                    &mut std::io::stdout(),
                )
                .expect("raw pairs must be emitted before the summary");
                for (a, b) in pairs {
                    diffs.push((b / a - 1.0) * 100.0);
                    lefts.push(a);
                }
                diffs.sort_by(f64::total_cmp);
                lefts.sort_by(f64::total_cmp);
                let worst = diffs
                    .iter()
                    .copied()
                    .max_by(|x, y| x.abs().total_cmp(&y.abs()))
                    .unwrap_or(f64::NAN);
                println!(
                    "  {shape:>10} {k:>5} {l:>5} {name:>8} {:>9.1} {worst:>9.1} {:>9.0}",
                    median(&diffs),
                    median(&lefts)
                );
            }
        }
    }
}

#[test]
#[cfg(skeg_rerank_bench)]
#[ignore = "performance experiment; requires corpus, isolated host and --release --nocapture --test-threads=1"]
fn rerank_cache_matrix() {
    assert!(!cfg!(debug_assertions), "timing requires --release");
    assert!(
        cfg!(skeg_rerank_bench),
        "timing requires RUSTFLAGS='--cfg skeg_rerank_bench' to disable the test counting allocator"
    );
    println!(
        "allocator=system profile=release; use exact ignored benchmark only, not allocation tests"
    );
    let corpus = std::env::var("SKEG_CORPUS").expect("SKEG_CORPUS: path to the corpus .npy");
    let (data, rows, cols) = load_npy(&corpus).expect("benchmark corpus must be readable");
    assert_eq!(cols, DIM);

    let dir: PathBuf = std::env::var("MXBAI_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("mxbai-rerank-matrix"));
    let tier = QuantKind::TurboQuant { bits: 2 };
    // Built once and reused across runs of this bank: the runner varies the
    // cache budget, and rebuilding for each would measure the build.
    if !dir.exists() || std::fs::read_dir(&dir).unwrap().next().is_none() {
        std::fs::create_dir_all(&dir).unwrap();
        let mut idx = DiskVamanaIndex::create_empty_with_tier(&dir, DIM, 300, tier).unwrap();
        for id in 0..N {
            idx.insert(id as u64, &data[id * DIM..(id + 1) * DIM])
                .unwrap();
        }
        let _ = idx.consolidate().unwrap();
    }

    let shaped = shapes(&data, rows);
    if std::env::var("SKEG_MATRIX_PROTOCOL").is_ok() {
        println!("paired rounds in one process, {N} vectors, dim {DIM}, tq2");
        println!("  a pair is the right budget against the left one, per cent");
        protocol(&dir, tier, &shaped);
        return;
    }
    let budget = std::env::var("SKEG_RERANK_CACHE_MB").unwrap_or_else(|_| "8".to_owned());
    let (warm_us, cold_us) = read_cost(&dir, 2_000);
    println!("re-rank row cache, {N} vectors, dim {DIM}, tq2, budget {budget} MiB");
    println!(
        "  one row read costs {warm_us:.2} us with the page cache and {cold_us:.2} us with the no-cache hint (eviction not verified)"
    );
    println!(
        "  {:>10} {:>5} {:>5} {:>6} {:>9} {:>9} {:>8} {:>9} {:>7}",
        "shape", "k", "L", "pass", "p50 us", "p99 us", "QPS", "rows", "hit%"
    );
    // Select a cell, without assuming anything about OS cache residency.
    // `SKEG_MATRIX_ONLY=shape:k:L`.
    let only = std::env::var("SKEG_MATRIX_ONLY").ok();
    for (shape, queries) in shaped {
        for (k, l) in [(10usize, 64usize), (10, 256), (100, 256)] {
            if let Some(cell) = &only
                && *cell != format!("{shape}:{k}:{l}")
            {
                continue;
            }
            // A fresh open per cell: the cache dies with the segment, so this
            // is the only way the first pass is a first pass.
            let idx = DiskVamanaIndex::open_with_tier(&dir, tier).unwrap();
            validate_fixture(&idx, N, DIM)
                .expect("reopened fixture must match the reported workload");
            for (name, pass) in [
                ("first", run(&idx, &queries, k, l)),
                ("steady", run(&idx, &queries, k, l)),
            ] {
                let looked = pass.hits + pass.misses;
                let rate = if looked == 0 {
                    f64::NAN
                } else {
                    100.0 * pass.hits as f64 / looked as f64
                };
                println!(
                    "  {shape:>10} {k:>5} {l:>5} {name:>6} {:>9.0} {:>9.0} {:>8.0} {:>9} {:>7.1}",
                    pass.p50, pass.p99, pass.qps, pass.rows, rate
                );
            }
        }
    }
}

/// Each segment gets its own budget of `mib` mebibytes: the bench compares
/// cache sizes per segment, not the process budget.
fn configure_budget(index: &mut DiskVamanaIndex, mib: usize) {
    let bytes = (mib as u64).saturating_mul(1 << 20);
    for segment in std::iter::once(&mut index.base).chain(index.runs.iter_mut()) {
        let governor = crate::query_cache::QueryCacheGovernor::new(bytes);
        segment.row_cache = super::new_row_cache(index.dim, segment.ids.len(), &governor);
    }
}

fn validate_fixture(index: &DiskVamanaIndex, rows: usize, dim: usize) -> std::io::Result<()> {
    if index.len() != rows || index.dim() != dim {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "expected {rows} rows at dim {dim}, got {} at dim {}",
                index.len(),
                index.dim()
            ),
        ));
    }
    Ok(())
}
fn median(sorted: &[f64]) -> f64 {
    assert!(!sorted.is_empty() && sorted.iter().all(|v| v.is_finite()));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        sorted[mid - 1] / 2.0 + sorted[mid] / 2.0
    } else {
        sorted[mid]
    }
}
fn pair_line(round: usize, left: usize, right: usize, a: f64, b: f64) -> String {
    assert!(a.is_finite() && a > 0. && b.is_finite() && b > 0.);
    format!(
        "round={round} order={} left_mib={left} right_mib={right} left_us={a:.9} right_us={b:.9} delta_pct={:.9}",
        if round.is_multiple_of(2) { "AB" } else { "BA" },
        (b / a - 1.) * 100.
    )
}
fn measure_pairs(
    rounds: usize,
    left: usize,
    right: usize,
    prefix: &str,
    mut read: impl FnMut(usize) -> f64,
    sink: &mut impl std::io::Write,
) -> std::io::Result<Vec<(f64, f64)>> {
    let mut pairs = Vec::with_capacity(rounds);
    for round in 0..rounds {
        let (a, b) = if round.is_multiple_of(2) {
            (read(left), read(right))
        } else {
            let b = read(right);
            (read(left), b)
        };
        writeln!(sink, "{prefix} {}", pair_line(round, left, right, a, b))?;
        pairs.push((a, b));
    }
    sink.flush()?;
    Ok(pairs)
}
#[test]
fn raw_pairs_keep_order_budgets_and_both_observations() {
    assert_eq!(
        pair_line(0, 8, 0, 10., 15.),
        "round=0 order=AB left_mib=8 right_mib=0 left_us=10.000000000 right_us=15.000000000 delta_pct=50.000000000"
    );
    assert_eq!(
        pair_line(1, 8, 8, 20., 10.),
        "round=1 order=BA left_mib=8 right_mib=8 left_us=20.000000000 right_us=10.000000000 delta_pct=-50.000000000"
    );
}

#[test]
fn paired_driver_emits_every_observation_in_actual_execution_order() {
    let mut calls = Vec::new();
    let mut sink = Vec::new();
    let pairs = measure_pairs(
        2,
        8,
        0,
        "cell",
        |budget| {
            calls.push(budget);
            calls.len() as f64
        },
        &mut sink,
    )
    .unwrap();
    assert_eq!(calls, vec![8, 0, 0, 8]);
    assert_eq!(pairs, vec![(1., 2.), (4., 3.)]);
    let text = String::from_utf8(sink).unwrap();
    assert_eq!(text.lines().count(), 2);
    assert!(text.contains(&pair_line(0, 8, 0, 1., 2.)));
    assert!(text.contains(&pair_line(1, 8, 0, 4., 3.)));
}
#[test]
fn paired_summary_uses_both_middle_observations() {
    assert_eq!(median(&[1., 2., 3., 4., 8., 9., 10., 11.]), 6.);
    assert_eq!(median(&[1., 3., 5.]), 3.);
}

#[test]
#[cfg(skeg_rerank_bench)]
fn benchmark_build_does_not_count_allocations() {
    let before = crate::counting_allocator::total_bytes();
    let buffer = std::hint::black_box(vec![0u8; 4096]);
    assert_eq!(crate::counting_allocator::total_bytes(), before);
    drop(buffer);
}
#[test]
fn private_budgets_are_independent_with_a_live_worker() {
    let (send, receive) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || receive.recv().unwrap());
    let tmp = tempfile::tempdir().unwrap();
    let mut index = DiskVamanaIndex::create_empty_with_tier(
        tmp.path(),
        16,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    index.set_auto_flush(false);
    index.insert(7, &[1.; 16]).unwrap();
    index.flush().unwrap();
    configure_budget(&mut index, 0);
    assert!(index.base.row_cache.is_none());
    assert!(index.runs.iter().all(|s| s.row_cache.is_none()));
    configure_budget(&mut index, 1);
    let cache = index.runs[0].row_cache.as_ref().unwrap();
    assert_eq!(cache.lock().unwrap().slots.len(), index.runs[0].ids.len());
    assert_eq!(index.get(7).unwrap().unwrap(), vec![1.; 16]);
    configure_budget(&mut index, 0);
    assert!(index.runs.iter().all(|s| s.row_cache.is_none()));
    send.send(()).unwrap();
    worker.join().unwrap();
}

#[test]
fn reopened_fixture_must_match_the_reported_workload() {
    let dir = tempfile::tempdir().unwrap();
    let mut index = DiskVamanaIndex::create_empty_with_tier(
        dir.path(),
        16,
        64,
        QuantKind::TurboQuant { bits: 2 },
    )
    .unwrap();
    index.insert(7, &[1.; 16]).unwrap();
    index.flush().unwrap();
    assert!(validate_fixture(&index, 1, 16).is_ok());
    assert!(validate_fixture(&index, 100_000, 16).is_err());
    assert!(validate_fixture(&index, 1, 1024).is_err());
}
