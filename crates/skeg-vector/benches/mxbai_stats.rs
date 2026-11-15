// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_precision_loss)]
//! Where a search spends itself: the same 100k mxbai corpus, with the
//! engine's own counters beside the clock.
//!
//! One corpus, one set of parameters, two versions of the engine. Build is RW
//! insert into a tq2 `DiskVamana` followed by one consolidate; search is k=10 and k=100 over the reopened
//! index; recall is against brute force on the same 100k vectors, so it
//! answers "did the answers change" and not only "was it fast".
//!
//! `harness = false`, custom main.

use std::path::PathBuf;
use std::time::Instant;

use skeg_vector::{DiskVamanaIndex, QuantKind};

const N: usize = 100_000;
const QUERIES: usize = 200;
const DIM: usize = 1024;
const KS: [usize; 2] = [10, 100];

fn load_npy(path: &str) -> Option<(Vec<f32>, usize, usize)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return None;
    }
    let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + hl]).ok()?;
    let sh = header.find("'shape':")?;
    let lp = header[sh..].find('(')? + sh + 1;
    let rp = header[lp..].find(')')? + lp;
    let dims: Vec<usize> = header[lp..rp]
        .split(',')
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    let (rows, cols) = (dims[0], dims[1]);
    let start = 10 + hl;
    let floats = (bytes.len() - start) / 4;
    let mut data = Vec::with_capacity(floats);
    for chunk in bytes[start..].chunks_exact(4) {
        data.push(f32::from_le_bytes(chunk.try_into().ok()?));
    }
    Some((data, rows, cols))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let at = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[at]
}

fn main() {
    let corpus = std::env::var("SKEG_CORPUS").expect("SKEG_CORPUS: path to the corpus .npy");
    let Some((data, rows, cols)) = load_npy(&corpus) else {
        eprintln!("corpus not readable at {corpus}");
        return;
    };
    assert_eq!(cols, DIM);
    assert!(rows >= N + QUERIES);
    let vector = |i: usize| &data[i * DIM..(i + 1) * DIM];

    let dir: PathBuf = std::env::var("MXBAI_BENCH_DIR").map_or_else(
        |_| std::env::temp_dir().join("mxbai-100k-bench"),
        PathBuf::from,
    );
    let tier = QuantKind::TurboQuant { bits: 2 };
    let idx = DiskVamanaIndex::open_with_tier(&dir, tier)
        .expect("run the mxbai_100k bench first: this one reads the index it left");

    println!("mxbai {N} vectors, dim {DIM}, tq2, {QUERIES} queries, per-search counters");
    println!(
        "  {:>4} {:>6} {:>6} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8}",
        "k", "L", "Leff", "visited", "cands", "rrk/budget", "walk us", "rerank", "score", "p50 ms"
    );
    for k in KS {
        for l in [0usize, 64, 128, 256] {
            let mut visited = 0u64;
            let mut candidates = 0u64;
            let mut rerank_reads = 0u64;
            let mut rerank_budget = 0u64;
            let mut walk_ns = 0u64;
            let mut rerank_ns = 0u64;
            let mut score_ns = 0u64;
            let mut l_effective = 0usize;
            let mut latencies = Vec::with_capacity(QUERIES);
            for q in 0..QUERIES {
                let query = vector(N + q);
                let at = Instant::now();
                let (_hits, stats) = idx.search_with_l_stats(query, k, l).unwrap();
                let stats = stats.expect("the walk reports its own counters");
                latencies.push(at.elapsed().as_secs_f64() * 1e3);
                visited += stats.visited;
                candidates += stats.candidates;
                rerank_reads += stats.rerank_reads;
                rerank_budget += stats.rerank_budget;
                walk_ns += stats.walk_ns;
                rerank_ns += stats.rerank_ns;
                score_ns += stats.score_ns;
                l_effective = stats.l_effective;
            }
            latencies.sort_by(f64::total_cmp);
            let per = QUERIES as f64;
            println!(
                "  {k:>4} {l:>6} {l_effective:>6} {:>9.0} {:>9.0} {:>4.0}/{:<4.0} {:>8.0} {:>8.0} {:>8.0} {:>8.3}",
                visited as f64 / per,
                candidates as f64 / per,
                rerank_reads as f64 / per,
                rerank_budget as f64 / per,
                walk_ns as f64 / per / 1e3,
                rerank_ns as f64 / per / 1e3,
                score_ns as f64 / per / 1e3,
                percentile(&latencies, 0.50),
            );
        }
    }
}
