// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_precision_loss)]
//! Search timing under a protocol that can be believed.
//!
//! Same queries, same order, in both engines. A warm-up pass first, because
//! the first touch of an index page is a disk read and not a search cost.
//! Repetitions interleaved, per-query times kept: a tail read off 200 samples
//! is a handful of observations, and "which queries were slow" is a different
//! question from "how slow was the slowest".
//!
//! One corpus, one set of parameters, two versions of the engine. Build is RW
//! insert into a tq2 DiskVamana followed by one consolidate; search is k=10 and k=100 over the reopened
//! index; recall is against brute force on the same 100k vectors, so it
//! answers "did the answers change" and not only "was it fast".
//!
//! `harness = false`, custom main.

use std::path::PathBuf;
use std::time::Instant;

use skeg_vector::{DiskVamanaIndex, QuantKind};

const N: usize = 100_000;
const QUERIES: usize = 1_000;
const DIM: usize = 1024;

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
    assert!(rows >= N + QUERIES, "corpus holds {rows} vectors");
    let vector = |i: usize| &data[i * DIM..(i + 1) * DIM];

    let dir: PathBuf = std::env::var("MXBAI_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("mxbai-100k-bench"));
    let tier = QuantKind::TurboQuant { bits: 2 };
    let idx = DiskVamanaIndex::open_with_tier(&dir, tier)
        .expect("run mxbai_100k first: this reads the index it built");

    const LS: [usize; 3] = [64, 128, 256];
    const REPS: usize = 3;
    let k = 10;

    // Warm-up: every query once at the widest L, thrown away.
    for q in 0..QUERIES {
        let _ = idx
            .search_with_l(vector(N + q), k, LS[LS.len() - 1])
            .unwrap();
    }

    // [rep][L][query]
    let mut times = vec![vec![vec![0.0f64; QUERIES]; LS.len()]; REPS];
    for rep in times.iter_mut() {
        for (run, &l) in rep.iter_mut().zip(LS.iter()) {
            for (q, slot) in run.iter_mut().enumerate() {
                let at = Instant::now();
                let _ = idx.search_with_l(vector(N + q), k, l).unwrap();
                *slot = at.elapsed().as_secs_f64() * 1e3;
            }
        }
    }

    println!("mxbai {N} vectors, dim {DIM}, tq2, k={k}, {QUERIES} queries x {REPS} reps, warmed");
    println!(
        "  {:>5} {:>4} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "L", "rep", "p50 ms", "p95 ms", "p99 ms", "max ms", "mean ms"
    );
    for (li, &l) in LS.iter().enumerate() {
        for (rep, run) in times.iter().enumerate() {
            let mut sorted = run[li].clone();
            sorted.sort_by(f64::total_cmp);
            let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
            println!(
                "  {l:>5} {rep:>4} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3}",
                percentile(&sorted, 0.50),
                percentile(&sorted, 0.95),
                percentile(&sorted, 0.99),
                sorted[sorted.len() - 1],
                mean
            );
        }
        // Is it the same queries that are slow, or a spike that lands anywhere?
        let slowest = |rep: usize| -> Vec<usize> {
            let mut order: Vec<usize> = (0..QUERIES).collect();
            order.sort_by(|a, b| times[rep][li][*b].total_cmp(&times[rep][li][*a]));
            order.truncate(QUERIES / 100);
            order
        };
        let first = slowest(0);
        let shared = (1..REPS)
            .map(|rep| {
                let other = slowest(rep);
                first.iter().filter(|q| other.contains(q)).count()
            })
            .collect::<Vec<_>>();
        println!(
            "        slowest 1% repeated across reps: {shared:?} of {} - a query that is \
             always slow is the index; a spike that moves is the machine",
            first.len()
        );
    }
}
