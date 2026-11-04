// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_precision_loss)]
//! 100k mxbai embeddings (1024 dim), end to end: build, recall, QPS and RSS.
//!
//! One corpus, one set of parameters, two versions of the engine. The rows at
//! `L=0` are what each version does out of the box - the search width it
//! stored in its own index - and the rest are the same width on both, which is
//! the only way a latency is comparable.
//!
//! One corpus, one set of parameters, two versions of the engine. Build is RW
//! insert into a tq2 DiskVamana followed by one consolidate; search is k=10 and k=100 over the reopened
//! index; recall is against brute force on the same 100k vectors, so it
//! answers "did the answers change" and not only "was it fast".
//!
//! `harness = false`, custom main.

use std::path::PathBuf;
use std::time::Instant;

use skeg_simd::cosine_f32;
use skeg_vector::{DiskVamanaIndex, QuantKind};

const N: usize = 100_000;
const QUERIES: usize = 1_000;
/// Recall is checked against brute force, and brute force over a thousand
/// queries is a hundred million cosines of a thousand dimensions. The tail is
/// measured on every query; recall on this many of them.
const TRUTH_QUERIES: usize = 200;
const DIM: usize = 1024;
const KS: [usize; 2] = [10, 100];
const L_SWEEP: [usize; 4] = [0, 64, 128, 256];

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

/// Resident set of this process, read the same way on both versions: 0.7.2
/// has no RSS of its own to ask.
fn rss_kib() -> u64 {
    let pid = std::process::id().to_string();
    std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0)
}

fn main() {
    let corpus = std::env::var("SKEG_CORPUS").expect("SKEG_CORPUS: path to the corpus .npy");
    let Some((data, rows, cols)) = load_npy(&corpus) else {
        eprintln!("corpus not readable at {corpus}");
        return;
    };
    assert_eq!(cols, DIM, "the bench is written for mxbai at {DIM} dim");
    assert!(rows >= N + QUERIES, "corpus holds {rows} vectors");
    let vector = |i: usize| &data[i * DIM..(i + 1) * DIM];
    let corpus_kib = (data.len() * 4 / 1024) as u64;

    let dir: PathBuf = std::env::var("MXBAI_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("mxbai-100k-bench"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let tier = QuantKind::TurboQuant { bits: 2 };
    let rss_before = rss_kib();
    let build = Instant::now();
    {
        let mut idx = DiskVamanaIndex::create_empty_with_tier(&dir, DIM, 300, tier).unwrap();
        for id in 0..N {
            idx.insert(id as u64, vector(id)).unwrap();
        }
        // Without this the inserts sit in the delta and every query falls back
        // to reading them all: 100% recall at the price of a full scan, which
        // measures the fallback rather than the index.
        let _ = idx.consolidate().unwrap();
    }
    let build_s = build.elapsed().as_secs_f64();
    let rss_built = rss_kib();

    let idx = DiskVamanaIndex::open_with_tier(&dir, tier).unwrap();

    // Brute force once, at the largest k: the smaller k is its prefix.
    let biggest = *KS.iter().max().unwrap();
    let truth: Vec<Vec<u64>> = (0..TRUTH_QUERIES)
        .map(|q| {
            let query = vector(N + q);
            let mut scored: Vec<(f32, u64)> = (0..N)
                .map(|id| (cosine_f32(query, vector(id)), id as u64))
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            scored.into_iter().take(biggest).map(|(_, id)| id).collect()
        })
        .collect();

    // Warm-up, thrown away: the first touch of an index page is a disk read.
    for q in 0..QUERIES {
        let _ = idx.search_with_l(vector(N + q), 10, 128).unwrap();
    }

    println!("mxbai {N} vectors, dim {DIM}, tq2, {QUERIES} queries");
    println!(
        "  build      {build_s:>8.1} s   {:>9.0} vec/s",
        N as f64 / build_s
    );
    println!(
        "  {:>4} {:>6} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "k", "L", "p50 ms", "p90 ms", "p99 ms", "QPS", "recall"
    );
    for k in KS {
        for l in L_SWEEP {
            if l != 0 && l < k {
                continue;
            }
            let mut latencies = Vec::with_capacity(QUERIES);
            let mut hits = 0usize;
            let at = Instant::now();
            for q in 0..QUERIES {
                let query = vector(N + q);
                let one = Instant::now();
                let got = idx.search_with_l(query, k, l).unwrap();
                latencies.push(one.elapsed().as_secs_f64() * 1e3);
                if let Some(want) = truth.get(q) {
                    let want = &want[..k];
                    hits += got.iter().filter(|(id, _)| want.contains(id)).count();
                }
            }
            // Sequential, one query at a time: the same number on both
            // versions, and not a claim about a server under load.
            let qps = QUERIES as f64 / at.elapsed().as_secs_f64();
            latencies.sort_by(f64::total_cmp);
            let width = if l == 0 { "default" } else { "" };
            println!(
                "  {k:>4} {l:>6} {:>10.3} {:>10.3} {:>10.3} {qps:>10.0} {:>9.4} {width}",
                percentile(&latencies, 0.50),
                percentile(&latencies, 0.90),
                percentile(&latencies, 0.99),
                hits as f64 / (TRUTH_QUERIES * k) as f64,
            );
        }
    }
    let rss_end = rss_kib();
    println!(
        "  RSS: {} MiB before, {} MiB after the build, {} MiB after the queries \
         (the corpus itself is {} MiB of it)",
        rss_before / 1024,
        rss_built / 1024,
        rss_end / 1024,
        corpus_kib / 1024,
    );
}
