// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_precision_loss, clippy::type_complexity)]
//! Is skeg's sparse-filtered recall a fundamental loss or a budget artifact?
//! Opens the cached tq2 500k index and sweeps l_search at 1% selectivity. If
//! recall climbs with the walk budget, it's budget (like the plain rerank lever),
//! not the engine. Reuses SKEG_STUDY_DIR/rw_tq2_n500000.

use ahash::AHashSet;
use rayon::prelude::*;
use skeg_simd::cosine_f32;
use skeg_vector::{DiskVamanaIndex, QuantKind};
use std::path::PathBuf;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
const CORPUS: &str = "skeg/bench-compare/embeddings_cache/corpus_mxbai-wiki-chunked_500k.npy";
const QUERY: &str = "skeg/bench-compare/embeddings_cache/queries_mxbai-wiki-chunked_1000.npy";
const K: usize = 10;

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
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let data: Vec<f32> = bytes[10 + hl..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Some((data, dims[0], dims[1]))
}

fn prep(path: &str, cap: usize) -> (Vec<Vec<f32>>, usize) {
    let (data, rows, dim) = load_npy(path).expect("npy");
    let n = cap.min(rows);
    let out = (0..n)
        .map(|i| {
            let mut v = data[i * dim..i * dim + dim].to_vec();
            let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if nrm > 1e-10 {
                v.iter_mut().for_each(|x| *x /= nrm);
            }
            v
        })
        .collect();
    (out, n)
}

fn main() {
    let n = std::env::var("SKEG_BENCH_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(500_000);
    let nq = std::env::var("SKEG_NQ")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let (corpus, n) = prep(&format!("{ROOT}/{CORPUS}"), n);
    let (queries, _) = prep(&format!("{ROOT}/{QUERY}"), nq);
    let bits: u8 = if std::env::var("SKEG_TIER").as_deref() == Ok("tq1") {
        1
    } else {
        2
    };
    let dir: PathBuf = std::env::var("SKEG_STUDY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("skeg_tq1_study"))
        .join(format!("rw_tq{bits}_n{n}"));
    let idx = DiskVamanaIndex::open_with_tier(&dir, QuantKind::TurboQuant { bits })
        .expect("cached index (run tq1ctl_vs_tq2 first)");
    // Filter mode: "corr" = content-correlated (matching set = the N vectors
    // nearest a fixed center = a semantic cluster; real queries mostly sit
    // OUTSIDE it, the hard case for the walk). Default = uniform id%step.
    let corr = std::env::var("SKEG_FILTER").as_deref() == Ok("corr");
    let by_center: Vec<u64> = if corr {
        let center = &corpus[42];
        let mut s: Vec<(f32, u64)> = corpus
            .par_iter()
            .enumerate()
            .map(|(i, v)| (cosine_f32(center, v), i as u64))
            .collect();
        s.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        s.into_iter().map(|(_, id)| id).collect()
    } else {
        Vec::new()
    };
    println!(
        "== tier tq{bits} | filter {} ==",
        if corr { "CORRELATED" } else { "uniform" }
    );

    for &sel in &[0.01_f64, 0.025, 0.05, 0.10, 0.20] {
        let matchn = (n as f64 * sel) as usize;
        let mut ids: Vec<u64> = if corr {
            by_center[..matchn.min(by_center.len())].to_vec()
        } else {
            let step = (1.0 / sel).round() as u64;
            (0..n as u64).filter(|id| id % step == 0).collect()
        };
        ids.sort_unstable();
        let set: AHashSet<u64> = ids.iter().copied().collect();
        let matches = |id: u64| set.contains(&id);
        let truth: Vec<AHashSet<u64>> = queries
            .par_iter()
            .map(|q| {
                let mut s: Vec<(f32, u64)> = ids
                    .iter()
                    .map(|&id| (cosine_f32(q, &corpus[id as usize]), id))
                    .collect();
                s.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                s.iter().take(K).map(|&(_, id)| id).collect()
            })
            .collect();
        println!("-- selectivity {:.1}% ({matchn} matches) --", sel * 100.0);
        let row = |name: &str, f: &dyn Fn(&[f32]) -> Vec<(u64, f32)>| {
            let mut hits = 0usize;
            let t = std::time::Instant::now();
            for (q, tr) in queries.iter().zip(&truth) {
                hits += f(q).iter().filter(|(id, _)| tr.contains(id)).count();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / queries.len() as f64;
            println!(
                "   {name:<12} recall {:.4}   {ms:.2} ms/q",
                hits as f64 / (queries.len() * K) as f64
            );
        };
        // WALK (best budget) vs QSCAN (proxy scan + f32 rerank).
        row("walk L1500", &|q| {
            idx.search_filtered(q, K, 1500, &matches, &[], sel as f32)
                .unwrap()
        });
        row("qscan rr80", &|q| {
            idx.score_ids_quantized(q, &ids, K, 80).unwrap()
        });
    }
}
