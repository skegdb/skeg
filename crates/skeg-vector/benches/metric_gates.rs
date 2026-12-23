// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_precision_loss)]
//! The dot and L2 gates, measured on a disk index.
//!
//! `SKEG_METRIC` picks `dot` (default) or `l2`.
//! Builds one index under that metric and one under `METRIC cosine` on the
//! same rows (`SKEG_CORPUS`, the first `SKEG_BENCH_N`, default 50000), folds
//! each into its base, and runs `SKEG_NQ` queries (default 200) from
//! `SKEG_QUERY`, or from the last corpus rows without it. It prints:
//!
//! - G2: recall@10 of the index against its metric's exact top-10,
//!   at the index's default `L` and rerank budget;
//! - G3: the same with every walked candidate reranked, so a gap between the
//!   two says how much of the loss is in the walk;
//! - p50 of one search on each index, the metric one over the cosine one;
//! - the cosine index moved to the metric: how long its codes take, its recall and
//!   p50 over the cosine graph, then again once a fold has built the graph.
//!
//! `SKEG_KIND` picks the code: `tq2` (default) or `tq4`. `SKEG_SHARDS`
//! (default 1) spreads the rows over that many indexes, each searched for its
//! own top 10 and merged by score, as a server does; the p50 is then their
//! sum, since they are searched one after another.

use rayon::prelude::*;
use skeg_vector::contract::{GraphKind, IndexContract};
use skeg_vector::{DiskVamanaIndex, Placement, QuantKind, Space};
use std::time::Instant;

const K: usize = 10;
fn l() -> u32 {
    std::env::var("SKEG_L")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn load_npy(path: &str) -> (Vec<f32>, usize, usize) {
    let bytes = std::fs::read(path).unwrap_or_else(|_| panic!("missing {path}"));
    let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + hl]).unwrap();
    assert!(header.contains("'<f4'"), "{path}: only little-endian f32");
    let sh = header.find("'shape':").unwrap();
    let lp = header[sh..].find('(').unwrap() + sh + 1;
    let rp = header[lp..].find(')').unwrap() + lp;
    let dims: Vec<usize> = header[lp..rp]
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let data = bytes[10 + hl..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (data, dims[0], dims[1])
}

/// Rows `from..to`, zero-padded to a multiple of 8 for the codes.
fn rows(data: &[f32], dim: usize, from: usize, to: usize) -> Vec<Vec<f32>> {
    let pad = dim.next_multiple_of(8);
    (from..to)
        .map(|i| {
            let mut v = vec![0.0f32; pad];
            v[..dim].copy_from_slice(&data[i * dim..(i + 1) * dim]);
            v
        })
        .collect()
}

fn build(
    dir: &std::path::Path,
    corpus: &[Vec<f32>],
    contract: &IndexContract,
    shards: usize,
) -> Vec<DiskVamanaIndex> {
    (0..shards)
        .map(|shard| {
            let dir = dir.join(shard.to_string());
            let mut idx = DiskVamanaIndex::create_empty_with_contract(
                &dir,
                corpus[0].len(),
                contract,
                Placement::default(),
            )
            .unwrap();
            idx.set_auto_flush(false);
            for (id, v) in corpus.iter().enumerate().skip(shard).step_by(shards) {
                idx.insert(id as u64, v).unwrap();
            }
            let job = idx.consolidate_begin().unwrap().expect("rows to fold");
            let built = job.build(&dir).unwrap();
            idx.consolidate_finish(built).unwrap().expect_clean();
            idx
        })
        .collect()
}

fn search(shards: &[DiskVamanaIndex], q: &[f32]) -> Vec<(u64, f32)> {
    let mut hits: Vec<(u64, f32)> = shards
        .iter()
        .flat_map(|idx| idx.search(q, K).unwrap())
        .collect();
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    hits.truncate(K);
    hits
}

fn recall(shards: &[DiskVamanaIndex], queries: &[Vec<f32>], truth: &[Vec<u64>]) -> f32 {
    let hit: usize = queries
        .iter()
        .zip(truth)
        .map(|(q, t)| {
            search(shards, q)
                .iter()
                .filter(|(id, _)| t.contains(id))
                .count()
        })
        .sum();
    hit as f32 / (queries.len() * K) as f32
}

/// Mean visited nodes, rerank reads, walk and rerank time per search of one
/// shard.
fn profile(idx: &DiskVamanaIndex, queries: &[Vec<f32>]) -> String {
    let (mut v, mut r, mut w, mut rr) = (0u64, 0u64, 0u64, 0u64);
    for q in queries {
        let (_, s) = idx.search_with_l_stats(q, K, l() as usize).unwrap();
        let s = s.expect("stats");
        v += s.visited;
        r += s.rerank_reads;
        w += s.walk_ns;
        rr += s.rerank_ns;
    }
    let n = queries.len() as u64;
    format!(
        "visited={} reads={} walk={}us rerank={}us",
        v / n,
        r / n,
        w / n / 1000,
        rr / n / 1000
    )
}

fn p50_us(shards: &[DiskVamanaIndex], queries: &[Vec<f32>]) -> f64 {
    let mut t: Vec<f64> = (0..3)
        .flat_map(|_| {
            queries.iter().map(|q| {
                let s = Instant::now();
                std::hint::black_box(search(shards, q));
                s.elapsed().as_secs_f64() * 1e6
            })
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn main() {
    let corpus_path = std::env::var("SKEG_CORPUS").expect("SKEG_CORPUS");
    let n = env_usize("SKEG_BENCH_N", 50_000);
    let nq = env_usize("SKEG_NQ", 200);
    let shards = env_usize("SKEG_SHARDS", 1);
    let code = match std::env::var("SKEG_KIND").as_deref() {
        Ok("tq4") => QuantKind::TurboQuant { bits: 4 },
        _ => QuantKind::TurboQuant { bits: 2 },
    };
    let space = match std::env::var("SKEG_METRIC").as_deref() {
        Ok("l2") => Space::L2,
        Ok("dot") | Err(_) => Space::Dot,
        other => panic!("SKEG_METRIC: dot or l2, not {other:?}"),
    };
    let name = space.name();
    let (data, total, dim) = load_npy(&corpus_path);
    let (corpus, queries) = match std::env::var("SKEG_QUERY") {
        Ok(qp) => {
            let (qd, qn, qdim) = load_npy(&qp);
            assert_eq!(qdim, dim);
            (
                rows(&data, dim, 0, n.min(total)),
                rows(&qd, dim, 0, nq.min(qn)),
            )
        }
        Err(_) => {
            let n = n.min(total - nq);
            (rows(&data, dim, 0, n), rows(&data, dim, total - nq, total))
        }
    };
    let truth: Vec<Vec<u64>> = queries
        .par_iter()
        .map(|q| {
            let mut s: Vec<(f32, u64)> = corpus
                .iter()
                .enumerate()
                .map(|(i, v)| (space.similarity(q, v), i as u64))
                .collect();
            s.sort_by(|a, b| b.0.total_cmp(&a.0));
            s[..K].iter().map(|x| x.1).collect()
        })
        .collect();

    let metric = IndexContract::with_defaults(space, GraphKind::Vamana, space, code, l());
    let mut wide = metric;
    wide.rerank.mult = u32::MAX / K as u32;
    let cosine = IndexContract::legacy_cosine(code, l());

    let tmp = tempfile::TempDir::new().unwrap();
    let t = Instant::now();
    let mut idx = build(&tmp.path().join(name), &corpus, &metric, shards);
    let build_s = t.elapsed().as_secs_f32();
    let g2 = recall(&idx, &queries, &truth);
    let p50_metric = p50_us(&idx, &queries);
    let prof_metric = profile(&idx[0], &queries);
    for shard in &mut idx {
        shard.apply_contract(&wide).unwrap();
    }
    let g3 = recall(&idx, &queries, &truth);
    drop(idx);
    let mut cos = build(&tmp.path().join("cos"), &corpus, &cosine, shards);
    let p50_cos = p50_us(&cos, &queries);
    println!(
        "  {name:<6} {prof_metric}\n  cosine {}",
        profile(&cos[0], &queries)
    );
    println!(
        "{corpus_path} n={} shards={shards} {code:?} build={build_s:.1}s G2 recall@10={g2:.3} G3 all-candidates={g3:.3} (gap {:.3}) p50 {name}={p50_metric:.0}us cosine={p50_cos:.0}us ratio={:.2}",
        corpus.len(),
        g3 - g2,
        p50_metric / p50_cos
    );

    let t = Instant::now();
    for idx in &mut cos {
        let built = idx.recode_begin(&metric).unwrap().build().unwrap();
        drop(idx.recode_finish(built).unwrap());
    }
    let codes_s = t.elapsed().as_secs_f32();
    let (moved, p50_moved) = (recall(&cos, &queries, &truth), p50_us(&cos, &queries));
    let t = Instant::now();
    for (shard, idx) in cos.iter_mut().enumerate() {
        let dir = tmp.path().join("cos").join(shard.to_string());
        let built = idx.consolidate_begin().unwrap().expect("rows to fold");
        let built = built.build(&dir).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
    }
    println!(
        "  cosine moved to {name}: codes={codes_s:.2}s recall@10={moved:.3} p50={p50_moved:.0}us; fold={:.1}s recall@10={:.3} p50={:.0}us",
        t.elapsed().as_secs_f32(),
        recall(&cos, &queries, &truth),
        p50_us(&cos, &queries)
    );
}
