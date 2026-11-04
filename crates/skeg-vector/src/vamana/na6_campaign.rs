// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! N-A6 diagnosis on a real corpus: one logical state, several physical
//! ones, every filtered search traced and checked by
//! [`super::filtered_trace::classify`]. A new diagnosis, not a replay of the
//! night's checkpoint. The instrumented searches read extra rows and warm the
//! row cache: nothing here measures time.
//!
//! ```text
//! SKEG_CORPUS=.../mxbai-100k/corpus.npy SKEG_QUERIES=.../queries.npy \
//! SKEG_NA6_INDEX=.../mxbai-100k/index SKEG_NA6_WORK=<empty dir> \
//! SKEG_NA6_OUT=<file.jsonl> [SKEG_NA6_QUERIES=100] [SKEG_NA6_SEED=1] \
//! [SKEG_NA6_OPS=5000,3000,3000] \
//!   cargo test --release -p skeg-vector --lib na6_corpus -- --ignored --nocapture
//! ```

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use super::DiskVamanaIndex;
use super::filtered_trace::{Stage, Trace, classify, start};
use super::ref_model::{NEW_ID_BASE, apply_history, clone_index, env_ops};

pub(super) const FAMILIES: [(&str, fn(u64, usize) -> bool); 4] = [
    // Base ids only: above the scan ceiling, the route runs.
    ("base_id%2", |id, n| id < n as u64 && id % 2 == 0),
    ("base_id%4", |id, n| id < n as u64 && id % 4 == 0),
    // Below the ceiling: every match resolved and scored (proxy and a
    // bounded re-rank for the copies on disk: not an exact search).
    ("id%16", |id, _| id % 16 == 0),
    // New ids among the matches: the route falls back to scoring them all.
    ("id%2_with_new", |id, _| id % 2 == 0),
];

/// A JSON string literal.
fn quoted(s: &str) -> String {
    let mut o = String::from('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A JSON object of counts, keys sorted.
fn counts(m: &HashMap<String, usize>) -> String {
    let mut kv: Vec<_> = m.iter().collect();
    kv.sort();
    format!("{{{}}}", kv.iter().map(|(k, v)| format!("{}:{v}", quoted(k))).collect::<Vec<_>>().join(","))
}

#[derive(Default)]
struct Tally {
    queries: usize,
    plans: HashMap<String, usize>,
    truth: usize,
    lost: HashMap<String, usize>,
    /// Stale-routing suspects: lost at the route, current copy outside the base.
    suspects: usize,
    /// True neighbours overwritten at some point of the history, and how
    /// many of them were lost: a cohort, not a cause.
    history_truth: usize,
    history_lost: usize,
    copy_errors: usize,
    output_errors: usize,
    score_errors: usize,
    invalid: usize,
    examples: Vec<String>,
}

#[test]
#[ignore = "needs SKEG_CORPUS, SKEG_QUERIES, SKEG_NA6_INDEX, SKEG_NA6_WORK, SKEG_NA6_OUT"]
fn na6_corpus() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let (corpus, n, dim) = super::phase_audit::load_npy(Path::new(&env("SKEG_CORPUS")));
    let (queries, nq, qdim) = super::phase_audit::load_npy(Path::new(&env("SKEG_QUERIES")));
    assert_eq!(dim, qdim);
    let q_used: usize = std::env::var("SKEG_NA6_QUERIES").ok().and_then(|s| s.parse().ok()).unwrap_or(100).min(nq);
    let seed: u64 = std::env::var("SKEG_NA6_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let ops = env_ops();
    let work = Path::new(&env("SKEG_NA6_WORK")).join(format!("na6-seed{seed}"));
    let mut idx = clone_index(&corpus, n, dim, &env("SKEG_NA6_INDEX"), &work);
    let out_path = env("SKEG_NA6_OUT");
    let mut out = std::fs::File::create(&out_path).unwrap();
    // One record per query, for the distribution of the recall: diagnosis
    // data, next to the aggregate.
    let mut per_query = std::fs::File::create(format!("{out_path}.per_query.jsonl")).unwrap();
    let mut emit = |line: String| {
        writeln!(out, "{line}").unwrap();
        println!("{line}");
    };

    let mut model = apply_history(&mut idx, &corpus, n, dim, seed, ops);
    emit(format!(
        r#"{{"event":"manifest","corpus_rows":{n},"dim":{dim},"queries":{q_used},"seed":{seed},"overwrites":{},"deletes":{},"inserts":{},"live":{},"overwritten_live":{},"superseded":{},"corpus_digest":{},"router_cells":{},"shortlist":{}}}"#,
        ops.overwrites,
        ops.deletes,
        ops.inserts,
        model.live.len(),
        model.overwritten.len(),
        model.superseded.len(),
        quoted(&format!("{:016x}", super::phase_audit::fnv64(&corpus))),
        idx.ivf.as_ref().map_or(0, |r| r.n_cells()),
        super::search::shortlist()
    ));

    let mut live_ids: Vec<u64> = model.live.keys().copied().collect();
    live_ids.sort_unstable();
    // Live matches only: a filter over the payload index sees live rows.
    let matches: Vec<(&str, Vec<u64>)> =
        FAMILIES.iter().map(|&(name, keep)| (name, live_ids.iter().copied().filter(|&id| keep(id, n)).collect())).collect();
    assert!(matches[3].1.iter().any(|&id| id >= NEW_ID_BASE), "the with-new family needs ids outside the base");

    let mut run_state = |idx: &DiskVamanaIndex, model: &super::ref_model::Model, state: &str, emit: &mut dyn FnMut(String)| {
        emit(format!(
            r#"{{"event":"state","state":{},"delta":{},"flushing":{},"runs":{},"run_rows":{},"tombstones":{},"router":{},"superseded":{}}}"#,
            quoted(state),
            idx.delta_len(),
            idx.flushing.len(),
            idx.run_count(),
            idx.run_rows(),
            idx.tombstone_count(),
            idx.ivf.is_some(),
            model.superseded.len()
        ));
        let reference = model.reference();
        for (family, m) in &matches {
            for k in [10_usize, 100] {
                let rerank = (k * 8).max(64);
                let mut t = Tally::default();
                for qi in 0..q_used {
                    let q = &queries[qi * dim..(qi + 1) * dim];
                    let plain = idx.search_filtered_hybrid_stats(q, m, k, rerank).unwrap().0;
                    let guard = start();
                    let hits = idx.search_filtered_hybrid_stats(q, m, k, rerank).unwrap().0;
                    let trace: Trace = guard.finish();
                    assert_eq!(plain, hits, "{state}/{family}: the probe changed the results");
                    let v = classify(&trace, &reference, m, q, k, 1e-4, &model.superseded);
                    t.queries += 1;
                    *t.plans.entry(format!("{:?}", trace.plan)).or_default() += 1;
                    t.truth += v.truth.len();
                    t.history_truth += v.truth.iter().filter(|g| model.overwritten.contains(g)).count();
                    let lost_history = v.lost.iter().filter(|(g, _)| model.overwritten.contains(g)).count();
                    t.history_lost += lost_history;
                    for &(g, st) in &v.lost {
                        *t.lost.entry(format!("{st:?}")).or_default() += 1;
                        if t.examples.len() < 5 && st != Stage::Routing {
                            t.examples.push(format!("q{qi} id{g} {st:?}"));
                        }
                    }
                    t.suspects += v.stale_routing_suspects.len();
                    t.copy_errors += v.copy_errors.len();
                    t.output_errors += v.output_errors.len();
                    t.score_errors += v.score_errors.len();
                    if !v.invalid.is_empty() {
                        t.invalid += 1;
                        if t.examples.len() < 5 {
                            t.examples.push(format!("q{qi} invalid {:?}", &v.invalid[..v.invalid.len().min(2)]));
                        }
                    }
                    for e in v.copy_errors.iter().chain(&v.output_errors).chain(&v.score_errors).take(2) {
                        if t.examples.len() < 5 {
                            t.examples.push(format!("q{qi} {e}"));
                        }
                    }
                    let lost_items: Vec<String> = v
                        .lost
                        .iter()
                        .map(|&(g, st)| {
                            format!(
                                r#"{{"id":{g},"stage":{},"overwritten":{},"superseded":{},"moved":{}}}"#,
                                quoted(&format!("{st:?}")),
                                model.overwritten.contains(&g),
                                model.superseded.contains(&g),
                                model.moved(g).map_or("null".to_string(), |d| format!("{d:.4}"))
                            )
                        })
                        .collect();
                    writeln!(
                        per_query,
                        r#"{{"state":{},"family":{},"k":{k},"q":{qi},"plan":{},"truth":{},"recall":{:.4},"lost_history_overwritten":{lost_history},"suspects":{},"lost":[{}]}}"#,
                        quoted(state),
                        quoted(family),
                        quoted(&format!("{:?}", trace.plan)),
                        v.truth.len(),
                        1.0 - v.lost.len() as f64 / v.truth.len().max(1) as f64,
                        v.stale_routing_suspects.len(),
                        lost_items.join(",")
                    )
                    .unwrap();
                }
                let lost: usize = t.lost.values().sum();
                emit(format!(
                    r#"{{"event":"cell","state":{},"family":{},"matches":{},"k":{k},"rerank":{rerank},"queries":{},"plans":{},"truth":{},"recall":{:.6},"lost":{},"history_truth":{},"history_lost":{},"stale_routing_suspects":{},"copy_errors":{},"output_errors":{},"score_errors":{},"invalid_traces":{},"examples":[{}]}}"#,
                    quoted(state),
                    quoted(family),
                    m.len(),
                    t.queries,
                    counts(&t.plans),
                    t.truth,
                    1.0 - lost as f64 / t.truth.max(1) as f64,
                    counts(&t.lost),
                    t.history_truth,
                    t.history_lost,
                    t.suspects,
                    t.copy_errors,
                    t.output_errors,
                    t.score_errors,
                    t.invalid,
                    t.examples.iter().map(|e| quoted(e)).collect::<Vec<_>>().join(",")
                ));
            }
        }
    };

    run_state(&idx, &model, "A_delta", &mut emit);
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    run_state(&idx, &model, "B_flush_parked", &mut emit);
    idx.flush_finish(job.build(&work).unwrap()).unwrap().expect_clean();
    run_state(&idx, &model, "C_flush_finished_run", &mut emit);
    idx.consolidate().unwrap().expect_clean();
    model.folded();
    if idx.ivf.is_none() {
        idx.build_ivf(0, 8).unwrap().expect_clean();
    }
    run_state(&idx, &model, "D_base_consolidated", &mut emit);
    drop(idx);
    let _ = std::fs::remove_dir_all(&work);
}
