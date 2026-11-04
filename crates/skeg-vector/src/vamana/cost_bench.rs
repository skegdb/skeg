// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Cost of the filtered search on the four physical states of one logical
//! state, at an equal offered rate. Built only with `bench-jemalloc` (the
//! server's allocator) and without the diagnosis probe, whose hooks sit on
//! this path. One process per state: the row cache of one state is not the
//! next one's.
//!
//! Cells: the routed family of base ids; the same matches plus ONE id outside
//! the base, which sends the whole match set to be scored; a family below
//! the scan ceiling. Each at k = 10 and 100, the server's re-rank budget.
//!
//! ```text
//! SKEG_CORPUS=.. SKEG_QUERIES=.. SKEG_NA6_INDEX=.. SKEG_COST_WORK=<dir> \
//! SKEG_COST_OUT=<file.jsonl> SKEG_COST_STATE=A_delta|B_flush_parked|
//! C_flush_finished_run|D_base_consolidated [SKEG_COST_RATES=cell=qps,..] \
//! [SKEG_COST_QUERIES=100] [SKEG_COST_PASSES=2] [SKEG_NA6_SEED=1] \
//!   cargo test --release --features bench-jemalloc -p skeg-vector --lib na6_cost -- --ignored --nocapture
//! ```
//! Without `SKEG_COST_RATES` each cell is run closed-loop once and its
//! throughput reported: the calibration the driver takes the rates from.
//! In-process there is no admission control: nothing is ever rejected.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use super::ref_model::{NEW_ID_BASE, apply_history, clone_index, env_ops};
use super::{DiskVamanaIndex, SearchStats};

/// A request later than this after its scheduled time counts as timed out.
const DEADLINE: Duration = Duration::from_secs(1);
const WARMUP: usize = 20;

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[derive(Default)]
struct Work {
    matches: u64,
    candidates: u64,
    mem_scored: u64,
    resolved_mem: u64,
    resolved_run: u64,
    resolved_base: u64,
    resolved_none: u64,
    run_lookups: u64,
    rerank_budget: u64,
    rerank_reads: u64,
    cache_hits: u64,
}

impl Work {
    fn add(&mut self, s: &SearchStats, matches: usize, hits: u64) {
        self.matches += matches as u64;
        self.candidates += s.candidates;
        self.mem_scored += s.mem_scored;
        self.resolved_mem += s.resolved_mem;
        self.resolved_run += s.resolved_run;
        self.resolved_base += s.resolved_base;
        self.resolved_none += s.resolved_none;
        self.run_lookups += s.run_lookups;
        self.rerank_budget += s.rerank_budget;
        self.rerank_reads += s.rerank_reads;
        self.cache_hits += hits;
    }

    /// Per-request means, as a JSON object.
    fn json(&self, n: usize) -> String {
        let m = |x: u64| x as f64 / n.max(1) as f64;
        format!(
            r#"{{"matches":{:.1},"proxy_scored":{:.1},"mem_scored":{:.1},"resolved_mem":{:.1},"resolved_run":{:.1},"resolved_base":{:.1},"resolved_none":{:.1},"run_lookups":{:.1},"rerank_budget":{:.1},"rerank_reads":{:.1},"cache_hits":{:.1},"disk_reads":{:.1}}}"#,
            m(self.matches),
            m(self.candidates - self.mem_scored),
            m(self.mem_scored),
            m(self.resolved_mem),
            m(self.resolved_run),
            m(self.resolved_base),
            m(self.resolved_none),
            m(self.run_lookups),
            m(self.rerank_budget),
            m(self.rerank_reads),
            m(self.cache_hits),
            m(self.rerank_reads.saturating_sub(self.cache_hits))
        )
    }
}

fn search(idx: &DiskVamanaIndex, q: &[f32], s: &[u64], k: usize) -> (SearchStats, u64) {
    let hits0 = skeg_telemetry::counter_value(skeg_telemetry::Counter::RerankCacheHits);
    let (_, st) = idx.search_filtered_hybrid_stats(q, s, k, (k * 8).max(64)).unwrap();
    let hits = skeg_telemetry::counter_value(skeg_telemetry::Counter::RerankCacheHits) - hits0;
    (st.unwrap_or_default(), hits)
}

#[test]
#[ignore = "needs SKEG_CORPUS, SKEG_QUERIES, SKEG_NA6_INDEX, SKEG_COST_WORK, SKEG_COST_OUT, SKEG_COST_STATE"]
fn na6_cost() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let (corpus, n, dim) = super::phase_audit::load_npy(Path::new(&env("SKEG_CORPUS")));
    let (queries, nq, _) = super::phase_audit::load_npy(Path::new(&env("SKEG_QUERIES")));
    let q_used: usize = std::env::var("SKEG_COST_QUERIES").ok().and_then(|s| s.parse().ok()).unwrap_or(100).min(nq);
    let passes: usize = std::env::var("SKEG_COST_PASSES").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
    let seed: u64 = std::env::var("SKEG_NA6_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let state = env("SKEG_COST_STATE");
    let rates: Option<HashMap<String, f64>> = std::env::var("SKEG_COST_RATES").ok().map(|s| {
        s.split(',')
            .map(|kv| {
                let (k, v) = kv.split_once('=').unwrap();
                (k.to_string(), v.parse().unwrap())
            })
            .collect()
    });
    let work = Path::new(&env("SKEG_COST_WORK")).join(format!("cost-{state}"));
    let mut idx = clone_index(&corpus, n, dim, &env("SKEG_NA6_INDEX"), &work);
    let mut model = apply_history(&mut idx, &corpus, n, dim, seed, env_ops());
    let _job = match state.as_str() {
        "A_delta" => None,
        "B_flush_parked" => Some(idx.flush_begin().unwrap().expect("a delta to flush")),
        "C_flush_finished_run" => {
            let job = idx.flush_begin().unwrap().expect("a delta to flush");
            idx.flush_finish(job.build(&work).unwrap()).unwrap().expect_clean();
            None
        }
        "D_base_consolidated" => {
            idx.consolidate().unwrap().expect_clean();
            model.folded();
            if idx.ivf.is_none() {
                idx.build_ivf(0, 8).unwrap().expect_clean();
            }
            None
        }
        other => panic!("unknown state {other}"),
    };
    let mut live: Vec<u64> = model.live.keys().copied().collect();
    live.sort_unstable();
    let base_even: Vec<u64> = live.iter().copied().filter(|&id| id < n as u64 && id % 2 == 0).collect();
    let one_new = *live.iter().find(|&&id| id >= NEW_ID_BASE).expect("a new id");
    let mut with_one_new = base_even.clone();
    with_one_new.push(one_new);
    let every16: Vec<u64> = live.iter().copied().filter(|&id| id % 16 == 0).collect();
    let cells: [(&str, &Vec<u64>); 3] = [("base_id%2", &base_even), ("base_id%2+1new", &with_one_new), ("id%16", &every16)];
    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(env("SKEG_COST_OUT")).unwrap();
    let mut emit = |line: String| {
        writeln!(out, "{line}").unwrap();
        println!("{line}");
    };
    println!("{}", crate::allocator_identity());
    emit(format!(
        r#"{{"event":"state","state":"{state}","seed":{seed},"delta":{},"flushing":{},"runs":{},"run_rows":{},"tombstones":{},"router_cells":{},"queries":{q_used},"passes":{passes}}}"#,
        idx.delta_len(),
        idx.flushing.len(),
        idx.run_count(),
        idx.run_rows(),
        idx.tombstone_count(),
        idx.ivf.as_ref().map_or(0, |r| r.n_cells())
    ));

    for (family, s) in cells {
        for k in [10_usize, 100] {
            let cell = format!("{family}@{k}");
            let q = |i: usize| &queries[(i % q_used) * dim..(i % q_used + 1) * dim];
            for i in 0..WARMUP {
                search(&idx, q(i), s, k);
            }
            let mut plans: HashMap<String, usize> = HashMap::new();
            let mut work = Work::default();
            let Some(rate) = rates.as_ref().map(|r| r[&cell]) else {
                // Calibration: closed loop, one pass.
                let t0 = Instant::now();
                for i in 0..q_used {
                    let (st, _) = search(&idx, q(i), s, k);
                    *plans.entry(format!("{:?}", st.plan)).or_default() += 1;
                }
                emit(format!(
                    r#"{{"event":"calibration","state":"{state}","cell":"{cell}","closed_loop_qps":{:.2},"plans":{plans:?}}}"#,
                    q_used as f64 / t0.elapsed().as_secs_f64()
                ));
                continue;
            };
            let requests = q_used * passes;
            let interval = Duration::from_secs_f64(1.0 / rate);
            let (mut late, mut service) = (Vec::with_capacity(requests), Vec::with_capacity(requests));
            let mut timeouts = 0usize;
            let cpu0 = skeg_platform::cpu_seconds();
            let t0 = Instant::now() + Duration::from_millis(10);
            for i in 0..requests {
                let due = t0 + interval * i as u32;
                let now = Instant::now();
                if now < due {
                    std::thread::sleep(due - now);
                }
                let started = Instant::now();
                let (st, hits) = search(&idx, q(i), s, k);
                let done = Instant::now();
                let from_due = done.duration_since(due);
                if from_due > DEADLINE {
                    timeouts += 1;
                }
                late.push(from_due.as_secs_f64() * 1e3);
                service.push(done.duration_since(started).as_secs_f64() * 1e3);
                *plans.entry(format!("{:?}", st.plan)).or_default() += 1;
                work.add(&st, s.len(), hits);
            }
            let cpu = skeg_platform::cpu_seconds() - cpu0;
            late.sort_by(f64::total_cmp);
            service.sort_by(f64::total_cmp);
            emit(format!(
                r#"{{"event":"cell","state":"{state}","cell":"{cell}","rate":{rate:.2},"requests":{requests},"completed":{requests},"rejected":0,"timeouts":{timeouts},"latency_ms":{{"p50":{:.3},"p95":{:.3},"p99":{:.3},"max":{:.3}}},"service_ms":{{"p50":{:.3},"p99":{:.3}}},"cpu_ms_per_request":{:.3},"plans":{plans:?},"work_per_request":{}}}"#,
                pct(&late, 0.5),
                pct(&late, 0.95),
                pct(&late, 0.99),
                pct(&late, 1.0),
                pct(&service, 0.5),
                pct(&service, 0.99),
                cpu * 1e3 / requests as f64,
                work.json(requests)
            ));
        }
    }
    drop(_job);
    drop(idx);
    let _ = std::fs::remove_dir_all(&work);
}
