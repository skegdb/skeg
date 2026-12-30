// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A maintenance profile for an embedded index of 10^6 rows at dimension 384
//! (the first measured consumer profile), driven as the consumer drives its own: `create_empty`, L 64, the
//! caller flushing at 4096 delta rows and running the bounded runs merge
//! itself, one job at a time. The profile's limits come from structures and
//! the budget; the run measures them.
//!
//! Metrics, one per limit:
//! - the index's resident 1 GiB: the conservative count of [`resident_bound`],
//!   checked against this process's heap (the counting allocator, every
//!   thread) and the engine's `resident_bytes`;
//! - the process's 3 GiB, less the consumer's measured reserve: the heap peak of the
//!   index's work, the jobs' peaks included, from the counting allocator;
//! - The consumer's whole-process peak RSS (`ru_maxrss`), reported, not bounded here:
//!   it holds the consumer's own memory too.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use skeg_vector::{DEFAULT_QUERY_CACHE_BYTES, DiskVamanaIndex, MergeBlocked};

use crate::counting_allocator::{process_live_bytes, process_peak_bytes, process_reset_peak};

const DIM: usize = 384;
/// Delta rows one flush takes.
const F: usize = 4096;
/// The consumer's process budget and the reserve it measured for itself without the index.
const KNOT_PROCESS: u64 = 3 << 30;
const KNOT_RESERVE: u64 = 1_911_260_447;
/// The index's resident budget.
const RESIDENT_CAP: u64 = 1 << 30;
/// A physical row: graph node 260, int8 code `DIM`, id and version 16, id map
/// entry at most 39 (16 B a bucket and a control byte, up to 2 * 8/7 buckets
/// an entry).
const ROW: u64 = 315 + DIM as u64;
/// A tombstone: its map entry, as above.
const TOMBSTONE: u64 = 39;
/// A delta row: its floats, entry and versions 100, its map entry 39.
const DELTA_ROW: u64 = 4 * DIM as u64 + 100 + 39;
/// What a served run holds beside its rows: its `Segment` slot in the run
/// list and its directory number, each list at most twice its length, and
/// what its open allocates beside its rows (path, file handle, row-cache
/// mutex box); about 600 B a run in all, bounded here at 4096. Its row cache
/// comes out of the query-cache budget, counted whole.
const RUN: u64 = 4096;
/// The index's own fixed structures: the entry cache, paths, headers.
const FIXED: u64 = 1 << 20;

/// Live rows of the profile; the room for dead copies is a fifth of them.
const LIVE: usize = 1_000_000;
/// Tombstones held at most, per 10^6 live rows.
const T_PER_MILLION: usize = 131_072;

fn env(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

/// The conservative count of what the index holds at `p` physical rows (the
/// delta's included), `t` tombstones and `runs` runs: two delta buffers (the
/// delta and a flush's staging) and the whole query-cache budget.
fn resident_bound(p: usize, t: usize, runs: usize) -> u64 {
    ROW * p as u64
        + TOMBSTONE * t as u64
        + DELTA_ROW * 2 * F as u64
        + DEFAULT_QUERY_CACHE_BYTES
        + RUN * runs as u64
        + FIXED
}

#[derive(Debug, Clone, Copy)]
struct Profile {
    /// The largest run a merge writes.
    r: usize,
    p_max: usize,
    t_max: usize,
    /// Run bound `S + B`.
    k: usize,
    left: u64,
}

/// What a flush of `rows` rows may hold: a rewrite's heap, and the rows and
/// their int8 proxy, which only a flush copies.
fn flush_bound(idx: &DiskVamanaIndex, rows: usize) -> u64 {
    idx.rewrite_working_set_bytes(rows) + (rows * DIM * 5) as u64
}

impl Profile {
    /// The largest `R`, a multiple of `F` (or `r_at_most` if smaller), with
    /// `resident + rw(F) + rw(R)` within the budget left at `p_max`, `t_max`
    /// and `K` runs.
    fn choose(idx: &DiskVamanaIndex, p_max: usize, t_max: usize, r_at_most: usize) -> Self {
        let left = KNOT_PROCESS - KNOT_RESERVE;
        for m in (2..=64usize).rev() {
            let r = m * F;
            if r > r_at_most {
                continue;
            }
            let (s, b) = (p_max / (r / 2 + 1) + 1, r.div_ceil(F));
            let k = s + b;
            let resident = resident_bound(p_max, t_max, k);
            if resident <= RESIDENT_CAP
                && resident + flush_bound(idx, F) + idx.rewrite_working_set_bytes(r) <= left
            {
                return Self {
                    r,
                    p_max,
                    t_max,
                    k,
                    left,
                };
            }
        }
        panic!("no R fits the budget at P_max {p_max}");
    }
}

/// A unit vector from `seed`.
fn unit(seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let mut v: Vec<f32> = (0..DIM)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        })
        .collect();
    let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
    v.iter_mut().for_each(|a| *a /= n);
    v
}

#[allow(unsafe_code)]
fn max_rss() -> i64 {
    // SAFETY: getrusage fills the struct it is given.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut u) };
    // Bytes on macOS, KiB on Linux.
    if cfg!(target_os = "macos") {
        u.ru_maxrss
    } else {
        u.ru_maxrss * 1024
    }
}

#[derive(Default, Debug)]
struct Stats {
    flushes: usize,
    flushed_rows: usize,
    flush_peak_max: i64,
    merges: usize,
    vacuums: usize,
    pressure_jobs: usize,
    rewritten_rows: usize,
    dropped_rows: usize,
    stale_plans: usize,
    wal_compactions: usize,
    cleanup_failures: usize,
    /// Plans refused while a retirement was pending, and retries that
    /// certified it.
    blocked_plans: usize,
    retries: usize,
    max_pending_rows: usize,
    /// A job begun when the heap, the flush's slot and its plan did not fit
    /// the budget left.
    reservations_over: usize,
    /// After a finish: the live count or a recent write or delete not as the
    /// model has it.
    publish_errors: usize,
    pressure_p: usize,
    pressure_t: usize,
    pressure_k: usize,
    /// rows, plan bytes, peak, vacuum, pressure.
    largest_job: (usize, u64, i64, bool, bool),
    jobs_over_plan: usize,
    flushes_over_bound: usize,
    max_runs: usize,
    max_served: usize,
    max_tombstones: usize,
    max_resident_est: usize,
    max_heap: i64,
    max_heap_bound: u64,
    heap_over_bound: usize,
    refusals: BTreeMap<&'static str, usize>,
}

struct Driver<'a> {
    idx: DiskVamanaIndex,
    dir: &'a Path,
    prof: Profile,
    base: isize,
    s: Stats,
    /// The live ids, for the count a reader sees.
    live: Vec<bool>,
    live_count: usize,
    /// The last writes `(id, seed)` and deletes, checked after each finish.
    recent: std::collections::VecDeque<(u64, Option<u64>)>,
    jobs: usize,
    /// The job whose retirement is made to fail once.
    fail_cleanup_at: Option<usize>,
}

impl Driver<'_> {
    fn heap(&self) -> i64 {
        (process_live_bytes() - self.base) as i64
    }

    /// Open a measuring window at what is live now, first folding the peak of
    /// the window it closes into the process's peak since the start.
    fn window(&mut self) -> isize {
        self.s.max_heap = self
            .s
            .max_heap
            .max((process_peak_bytes() - self.base) as i64);
        process_reset_peak();
        process_live_bytes()
    }

    fn sample(&mut self) {
        let served = self.idx.physical_rows().served;
        let (t, runs) = (self.idx.tombstone_count(), self.idx.run_count());
        let heap = self.heap();
        let bound = resident_bound(served + self.idx.delta_len(), t, runs);
        self.s.max_runs = self.s.max_runs.max(runs);
        self.s.max_served = self.s.max_served.max(served);
        self.s.max_tombstones = self.s.max_tombstones.max(t);
        self.s.max_resident_est = self.s.max_resident_est.max(self.idx.resident_bytes());
        self.s.max_heap = self.s.max_heap.max(heap);
        self.s.max_heap_bound = self.s.max_heap_bound.max(bound);
        if heap as u64 > bound {
            self.s.heap_over_bound += 1;
        }
    }

    /// One bounded job, measured from the begin's snapshot to the finish's
    /// retirement. `false` when nothing is planned.
    fn maintain_once(&mut self, pressure: bool) -> bool {
        let plan = match self.idx.runs_merge_plan(self.prof.r, pressure) {
            Ok(Some(plan)) => plan,
            Ok(None) => return false,
            Err(MergeBlocked::PendingRetirements { .. }) => {
                self.s.blocked_plans += 1;
                if let Some(e) = self.idx.retry_retirements() {
                    panic!("a retirement keeps failing: {e}");
                }
                self.s.retries += 1;
                return true;
            }
            Err(MergeBlocked::JobInFlight) => unreachable!("one job at a time"),
        };
        let (served, runs) = (self.idx.physical_rows().served, self.idx.run_count());
        let before = self.window();
        if self.heap() as u64 + flush_bound(&self.idx, F) + plan.bytes() > self.prof.left {
            self.s.reservations_over += 1;
        }
        let Some(job) = self.idx.merge_runs_begin_planned(&plan).unwrap() else {
            self.s.stale_plans += 1;
            return true;
        };
        let built = job.build(self.dir).unwrap();
        self.jobs += 1;
        let fail = self.fail_cleanup_at == Some(self.jobs);
        if fail {
            skeg_vector::failpoint::arm(skeg_vector::failpoint::WriteFailpoint::DroppedRunRemove);
        }
        let out = self.idx.merge_runs_finish(built).unwrap();
        skeg_vector::failpoint::disarm_all();
        let peak = (process_peak_bytes() - before) as i64;
        if out.cleanup_error().is_some() {
            self.s.cleanup_failures += 1;
            self.s.max_pending_rows = self
                .s
                .max_pending_rows
                .max(self.idx.physical_rows().pending.unwrap_or(usize::MAX));
        }
        assert_eq!(
            fail,
            out.cleanup_error().is_some(),
            "job {}: the cleanup failed only where made to",
            self.jobs
        );
        // A vacuum that leaves no row drops its run.
        let expected = if plan.is_vacuum() {
            [runs, runs - 1]
        } else {
            [runs + 1 - plan.runs(); 2]
        };
        if !expected.contains(&self.idx.run_count()) || self.idx.physical_rows().served > served {
            self.s.publish_errors += 1;
        }
        self.check_reads();
        if peak > plan.bytes() as i64 {
            self.s.jobs_over_plan += 1;
        }
        if plan.rows() > self.s.largest_job.0
            || (plan.rows() == self.s.largest_job.0 && peak > self.s.largest_job.2)
        {
            self.s.largest_job = (plan.rows(), plan.bytes(), peak, plan.is_vacuum(), pressure);
        }
        if plan.is_vacuum() {
            self.s.vacuums += 1;
        } else {
            self.s.merges += 1;
        }
        self.s.pressure_jobs += usize::from(pressure);
        self.s.rewritten_rows += plan.rows();
        self.s.dropped_rows += served - self.idx.physical_rows().served;
        if let Some(r) = self.idx.compact_wal_when_idle() {
            r.unwrap().expect_clean();
            self.s.wal_compactions += 1;
        }
        self.sample();
        true
    }

    /// What a reader sees after a finish: the live count and the last
    /// writes and deletes, exactly.
    fn check_reads(&mut self) {
        if self.idx.len() != self.live_count {
            self.s.publish_errors += 1;
        }
        for &(id, seed) in &self.recent {
            let got = self.idx.get(id).unwrap();
            let same = match (&got, seed.map(unit)) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 1e-6)
                }
                _ => false,
            };
            if !same {
                self.s.publish_errors += 1;
            }
        }
    }

    fn remember(&mut self, id: u64, seed: Option<u64>) {
        self.recent.retain(|&(i, _)| i != id);
        self.recent.push_back((id, seed));
        if self.recent.len() > 16 {
            self.recent.pop_front();
        }
    }

    fn refuse(&mut self, why: &'static str) -> bool {
        *self.s.refusals.entry(why).or_default() += 1;
        false
    }

    /// Admission of a write: maintenance under pressure until it fits, else
    /// a refusal naming the limit.
    fn admit(&mut self, delete: bool) -> bool {
        loop {
            let p = self.idx.physical_rows().served + self.idx.delta_len();
            let full = if delete {
                self.idx.tombstone_count() + 1 > self.prof.t_max
            } else {
                p + 1 > self.prof.p_max
            };
            if !full {
                return true;
            }
            if delete {
                self.s.pressure_t += 1;
            } else {
                self.s.pressure_p += 1;
            }
            if !self.maintain_once(true) {
                return self.refuse(if delete {
                    "T_max, no dead copy in a run within R"
                } else {
                    "P_max, every copy live"
                });
            }
        }
    }

    fn flush(&mut self) {
        if self.idx.delta_len() == 0 {
            return;
        }
        while self.idx.run_count() + 1 > self.prof.k {
            self.s.pressure_k += 1;
            if !self.maintain_once(true) {
                self.refuse("K, no two runs fit R");
                return;
            }
        }
        let rows = self.idx.delta_len();
        let before = self.window();
        let job = self.idx.flush_begin().unwrap().unwrap();
        let built = job.build(self.dir).unwrap();
        self.idx.flush_finish(built).unwrap().expect_clean();
        let peak = (process_peak_bytes() - before) as i64;
        self.s.flush_peak_max = self.s.flush_peak_max.max(peak);
        if peak > flush_bound(&self.idx, rows) as i64 {
            self.s.flushes_over_bound += 1;
        }
        self.s.flushes += 1;
        self.s.flushed_rows += rows;
        self.sample();
    }

    /// A write as the consumer makes one: admitted, applied, flushed at `F`, then one
    /// bounded job without pressure.
    fn write(&mut self, id: u64, seed: u64) {
        if !self.admit(false) {
            return;
        }
        self.idx.insert(id, &unit(seed)).unwrap();
        if !std::mem::replace(&mut self.live[id as usize], true) {
            self.live_count += 1;
        }
        self.remember(id, Some(seed));
        self.after_write();
    }

    fn delete(&mut self, id: u64) {
        if !self.admit(true) {
            return;
        }
        self.idx.delete(id).unwrap();
        if std::mem::replace(&mut self.live[id as usize], false) {
            self.live_count -= 1;
        }
        self.remember(id, None);
        self.after_write();
    }

    fn after_write(&mut self) {
        if self.idx.delta_len() >= F {
            self.flush();
            self.maintain_once(false);
        }
    }

    fn drain(&mut self) {
        self.flush();
        while self.maintain_once(false) {}
        if let Some(r) = self.idx.compact_wal_when_idle() {
            r.unwrap().expect_clean();
            self.s.wal_compactions += 1;
        }
        self.sample();
    }

    fn report(&mut self, phase: &str, secs: f64) {
        self.window();
        let pr = self.idx.physical_rows();
        let live = self.live.iter().filter(|&&l| l).count();
        assert_eq!(self.idx.len(), live, "{phase}: live rows");
        let s = &self.s;
        println!(
            "PROFILE {{\"phase\":\"{phase}\",\"seconds\":{secs:.1},\"live\":{live},\"served\":{},\"pending\":{:?},\"runs\":{},\"tombstones\":{},\"delta\":{},\"wal_records\":{},\"heap\":{},\"resident_est\":{},\"bound_now\":{},\"max_rss\":{},\"flushes\":{},\"flushed_rows\":{},\"flush_peak_max\":{},\"flushes_over_bound\":{},\"merges\":{},\"vacuums\":{},\"pressure_jobs\":{},\"rewritten_rows\":{},\"dropped_rows\":{},\"stale_plans\":{},\"wal_compactions\":{},\"cleanup_failures\":{},\"largest_job\":{{\"rows\":{},\"plan_bytes\":{},\"peak\":{},\"vacuum\":{},\"pressure\":{}}},\"jobs_over_plan\":{},\"max_runs\":{},\"max_served\":{},\"max_tombstones\":{},\"max_resident_est\":{},\"max_heap\":{},\"max_heap_bound\":{},\"heap_over_bound\":{},\"refusals\":{:?}}}",
            pr.served,
            pr.pending,
            self.idx.run_count(),
            self.idx.tombstone_count(),
            self.idx.delta_len(),
            self.idx.wal_records(),
            self.heap(),
            self.idx.resident_bytes(),
            resident_bound(
                pr.served + self.idx.delta_len(),
                self.idx.tombstone_count(),
                self.idx.run_count()
            ),
            max_rss(),
            s.flushes,
            s.flushed_rows,
            s.flush_peak_max,
            s.flushes_over_bound,
            s.merges,
            s.vacuums,
            s.pressure_jobs,
            s.rewritten_rows,
            s.dropped_rows,
            s.stale_plans,
            s.wal_compactions,
            s.cleanup_failures,
            s.largest_job.0,
            s.largest_job.1,
            s.largest_job.2,
            s.largest_job.3,
            s.largest_job.4,
            s.jobs_over_plan,
            s.max_runs,
            s.max_served,
            s.max_tombstones,
            s.max_resident_est,
            s.max_heap,
            s.max_heap_bound,
            s.heap_over_bound,
            s.refusals
        );
    }
}

/// Ingest of 10^6 rows, drained; then a bounded churn of 250 000 overwrites
/// and 50 000 deletes of ids drawn uniformly, interleaved one delete in six,
/// drained again. Every job and flush measured against its bound; the heap
/// against the conservative count; the run count against K.
#[test]
#[ignore = "a measure, in release, alone: cargo test --release -p skeg-server --lib -- shard::filtered_profile_tests::filtered_profile --exact --include-ignored --nocapture"]
fn filtered_profile() {
    // A smaller run (the smoke) sets the rows, the churn, a smaller R and
    // P_max or T_max to reach a pressure, and a job whose cleanup fails once.
    let rows = env("SKEG_Q1_ROWS").unwrap_or(LIVE);
    let churn = env("SKEG_Q1_CHURN").unwrap_or(300_000);
    let p_max = env("SKEG_Q1_P_MAX").unwrap_or(rows + rows / 5);
    let t_max = env("SKEG_Q1_T_MAX").unwrap_or(rows * T_PER_MILLION / LIVE);
    let r_at_most = env("SKEG_Q1_R").unwrap_or(usize::MAX);
    let fail_cleanup_at = env("SKEG_Q1_FAIL_CLEANUP_AT");
    // `p` or `t`: the limit the smoke must hit. A pressure job on one frees
    // room on the other, so one smoke reaches one of them.
    let expect_pressure = std::env::var("SKEG_Q1_EXPECT_PRESSURE").ok();
    let dir = tempfile::TempDir::new().unwrap();
    let base = process_live_bytes();
    process_reset_peak();
    let mut idx = DiskVamanaIndex::create_empty(dir.path(), DIM, 64).unwrap();
    idx.set_auto_flush(false);
    let prof = Profile::choose(&idx, p_max, t_max, r_at_most);
    let (h, rw_f, rw_r) = (
        prof.r / 2,
        flush_bound(&idx, F),
        idx.rewrite_working_set_bytes(prof.r),
    );
    let at_cap = resident_bound(p_max, t_max, prof.k);
    println!(
        "PROFILE {{\"phase\":\"profile\",\"dim\":{DIM},\"live\":{rows},\"F\":{F},\"R\":{},\"H\":{h},\"P_max\":{},\"T_max\":{},\"S\":{},\"B\":{},\"K\":{},\"left\":{},\"resident_cap\":{RESIDENT_CAP},\"resident_bound_at_cap\":{at_cap},\"rw_F\":{rw_f},\"rw_R\":{rw_r},\"invariant\":{},\"row\":{ROW},\"tombstone\":{TOMBSTONE},\"delta_row\":{DELTA_ROW},\"run\":{RUN},\"query_cache\":{DEFAULT_QUERY_CACHE_BYTES},\"rows\":{rows},\"churn\":{churn}}}",
        prof.r,
        prof.p_max,
        prof.t_max,
        p_max / (h + 1) + 1,
        prof.r.div_ceil(F),
        prof.k,
        prof.left,
        at_cap + rw_f + rw_r
    );
    let mut d = Driver {
        idx,
        dir: dir.path(),
        prof,
        base,
        s: Stats::default(),
        live: vec![false; rows],
        live_count: 0,
        recent: std::collections::VecDeque::new(),
        jobs: 0,
        fail_cleanup_at,
    };

    let t = Instant::now();
    for id in 0..rows as u64 {
        d.write(id, id);
        if id % 100_000 == 99_999 {
            d.report("ingest", t.elapsed().as_secs_f64());
        }
    }
    d.report("ingest", t.elapsed().as_secs_f64());
    let t = Instant::now();
    d.drain();
    d.report("drain", t.elapsed().as_secs_f64());

    let t = Instant::now();
    let mut x = 0x5EED_u64;
    for i in 0..churn as u64 {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let id = (x >> 33) % rows as u64;
        if i % 6 == 5 {
            d.delete(id);
        } else {
            d.write(id, (1 << 40) + i);
        }
        if i % 50_000 == 49_999 {
            d.report("churn", t.elapsed().as_secs_f64());
        }
    }
    d.report("churn", t.elapsed().as_secs_f64());
    let t = Instant::now();
    d.drain();
    d.report("drain after churn", t.elapsed().as_secs_f64());

    let s = &d.s;
    println!(
        "PROFILE-CHECKS {{\"jobs\":{},\"reservations_over\":{},\"publish_errors\":{},\"cleanup_failures\":{},\"max_pending_rows\":{},\"blocked_plans\":{},\"retries\":{},\"pending_now\":{:?},\"pressure_p\":{},\"pressure_t\":{},\"pressure_k\":{},\"pressure_jobs\":{},\"refusals\":{:?}}}",
        d.jobs,
        s.reservations_over,
        s.publish_errors,
        s.cleanup_failures,
        s.max_pending_rows,
        s.blocked_plans,
        s.retries,
        d.idx.physical_rows().pending,
        s.pressure_p,
        s.pressure_t,
        s.pressure_k,
        s.pressure_jobs,
        s.refusals
    );
    assert_eq!(
        s.publish_errors, 0,
        "a read not as the model has it after a finish"
    );
    assert_eq!(s.reservations_over, 0, "a job begun past the budget left");
    assert_eq!(
        d.idx.physical_rows().pending_runs,
        0,
        "a retirement left pending"
    );
    if fail_cleanup_at.is_some() {
        assert_eq!(
            (s.cleanup_failures, s.blocked_plans, s.retries),
            (1, 1, 1),
            "the failed cleanup, the plan it blocked, its retry"
        );
    }
    match expect_pressure.as_deref() {
        None => {}
        Some("p") => assert!(
            s.pressure_p > 0 && s.pressure_jobs > 0,
            "the smoke reached no pressure on P"
        ),
        Some("t") => assert!(
            s.pressure_t > 0 && s.pressure_jobs > 0,
            "the smoke reached no pressure on T"
        ),
        Some(other) => panic!("SKEG_Q1_EXPECT_PRESSURE is p or t, not {other:?}"),
    }
    assert_eq!(s.jobs_over_plan, 0, "a job past its plan");
    assert_eq!(s.flushes_over_bound, 0, "a flush past its bound");
    assert_eq!(s.heap_over_bound, 0, "the heap past the conservative count");
    assert!(
        s.max_heap as u64 <= prof.left,
        "heap peak {} past the budget left {}",
        s.max_heap,
        prof.left
    );
    assert!(
        s.max_runs <= prof.k,
        "runs {} past K {}",
        s.max_runs,
        prof.k
    );
}

/// The heap a run holds beside its rows, fresh and after a reopen (the consumer
/// measures an index it reopened): the same 65 536 rows in sixteen runs,
/// then in one, with 576 delta rows on top as the consumer's profile had, the row caches set
/// apart (they come out of the query-cache budget). Equal id-map buckets
/// either way: 16 tables of 8192 buckets, or one of 131 072. One line per
/// state with the engine's breakdown, and the per-run differences.
#[test]
#[ignore = "a measure, in release, alone: cargo test --release -p skeg-server --lib -- shard::filtered_profile_tests::per_run_heap --exact --include-ignored --nocapture"]
fn per_run_heap() {
    let dir = tempfile::TempDir::new().unwrap();
    let base = process_live_bytes();
    let mut idx = DiskVamanaIndex::create_empty(dir.path(), DIM, 64).unwrap();
    idx.set_auto_flush(false);
    for id in 0..16 * F as u64 + 576 {
        idx.insert(id, &unit(id)).unwrap();
        if idx.delta_len() == F {
            let job = idx.flush_begin().unwrap().unwrap();
            idx.flush_finish(job.build(dir.path()).unwrap())
                .unwrap()
                .expect_clean();
        }
    }
    let line = |what: &str, idx: &DiskVamanaIndex| -> (i64, i64) {
        let heap = (process_live_bytes() - base) as i64;
        let census = idx.census();
        let caches: i64 = census
            .iter()
            .filter(|(n, _, _)| n.ends_with("cache_heap"))
            .map(|&(_, b, _)| b as i64)
            .sum();
        let m = idx.memory_breakdown();
        let census: Vec<String> = census
            .iter()
            .map(|(n, l, c)| format!("\"{n}\":[{l},{c}]"))
            .collect();
        println!(
            "PER-RUN {{\"state\":\"{what}\",\"runs\":{},\"delta\":{},\"heap\":{heap},\"caches\":{caches},\"resident\":{},\"graph_heap\":{},\"quant_heap\":{},\"ids_versions_maps_heap\":{},\"mutable_heap\":{},\"census\":{{{}}}}}",
            idx.run_count(),
            idx.delta_len(),
            idx.resident_bytes(),
            m.graph_heap,
            m.quant_heap,
            m.ids_versions_maps_heap,
            m.mutable_heap,
            census.join(",")
        );
        (heap - caches, idx.resident_bytes() as i64)
    };
    let reopen = |idx: DiskVamanaIndex| {
        drop(idx);
        let mut idx = DiskVamanaIndex::open(dir.path()).unwrap();
        idx.set_auto_flush(false);
        idx
    };
    let many = line("16 runs", &idx);
    let idx = reopen(idx);
    let many_reopened = line("16 runs, reopened", &idx);
    let mut idx = idx;
    let plan = idx.runs_merge_plan(16 * F, false).unwrap().unwrap();
    assert_eq!(plan.runs(), 16);
    let job = idx.merge_runs_begin_planned(&plan).unwrap().unwrap();
    idx.merge_runs_finish(job.build(dir.path()).unwrap())
        .unwrap()
        .expect_clean();
    let one = line("1 run", &idx);
    let idx = reopen(idx);
    let one_reopened = line("1 run, reopened", &idx);
    let per = |a: (i64, i64), b: (i64, i64)| ((a.0 - b.0) / 15, (a.1 - b.1) / 15);
    let (fresh, reopened) = (per(many, one), per(many_reopened, one_reopened));
    println!(
        "PER-RUN {{\"fresh\":{{\"heap_less_caches\":{},\"resident\":{}}},\"reopened\":{{\"heap_less_caches\":{},\"resident\":{}}},\"bound\":{RUN}}}",
        fresh.0, fresh.1, reopened.0, reopened.1
    );
    assert!(
        fresh.0.max(reopened.0) <= RUN as i64,
        "a run holds {fresh:?} / {reopened:?} past the bound {RUN}"
    );
}
