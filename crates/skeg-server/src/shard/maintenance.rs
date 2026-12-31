// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The LSM ladder: one maintenance decision per vindex per tick, cheapest
//! rung first (flush, delete-patch, runs-merge, consolidate), the fold
//! budget that admits the off-thread builds, and the begin/build/finish
//! protocol that keeps the shard thread free while a build runs.
//!
//! Items shared with sibling shard modules are `pub(super)` and re-imported
//! by the parent; the begin/build/finish state remains private here.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use tracing::error;

use super::{
    DELETE_PATCH_DEAD_DIVISOR, DELETE_PATCH_MIN_BASE, IDLE_CONSOLIDATE_MIN, RUNS_MERGE_TRIGGER,
    VectorBackend, VectorEntry,
};

/// One maintenance decision for one vindex, off the request path.
///
/// Priority, cheapest first, and the order is the whole point:
///   1. flush (L0), delta past `FLUSH_ROWS`. The common case under ingest; it
///      keeps the flat delta scan small and builds no graph on the shard thread.
///   2. delete-patch (L3), dead base rows past the tombstone threshold. Reuses
///      the surviving edges; measured 10,6x the fold at 1% dead, 4,5x at 3%.
///   3. runs-merge (L2), runs piling up while the base is fine. O(runs), the
///      base is never touched.
///   4. consolidate, only when the runs have really grown to base size. Folds
///      everything into a fresh base and truncates the WAL. This is the one
///      that costs O(live), so it goes last.
///
/// Checked any earlier, the fold would keep the two cheap paths from getting a
/// turn whenever it is due. It has no idle clause either: with one, a store
/// going quiet with 4096 pending rows would rebuild itself entirely; a quiet
/// store does not need that, it needs its runs not to pile up, which is (3).
///
/// The fold stays for the regime it was measured winning in: above roughly a
/// quarter of the base dead, delete-patch loses (0,3x at 40%), and once the
/// runs have grown to base size there is nothing left to reuse.
///
/// One operation per vindex per tick. Returns whether a consolidate ran, which
/// is what tells the caller to reset this vindex's idle tracking.
///
/// This is a named function rather than a block inside the idle loop because
/// it decides flush against consolidate against merge against patch, which
/// makes it the code most likely to be read during a memory or latency
/// incident. Inlined, it appeared in traces as `run_shard::{{closure}}::{{closure}}`.
#[cfg(test)]
pub(super) async fn maintenance_tick(
    arc: &VectorEntry,
    vdir: &Path,
    shard_id: usize,
    idle: bool,
) -> Option<Rung> {
    maintenance_tick_at(arc, vdir, shard_id, idle, super::FLUSH_ROWS).await
}

/// The LSM state one tick decides from, read once under one lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LsmState {
    pub(super) delta: usize,
    pub(super) wal_records: usize,
    pub(super) runs: usize,
    pub(super) run_rows: usize,
    /// Live tombstones, over every layer: what makes a run dirty.
    pub(super) tombs: usize,
    /// Dead base rows: deleted, or rewritten by a newer copy (the rows
    /// delete-patch and the fold reclaim), each once.
    pub(super) base_dead: usize,
    pub(super) base: usize,
    /// Consecutive ticks a due merge has lost to the flush.
    pub(super) flush_streak: u64,
    /// No write since the previous sweep: the index's write stamp, which
    /// every insert, overwrite and delete moves, did not change.
    pub(super) quiet: bool,
    /// The base is large enough for a router and has none.
    pub(super) wants_ivf: bool,
    /// Edges built in another space than the one the index now has: only a
    /// full fold builds them again.
    pub(super) edges_outdated: bool,
}

/// One rung of the maintenance ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rung {
    RunsMerge,
    Flush,
    DeletePatch,
    Consolidate,
    /// The WAL rewritten to the recoverable state, on a store whose delta is
    /// empty: rows inserted and deleted again leave records no other rung
    /// would ever remove.
    CompactWal,
    /// The IVF router of a base that lacks one, on a quiet store: a sidecar
    /// refused at open, or never built, would otherwise stay missing until
    /// the next fold, and a quiet store folds nothing.
    Ivf,
}

impl LsmState {
    /// The state of `backend`, read at once.
    pub(super) fn of(backend: &super::VectorBackend, flush_streak: u64, quiet: bool) -> Self {
        Self {
            delta: backend.delta_len(),
            wal_records: backend.wal_records(),
            runs: backend.run_count(),
            run_rows: backend.run_rows(),
            tombs: backend.tombstone_count(),
            base_dead: backend.base_dead_count(),
            base: backend.main_len(),
            flush_streak,
            quiet,
            wants_ivf: backend.wants_ivf(),
            edges_outdated: backend.edges_outdated(),
        }
    }

    /// Count OR mass. The count alone left a single fat dirty run untouched
    /// forever - one run is not "four runs" however much garbage it holds. A
    /// lone run is only OFFERED; whether it is dirty enough to rewrite is
    /// decided in `merge_runs_begin`, from the survivor set, where the number
    /// is exact.
    fn merge_due(&self) -> bool {
        self.runs >= RUNS_MERGE_TRIGGER || (self.runs >= 1 && self.tombs > 0)
    }

    /// Past roughly a quarter of the base dead, delete-patch is in its
    /// measured losing regime (0.3x at 40%), so a heavy-dead base goes
    /// straight to the full fold. Without this arm nothing would ever reclaim
    /// a heavily-tombstoned base: the geometric trigger only watches runs.
    fn heavy_dead(&self) -> bool {
        self.base >= DELETE_PATCH_MIN_BASE && self.base_dead * 4 > self.base
    }

    fn consolidate_due(&self) -> bool {
        self.run_rows >= self.base.max(IDLE_CONSOLIDATE_MIN)
            || self.heavy_dead()
            || self.edges_outdated
    }

    fn delete_patch_due(&self) -> bool {
        self.base >= DELETE_PATCH_MIN_BASE
            && self.base_dead >= self.base / DELETE_PATCH_DEAD_DIVISOR
            && self.base_dead * 4 <= self.base
    }
}

/// The rungs due this tick, in the order to attempt them. PURE: no I/O, no
/// lock, no clock.
///
/// Separated from the doing for two reasons.
///
/// The decision is what the tests care about, and testing it through real
/// maintenance walks ONE trajectory through the state space at the cost of a
/// graph build per step. Against a function the space itself can be swept.
///
/// And a list cannot repeat itself by accident. A ladder of branches can reach
/// `runs-merge` from two places: once as the anti-starvation attempt, and
/// again further down where `runs >= RUNS_MERGE_TRIGGER` is still true. The
/// second would be reachable ONLY as a duplicate - `runs >=
/// RUNS_MERGE_TRIGGER` implies `merge_due`, and getting past the flush rung
/// requires `!flush_due`, which is exactly when the first attempt already
/// fired. So it would re-run an operation that has just declined, and that
/// refusal costs a full survivor set - one hash insert per row of every run -
/// under the write lock.
///
/// Cheap first, expensive last. The fold rebuilds the whole base and costs
/// O(live); the other three are proportional to what changed. Checking the
/// fold first would mean that whenever it is due the cheap paths never get a
/// turn.
pub(super) fn ladder_plan(s: &LsmState, flush_rows: usize) -> Vec<Rung> {
    let mut plan = Vec::with_capacity(2);
    // Cardinality bounds query cost; WAL record count bounds recovery and
    // disk cost. Repeatedly overwriting fewer than `flush_rows` ids grows the
    // latter without changing the former, so either kind of debt must flush.
    //
    // And a delta under both, once the writes stop: nothing else would ever
    // take it in. No run means no merge, and the fold waits for runs the size
    // of the base, so the rows written after the last maintenance that took
    // any stayed in the flat delta for good, scanned by every query - the
    // slow states after ingest. Only when quiet: a store still being written
    // flushes at the threshold, not a few rows per tick.
    let flush_due = s.delta >= flush_rows
        || (s.delta > 0 && s.wal_records >= flush_rows)
        || (s.delta > 0 && s.quiet);
    let merge_due = s.merge_due();

    // Flush and merge ALTERNATE when both are due.
    //
    // Every rung ends the tick, so a permanently hot rung starves every rung
    // below it. Under sustained write churn the delta is ALWAYS over the flush
    // threshold, so without alternation the tick takes the flush branch
    // forever - and each flush adds a run. Measured on the churn gate in that
    // regime: runs climbed 0 -> 33 over ten turnovers and never merged, and
    // recall fell 0.9925 -> 0.7180 alongside.
    //
    // The MECHANISM of that fall is not isolated. A short beam over run graphs
    // is one reading; unfiltered search scoring candidates against SUPERSEDED
    // vectors explains it at least as well, since a shortlist drawn from many
    // runs is then contaminated by stale copies. Run debt exposes such a
    // defect; calling it the cause is a claim nobody measured. What the gate
    // shows is the correlation and that alternation holds the count flat, and
    // the store stays correct throughout (0/120 stale) - starvation, not
    // corruption.
    //
    // A ceiling alone is NOT enough, and the measurement says so: run counts an
    // operator reads are SUMMED across shards, so the "33 runs" are four per
    // shard - under any per-shard ceiling worth having, and already at the
    // ordinary merge trigger. The rung is due every tick and loses every tick.
    //
    // So the flush still wins normally, but it cannot win TWICE in a row while
    // a merge is due. Under sustained churn that gives the merge every other
    // tick, which keeps the count flat, and needs no threshold guessed right.
    let starved = s.flush_streak >= 1;
    if merge_due && (!flush_due || starved) {
        plan.push(Rung::RunsMerge);
    }
    if flush_due {
        plan.push(Rung::Flush);
    }
    // With the delta empty no flush is due, yet the WAL keeps every insert
    // and delete of rows that came and went, and a tombstone each. Rewritten
    // once it holds `flush_rows` more records than a reopen needs (one per
    // live tombstone), so the rewrite always removes at least that many.
    if s.delta == 0 && s.wal_records >= s.tombs + flush_rows {
        plan.push(Rung::CompactWal);
    }
    if s.delete_patch_due() {
        plan.push(Rung::DeletePatch);
    }
    if s.consolidate_due() {
        plan.push(Rung::Consolidate);
    }
    // Last, and only on a quiet store with nothing else to do: a k-means over
    // the base, which a fold would also do once it ran, except that a quiet
    // store does not fold.
    if plan.is_empty() && s.quiet && s.wants_ivf {
        plan.push(Rung::Ivf);
    }
    plan
}

/// The tick with the flush threshold as a parameter.
///
/// The invariant worth protecting here is the LADDER'S CHOICE, not the work
/// it schedules - and driving real maintenance past a 4096-row threshold
/// twenty times takes half an hour, which is how the starvation test ended up
/// too slow to run and therefore protecting nothing. With the threshold as an
/// argument the same decision sequence is exercised in seconds.
///
/// Returns the rung that actually did work this tick, or `None`. Only
/// `Some(Rung::Consolidate)` means a fold happened, which is what the shard
/// loop's idle tracking asks; a flush or a patch is work too, and a test
/// asserting which of them ran reads it here rather than from a process-wide
/// counter another test may be moving.
#[cfg(test)]
pub(super) async fn maintenance_tick_at(
    arc: &VectorEntry,
    vdir: &Path,
    shard_id: usize,
    idle: bool,
    flush_rows: usize,
) -> Option<Rung> {
    maintenance_tick_of(arc, vdir, shard_id, idle, flush_rows, false).await
}

/// [`maintenance_tick_at`], and with `flush_only` nothing but the flush: the
/// store a conversion is writing. A flush keeps every tombstone (its WAL
/// rewrite emits each one); a merge, a patch or a fold may drop those of
/// ids no layer holds, and a conversion's tombstones must reach its
/// verification as the source held them.
pub(super) async fn maintenance_tick_of(
    arc: &VectorEntry,
    vdir: &Path,
    shard_id: usize,
    idle: bool,
    flush_rows: usize,
    flush_only: bool,
) -> Option<Rung> {
    maintenance_tick_admitted(arc, vdir, shard_id, idle, flush_rows, flush_only, false).await
}

/// [`maintenance_tick_at`], each rung waiting for the fold budget instead of
/// giving up the tick when another job holds it: the ladder's own choice,
/// taken whatever else is folding.
#[cfg(test)]
pub(super) async fn maintenance_tick_waiting(
    arc: &VectorEntry,
    vdir: &Path,
    shard_id: usize,
    idle: bool,
    flush_rows: usize,
) -> Option<Rung> {
    maintenance_tick_admitted(arc, vdir, shard_id, idle, flush_rows, false, true).await
}

/// Flush at most `rows` rows of the delta. `label` names the estimate
/// reserved: `flush` for the whole delta, one of [`PART_FLUSHES`](super::PART_FLUSHES)
/// for a part of it.
async fn serving_flush(
    arc: &VectorEntry,
    vdir: &Path,
    shard_id: usize,
    wait: bool,
    label: &str,
    rows: usize,
) -> MaintenanceOutcome {
    let d = vdir.to_path_buf();
    off_thread_maintenance_admitted(
        arc,
        label,
        shard_id,
        wait,
        move |b| b.flush_begin_at_most(rows),
        move |job| job.build(&d),
        super::VectorBackend::flush_finish,
    )
    .await
}

async fn maintenance_tick_admitted(
    arc: &VectorEntry,
    vdir: &Path,
    shard_id: usize,
    idle: bool,
    flush_rows: usize,
    flush_only: bool,
    wait: bool,
) -> Option<Rung> {
    // Every lock this function and its callees take on the shard's runtime
    // is taken asynchronously: a search walk holding it on the pool keeps
    // this task waiting and the runtime free for every other request.
    let state = {
        let g = arc.read_async().await;
        LsmState::of(&g.backend, g.flush_streak.load(Ordering::Relaxed), idle)
    };
    let merge_due = state.merge_due();

    for rung in ladder_plan(&state, flush_rows) {
        if flush_only && rung != Rung::Flush {
            continue;
        }
        let d = vdir.to_path_buf();
        match rung {
            Rung::RunsMerge => {
                let outcome = off_thread_maintenance_admitted(
                    arc,
                    "runs-merge",
                    shard_id,
                    wait,
                    super::VectorBackend::merge_runs_begin,
                    move |job| job.build(&d),
                    super::VectorBackend::merge_runs_finish,
                )
                .await;
                // ONLY a merge that actually ran consumes the tick.
                //
                // `NotNeeded` means the exact check said there is nothing worth
                // rewriting - a clean run offered by a coarse trigger - and
                // treating that as work done left a run past the consolidate
                // threshold sitting there tick after tick. `BudgetBusy` and
                // `Failed` must not stop the flush either: that would trade the
                // starvation this removes for the one below it.
                if outcome == MaintenanceOutcome::Ran {
                    arc.read_async()
                        .await
                        .flush_streak
                        .store(0, Ordering::Relaxed);
                    return Some(Rung::RunsMerge);
                }
            }
            Rung::Flush if flush_only => {
                let outcome = converted_flush(arc, vdir, shard_id, false, 1).await;
                return (outcome == MaintenanceOutcome::Ran).then_some(Rung::Flush);
            }
            Rung::Flush => {
                // No abort: the engine gives a failed flush's rows back itself
                // - from its finish before the commit, or at the next begin
                // when the job was dropped (failed build, cancelled caller).
                let mut outcome = serving_flush(arc, &d, shard_id, wait, "flush", usize::MAX).await;
                // With no memory to flush the whole delta, a part of it: the
                // rows it takes leave the heap, so the rest soon fits. Asked
                // for whole at every tick, a delta loaded under a tight limit
                // would be refused at every tick and never leave. At most as
                // many parts as a merge takes, which then gets its turn. A
                // smaller part when that is all there is room for.
                let mut ran = false;
                for _ in 0..RUNS_MERGE_TRIGGER {
                    if outcome != MaintenanceOutcome::BudgetBusy {
                        break;
                    }
                    let held = arc.with_read(|idx| idx.backend.delta_len()).await;
                    for (label, rows) in super::PART_FLUSHES {
                        if outcome == MaintenanceOutcome::BudgetBusy && held > rows {
                            outcome = serving_flush(arc, &d, shard_id, wait, label, rows).await;
                        }
                    }
                    if outcome != MaintenanceOutcome::Ran {
                        break;
                    }
                    ran = true;
                    outcome = serving_flush(arc, &d, shard_id, wait, "flush", usize::MAX).await;
                }
                if merge_due {
                    arc.read_async()
                        .await
                        .flush_streak
                        .fetch_add(1, Ordering::Relaxed);
                }
                return (ran || outcome == MaintenanceOutcome::Ran).then_some(Rung::Flush);
            }
            Rung::DeletePatch => {
                let outcome = off_thread_maintenance_admitted(
                    arc,
                    "delete-patch",
                    shard_id,
                    wait,
                    super::VectorBackend::delete_patch_begin,
                    move |job| job.build(&d),
                    super::VectorBackend::delete_patch_finish,
                )
                .await;
                return (outcome == MaintenanceOutcome::Ran).then_some(Rung::DeletePatch);
            }
            Rung::Consolidate => {
                // The threads follow the load the fold competes with when its
                // build starts (`fold_pace`): writes not quiet keep it to the
                // serving cap, searches to what they leave.
                let ran = off_thread_maintenance_admitted(
                    arc,
                    "consolidate",
                    shard_id,
                    wait,
                    super::VectorBackend::consolidate_begin,
                    move |job| {
                        let cap = super::fold_pace::fold_threads(&d, idle);
                        job.build_with_thread_cap(&d, cap)
                    },
                    super::VectorBackend::consolidate_finish,
                )
                .await;
                if ran == MaintenanceOutcome::Ran
                    && arc.with_read(|idx| idx.backend.wants_ivf()).await
                {
                    // Base changed: rebuild the IVF router off the request path
                    // AND off the write lock. `begin` dups the fd, `build` runs
                    // k-means off-thread, `finish` swaps under a short lock.
                    off_thread_maintenance_admitted(
                        arc,
                        "ivf",
                        shard_id,
                        wait,
                        |b| b.ivf_begin(),
                        skeg_vector::IvfJob::build,
                        super::VectorBackend::ivf_finish,
                    )
                    .await;
                }
                // `Ran`, not just "attempted": with the fold budget a due
                // consolidate can skip its tick, and reporting it as done would
                // reset the caller's idle tracking over work that never
                // happened. The retry is the next tick.
                return (ran == MaintenanceOutcome::Ran).then_some(Rung::Consolidate);
            }
            Rung::CompactWal => {
                // Under the write lock, as a flush's finish rewrites the WAL:
                // the cost is one record per live tombstone, the delta being
                // empty. Same refusals as any job: a dropped index, or a copy
                // kept as it is for a conversion.
                let mut g = arc.write_async().await;
                if g.dropped || !g.takes_writes() {
                    continue;
                }
                match g.backend.compact_wal_when_idle() {
                    // A job holds the log; its own finish rewrites it.
                    None => {}
                    Some(Ok(outcome)) => {
                        if let Some(e) = outcome.cleanup_error() {
                            skeg_telemetry::tick_counter(
                                skeg_telemetry::Counter::MaintenanceCleanupFailures,
                            );
                            tracing::error!(job = "compact-wal", error = %e, "the WAL was rewritten, its directory not synced");
                        }
                        return Some(Rung::CompactWal);
                    }
                    Some(Err(e)) => {
                        error!("shard {shard_id}: compact-wal: {e}");
                        skeg_telemetry::tick_counter(skeg_telemetry::Counter::MaintenanceFailures);
                    }
                }
            }
            Rung::Ivf => {
                let ran = off_thread_maintenance_admitted(
                    arc,
                    "ivf",
                    shard_id,
                    wait,
                    |b| b.ivf_begin(),
                    skeg_vector::IvfJob::build,
                    super::VectorBackend::ivf_finish,
                )
                .await;
                return (ran == MaintenanceOutcome::Ran).then_some(Rung::Ivf);
            }
        }
    }
    None
}

/// Process-wide budget on concurrent HEAVY maintenance builds.
///
/// The per-fold thread cap does not compose: an explicit consolidate
/// broadcasts to every shard, and eight folds at two capped threads each
/// still took the whole machine (measured 947-977% CPU on 10 cores, searches
/// at p50 158 / p99 534 ms for the duration). The cap protects against one
/// fold; this protects against the broadcast, by letting at most
/// `SKEG_FOLD_CONCURRENCY` heavy builds run at once and queueing the rest.
///
/// Flushes are exempt from this CPU/concurrency gate: they are frequent,
/// cheap, and gating them behind a parked fold would stall ingest. They still
/// reserve their complete working set in the byte governor. The trade is
/// explicit: a gated broadcast takes longer wall-clock (shards serialise),
/// and in exchange the queries keep most of the machine. Waiting is safe here
/// because both concurrency permits are acquired before `begin`, while no
/// vindex lock or snapshot is held.
/// The process-wide fold budget, for a test that holds it.
#[cfg(test)]
pub(super) fn fold_budget_for_tests() -> &'static tokio::sync::Semaphore {
    fold_budget()
}

/// How many permits the fold budget holds in the test binary.
#[cfg(test)]
pub(super) fn fold_budget_size_for_tests() -> usize {
    fold_concurrency()
}

/// Default of `maintenance.fold_concurrency`.
pub const DEFAULT_FOLD_CONCURRENCY: usize = 2;

/// The folds in force: installed once, or read when the budget is made.
static FOLD_CONCURRENCY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Set how many folds the process runs at once
/// (`maintenance.fold_concurrency`), once, before the first fold. `Err` with
/// the count already in force when they differ, or with `n` itself when it
/// is not a semaphore's count.
pub fn install_fold_concurrency(n: usize) -> Result<(), usize> {
    if !(1..=tokio::sync::Semaphore::MAX_PERMITS).contains(&n) {
        return Err(n);
    }
    match *FOLD_CONCURRENCY.get_or_init(|| n) {
        held if held == n => Ok(()),
        held => Err(held),
    }
}

/// The folds the process runs at once: installed, else
/// `SKEG_FOLD_CONCURRENCY`, else the default.
pub fn fold_concurrency() -> usize {
    *FOLD_CONCURRENCY.get_or_init(|| {
        // In the test binary dozens of tests fold in parallel and two
        // process-wide permits would be contended for the whole run,
        // starving every tick-outcome assertion. The parking behaviour is
        // still proven by the test that drains all permits explicitly.
        let default = if cfg!(test) {
            64
        } else {
            DEFAULT_FOLD_CONCURRENCY
        };
        valid_fold_concurrency(
            std::env::var("SKEG_FOLD_CONCURRENCY").ok().as_deref(),
            default,
        )
    })
}

fn fold_budget() -> &'static tokio::sync::Semaphore {
    static BUDGET: std::sync::OnceLock<tokio::sync::Semaphore> = std::sync::OnceLock::new();
    BUDGET.get_or_init(|| tokio::sync::Semaphore::new(fold_concurrency()))
}

fn valid_fold_concurrency(raw: Option<&str>, default: usize) -> usize {
    raw.and_then(|s| s.parse::<usize>().ok())
        .filter(|n| (1..=tokio::sync::Semaphore::MAX_PERMITS).contains(n))
        .unwrap_or(default)
}

/// The value logs of the stores a conversion opens, recovered one at a time
/// in the process: the conversion's budget holds one shard's recovery at
/// its peak beside what the shards already open keep, not every shard's at
/// once. A serving store's shards never take it.
pub(super) fn converting_opens() -> &'static tokio::sync::Semaphore {
    static ONE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
    &ONE
}

/// The flushes of the stores a conversion writes, one at a time in the
/// process: the conversion's budget holds one flush at its peak, not one
/// per shard. A serving store's flushes never take it.
pub(super) fn converted_flushes() -> &'static tokio::sync::Semaphore {
    static ONE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
    &ONE
}

/// One flush of a store a conversion writes, of at most
/// [`super::CONVERSION_FLUSH_ROWS`] rows, under the conversion's one flush:
/// waited for with `wait`, the attempt busy without. Not begun when, by
/// then, the delta holds fewer than `at_least` rows: another flush took them
/// while this one waited.
///
/// The permit travels with the work: taken by the begin with its job, kept
/// by the build with what it built, given up by the finish. A caller that
/// goes away while the build runs leaves the permit to the build, so no
/// other conversion flush begins until that build is done.
pub(super) async fn converted_flush(
    arc: &VectorEntry,
    vdir: &Path,
    shard_id: usize,
    wait: bool,
    at_least: usize,
) -> MaintenanceOutcome {
    let one = if wait {
        converted_flushes()
            .acquire()
            .await
            .expect("the conversion's flush is never closed")
    } else {
        match converted_flushes().try_acquire() {
            Ok(p) => p,
            Err(_) => return MaintenanceOutcome::BudgetBusy,
        }
    };
    {
        let g = arc.read_async().await;
        if g.backend.delta_len() < at_least.max(1) {
            return MaintenanceOutcome::NotNeeded;
        }
        g.converted_flushing.store(true, Ordering::Release);
    }
    let d = vdir.to_path_buf();
    let outcome = off_thread_maintenance_admitted(
        arc,
        "converted-flush",
        shard_id,
        false,
        move |b| {
            Ok(b.flush_begin_at_most(super::CONVERSION_FLUSH_ROWS)?
                .map(|job| (job, one)))
        },
        move |(job, one)| job.build(&d).map(|built| (built, one)),
        |b, (built, _one)| b.flush_finish(built),
    )
    .await;
    arc.read_async()
        .await
        .converted_flushing
        .store(false, Ordering::Release);
    outcome
}

/// Before a converted row or tombstone is written to `arc`: while the
/// conversion's flush works on the index, its end; for a row, while its
/// delta holds a flush's worth of rows, the flush that takes them, so the
/// delta stops there rather than growing until the budget refuses a row.
/// Refused when the flush has no memory; an error when it cannot otherwise
/// run.
///
/// The index's directory is made only for a flush: a write that goes on
/// allocates nothing here.
pub(super) async fn converted_write_gate(
    arc: &VectorEntry,
    shard_dir: &Path,
    name: &str,
    shard_id: usize,
    row: bool,
) -> Result<(), super::ShardError> {
    let limit = super::CONVERSION_FLUSH_ROWS;
    #[cfg(test)]
    let limit = limit.max(super::CONVERTED_GATE_ROWS.load(Ordering::Acquire));
    loop {
        if arc
            .read_async()
            .await
            .converted_flushing
            .load(Ordering::Acquire)
        {
            // The flush holds the conversion's one permit until it is done.
            // Had its caller gone, the flag outlives it: with the permit
            // held here, no flush is working, and the flag is cleared.
            let _done = converted_flushes()
                .acquire()
                .await
                .expect("the conversion's flush is never closed");
            arc.read_async()
                .await
                .converted_flushing
                .store(false, Ordering::Release);
            continue;
        }
        if !row {
            break;
        }
        let delta = arc.read_async().await.backend.delta_len();
        if delta < limit {
            break;
        }
        match converted_flush(
            arc,
            &shard_dir.join(format!("vindex-{name}")),
            shard_id,
            true,
            limit,
        )
        .await
        {
            MaintenanceOutcome::Ran => {}
            // Taken by another flush while this one waited, or not begun at
            // all: only the second stops the write.
            MaintenanceOutcome::NotNeeded => {
                if arc.read_async().await.backend.delta_len() >= limit {
                    return Err(super::ShardError::Storage(format!(
                        "index {}: the flush its converted rows wait on did not begin",
                        arc.name()
                    )));
                }
            }
            MaintenanceOutcome::BudgetBusy => {
                // The typed refusal, asked again: when the room is there now,
                // the flush is tried again.
                let g = arc.read_async().await;
                let bytes = g.backend.maintenance_working_set_bytes("converted-flush");
                if let Err(rejected) = g.governor.try_reserve(bytes) {
                    return Err(super::ShardError::ConvertedFlush(rejected));
                }
            }
            MaintenanceOutcome::Failed => {
                return Err(super::ShardError::Storage(format!(
                    "index {}: a flush of its converted rows failed",
                    arc.name()
                )));
            }
        }
    }
    Ok(())
}

/// Which maintenance kinds count against the fold budget.
///
/// Everything that rebuilds or rewrites a graph does; the flush only stacks
/// the delta into a run and must never wait behind a fold.
pub(super) fn is_budgeted(label: &str) -> bool {
    matches!(label, "consolidate" | "runs-merge" | "delete-patch" | "ivf")
}

/// What a build that returned an error means for its job. `Interrupted` is a
/// build told to stop because what it built could no longer be published (a
/// fold took a flush's rows): nothing went wrong, so nothing is reported as a
/// failure.
fn build_failure(label: &str, e: &std::io::Error) -> Result<MaintenanceOutcome, String> {
    if e.kind() == std::io::ErrorKind::Interrupted {
        tracing::info!(job = label, "{e}");
        return Ok(MaintenanceOutcome::NotNeeded);
    }
    Err(format!("{label} build failed: {e}"))
}

/// The three phases (begin under a short lock, build off the lock, finish under
/// a short lock), with the error propagated rather than only logged.
///
/// Automatic maintenance can afford to log and retry on the next tick; an
/// explicit command cannot: it has to tell the client what went wrong. One
/// implementation for both: it is the same dance.
///
/// `Ok(false)` means there was nothing to do (begin returned None).
/// What a maintenance attempt actually did. "Nothing to do" and "the budget
/// was busy" are distinct: as one `false`, a priority rung could consume a
/// tick without doing anything AND without letting the rung below it run:
/// starvation traded for starvation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MaintenanceOutcome {
    /// The job ran to completion.
    Ran,
    /// The backend had nothing to do.
    NotNeeded,
    /// The process-wide fold budget, or this vindex's heavy gate, was taken;
    /// retry next tick. The caller MUST consider running a cheaper rung
    /// instead of returning.
    BudgetBusy,
    /// The job ran and FAILED. Distinct from `NotNeeded`: a failed merge
    /// reported as "nothing to do" would hide a real problem from every
    /// signal above it, and would break the rule that only a merge that
    /// actually ran consumes the tick.
    Failed,
}

/// All resources held by a maintenance build. They travel INTO the blocking
/// task and back out with its result: dropping the async caller cannot release
/// a byte/concurrency permit while an already-started `spawn_blocking` job is
/// still allocating (Tokio cannot cancel such a job). A panic drops them while
/// unwinding on the build thread; an ordinary result keeps them through
/// `finish`.
struct MaintenanceGuards {
    _heavy: Option<tokio::sync::OwnedSemaphorePermit>,
    _fold: Option<tokio::sync::SemaphorePermit<'static>>,
    _memory: Option<crate::memory::MemoryReservation>,
}

pub(super) async fn try_off_thread_maintenance<T, B>(
    arc: &VectorEntry,
    label: &str,
    wait_for_budget: bool,
    begin: impl FnOnce(&mut VectorBackend) -> std::io::Result<Option<T>>,
    build: impl FnOnce(T) -> std::io::Result<B> + Send + 'static,
    finish: impl FnOnce(&mut VectorBackend, B) -> skeg_vector::FinishResult,
) -> Result<MaintenanceOutcome, String>
where
    T: Send + 'static,
    B: Send + 'static,
{
    try_off_thread_maintenance_with_abort(arc, label, wait_for_budget, begin, build, finish, |_| {})
        .await
}

pub(super) async fn try_off_thread_maintenance_with_abort<T, B>(
    arc: &VectorEntry,
    label: &str,
    wait_for_budget: bool,
    begin: impl FnOnce(&mut VectorBackend) -> std::io::Result<Option<T>>,
    build: impl FnOnce(T) -> std::io::Result<B> + Send + 'static,
    finish: impl FnOnce(&mut VectorBackend, B) -> skeg_vector::FinishResult,
    abort: impl FnOnce(&mut VectorBackend),
) -> Result<MaintenanceOutcome, String>
where
    T: Send + 'static,
    B: Send + 'static,
{
    try_off_thread_maintenance_with_abort_and_budget(
        arc,
        label,
        wait_for_budget,
        begin,
        build,
        finish,
        abort,
        fold_budget(),
    )
    .await
}

thread_local! {
    /// The value log of the shard this thread runs, and the shard: where the
    /// payload blobs named by the rows a maintenance job publishes live.
    static BLOB_LOG: std::cell::RefCell<Option<(skeg_core::VLog, usize)>> = const { std::cell::RefCell::new(None) };
}

/// Make `vlog` the value log every maintenance job published on this thread
/// syncs first. The shard's thread calls it once, after opening its log.
pub(super) fn install_blob_log(vlog: &skeg_core::VLog, shard: usize) {
    BLOB_LOG.with(|b| *b.borrow_mut() = Some((vlog.clone(), shard)));
}

/// The value log's barrier for a job on `name`, run before it publishes.
/// A thread with no log installed refuses: only a test builds an index by
/// hand with no shard around it.
///
/// The log stays on its thread: the barrier runs as a local task there, and
/// the job only awaits its handle.
async fn payload_barrier(name: &str) -> Result<(), String> {
    let Some((vlog, _shard)) = BLOB_LOG.with(|b| b.borrow().clone()) else {
        return if cfg!(test) {
            Ok(())
        } else {
            Err("no value log on this thread".to_owned())
        };
    };
    crate::fp_at!(
        crate::failpoint::WriteFailpoint::PayloadBarrier,
        name,
        Err("failpoint: payload barrier refused".to_owned())
    );
    tokio::task::spawn_local(async move { vlog.flush().await.map_err(|e| e.to_string()) })
        .await
        .map_err(|e| format!("barrier task: {e}"))??;
    #[cfg(test)]
    note(name, "barrier", None);
    Ok(())
}

/// One event of the payload durability probe: a blob staged (with its row
/// and version), a job's begin, its barrier, its finish.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Noted {
    pub(super) index: String,
    pub(super) what: &'static str,
    /// The shard whose value log this thread holds, if it holds one.
    pub(super) shard: Option<usize>,
    pub(super) row: Option<(u64, u64)>,
}

/// Test probe: each shard directory opened, with its value log's active
/// segment, the key its commit failpoints are armed by.
#[cfg(test)]
pub(super) static VLOG_FILE_KEYS: parking_lot::Mutex<Vec<(std::path::PathBuf, u64)>> =
    parking_lot::Mutex::new(Vec::new());

/// Test probe: the events, in the order they ran.
#[cfg(test)]
pub(super) static PUBLISH_ORDER: parking_lot::Mutex<Vec<Noted>> =
    parking_lot::Mutex::new(Vec::new());

#[cfg(test)]
static PUBLISH_WATCHES: parking_lot::Mutex<Vec<String>> = parking_lot::Mutex::new(Vec::new());

/// Events belong to an explicitly observed index, not to every write in
/// the process. The last observer removes that index's history on drop.
#[cfg(test)]
#[must_use]
pub(super) struct PublishWatch(String);

#[cfg(test)]
pub(super) fn watch_publish(index: &str) -> PublishWatch {
    PUBLISH_WATCHES.lock().push(index.to_owned());
    PublishWatch(index.to_owned())
}

#[cfg(test)]
impl Drop for PublishWatch {
    fn drop(&mut self) {
        // Always lock watches before events, as note does, so a late event
        // cannot be appended after the last observer has removed its data.
        let mut watches = PUBLISH_WATCHES.lock();
        let at = watches
            .iter()
            .position(|name| name == &self.0)
            .expect("registered observer");
        watches.swap_remove(at);
        if !watches.iter().any(|name| name == &self.0) {
            PUBLISH_ORDER.lock().retain(|event| event.index != self.0);
        }
    }
}

#[cfg(test)]
pub(super) fn note(index: &str, what: &'static str, row: Option<(u64, u64)>) {
    let watches = PUBLISH_WATCHES.lock();
    if !watches.iter().any(|name| name == index) {
        return;
    }
    let shard = BLOB_LOG.with(|b| b.borrow().as_ref().map(|(_, s)| *s));
    PUBLISH_ORDER.lock().push(Noted {
        index: index.to_owned(),
        what,
        shard,
        row,
    });
}

pub(super) async fn try_off_thread_maintenance_with_abort_and_budget<T, B>(
    arc: &VectorEntry,
    label: &str,
    wait_for_budget: bool,
    begin: impl FnOnce(&mut VectorBackend) -> std::io::Result<Option<T>>,
    build: impl FnOnce(T) -> std::io::Result<B> + Send + 'static,
    finish: impl FnOnce(&mut VectorBackend, B) -> skeg_vector::FinishResult,
    abort: impl FnOnce(&mut VectorBackend),
    fold_budget: &'static tokio::sync::Semaphore,
) -> Result<MaintenanceOutcome, String>
where
    T: Send + 'static,
    B: Send + 'static,
{
    let mut abort = Some(abort);
    let mut trace = crate::diag_timing::JobTrace::start(crate::diag_timing::job_kind(label));
    // The PER-VINDEX heavy gate comes FIRST, the global budget second.
    //
    // The other order wastes the scarcer resource: a second job on the same
    // index would take a global permit and then park on the local gate,
    // holding a machine-wide permit away from every OTHER index while doing
    // nothing. Taking the local gate first means a permit is only ever held
    // by a job that can proceed. Safe now that the flush is explicitly
    // exempt from both.
    //
    // Cloned under a brief read lock and acquired holding nothing.
    let heavy_sem = if is_budgeted(label) {
        Some(arc.with_read(|idx| Arc::clone(&idx.heavy)).await)
    } else {
        None
    };
    let heavy = match heavy_sem {
        Some(s) if wait_for_budget => Some(
            s.acquire_owned()
                .await
                .expect("per-vindex heavy semaphore is never closed"),
        ),
        Some(s) => {
            if let Ok(p) = s.try_acquire_owned() {
                Some(p)
            } else {
                // Another heavy job owns this vindex. Same contract as a busy
                // global budget: do not consume the tick, let the flush run.
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::MaintenanceBudgetSkips);
                trace.end("refused: index busy");
                return Ok(MaintenanceOutcome::BudgetBusy);
            }
        }
        None => None,
    };
    // Then the global budget - still before the snapshot. `begin` is not free -
    // a runs-merge dups file descriptors, builds the survivor map and bumps
    // run_seq - and taking the permit afterwards meant throwing all of that
    // away, descriptors and sequence gap included, whenever the budget
    // happened to be busy.
    //
    // Waiting here holds NO lock, so reads and writes proceed normally.
    let fold = if is_budgeted(label) {
        if wait_for_budget {
            skeg_telemetry::incr_gauge(skeg_telemetry::Gauge::FoldsWaiting);
            let p = fold_budget.acquire().await;
            skeg_telemetry::decr_gauge(skeg_telemetry::Gauge::FoldsWaiting);
            Some(p.expect("fold budget semaphore is never closed"))
        } else if let Ok(p) = fold_budget.try_acquire() {
            Some(p)
        } else {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::MaintenanceBudgetSkips);
            trace.end("refused: fold budget");
            return Ok(MaintenanceOutcome::BudgetBusy);
        }
    } else {
        None
    };
    trace.admitted();
    // Reserve bytes while the state used for the estimate is still protected,
    // BEFORE `begin`: begin itself copies the adjacency/survivor maps and can
    // be the first large allocation. There is no await under this lock.
    let (job, memory_permit) = {
        let mut g = arc.write_async().await;
        trace.begin_lock();
        if g.dropped {
            trace.end("failed");
            return Err(format!("{label}: the index was dropped"));
        }
        // Every job rewrites the delta log or the segments, which a copy
        // waiting for conversion must keep as they are.
        if !g.takes_writes() {
            trace.end("not needed");
            return Ok(MaintenanceOutcome::NotNeeded);
        }
        let bytes = g.backend.maintenance_working_set_bytes(label);
        // A graph build reads its rows at random, over and over: with no room
        // to keep them cached, a container reads the same pages again and again.
        let files = g.backend.maintenance_random_read_bytes(label);
        if files > 0 && !g.governor.keeps_cached(bytes, files) {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::MaintenanceBudgetSkips);
            tracing::warn!(
                job = label,
                bytes,
                files,
                "no room to keep the rows of a rebuild cached"
            );
            trace.end("refused: file cache");
            return Ok(MaintenanceOutcome::BudgetBusy);
        }
        let memory_permit = if bytes == 0 {
            None
        } else {
            // Refused, once more without the log's page cache: a container's
            // limit counts it, and after a load it is as large as the rows.
            let part = super::PART_FLUSHES.iter().any(|(part, _)| *part == label);
            let reserve = || {
                if part {
                    g.governor.try_reserve_to_free(bytes)
                } else if label == "flush" && g.backend.delta_len() > super::FLUSH_ROWS {
                    g.governor.try_reserve_long(bytes)
                } else {
                    g.governor.try_reserve(bytes)
                }
            };
            let admitted = reserve().or_else(|_| {
                if let Err(e) = g.backend.release_log_cache() {
                    tracing::warn!(job = label, error = %e, "the delta log's cache was not released");
                }
                g.governor.refresh();
                reserve()
            });
            match admitted {
                Ok(p) => Some(p),
                Err(e) => {
                    skeg_telemetry::tick_counter(skeg_telemetry::Counter::MaintenanceBudgetSkips);
                    tracing::warn!(job = label, bytes, error = %e, "maintenance byte budget busy");
                    trace.end("refused: memory");
                    return Ok(MaintenanceOutcome::BudgetBusy);
                }
            }
        };
        #[cfg(test)]
        note(arc.name(), "begin", None);
        let begun = match begin(&mut g.backend) {
            Ok(Some(j)) => (j, memory_permit),
            Ok(None) => {
                trace.end("not needed");
                return Ok(MaintenanceOutcome::NotNeeded);
            }
            // Another heavy job of this index is in flight: not done, not
            // failed - the next tick tries again.
            Err(e) if e.kind() == std::io::ErrorKind::ResourceBusy => {
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::MaintenanceBudgetSkips);
                trace.end("refused: resource busy");
                return Ok(MaintenanceOutcome::BudgetBusy);
            }
            Err(e) => {
                trace.end("failed");
                return Err(format!("{label} begin failed: {e}"));
            }
        };
        trace.begun();
        begun
    };
    // NO lock is held here: this is what lets reads proceed while the graph
    // is rebuilt. Heavy kinds also respect the process-wide budget, and HOW
    // they respect it depends on who asked. An explicit client request parks
    // and waits its turn. The maintenance loop must NEVER park: it runs one
    // op per vindex per tick, sequentially, so a parked runs-merge froze the
    // whole shard's maintenance behind an explicit broadcast - no flushes for
    // eight minutes, the delta grew unbounded, and every search paid a flat
    // scan over it. That was measured, not imagined: flush_total stayed 0
    // across 233k writes while folds_waiting read 6. If there is no permit
    // now, maintenance skips and retries next tick; the flush always gets its
    // turn.
    let guards = MaintenanceGuards {
        _heavy: heavy,
        _fold: fold,
        _memory: memory_permit,
    };
    let (built, guards) = match tokio::task::spawn_blocking(move || {
        let result = build(job);
        (result, guards)
    })
    .await
    {
        Ok((Ok(b), guards)) => {
            trace.built();
            (b, guards)
        }
        result => {
            trace.end("failed");
            arc.with_write(|idx| {
                abort
                    .take()
                    .expect("abort callback is consumed only on failure")(
                    &mut idx.backend
                );
            })
            .await;
            return match result {
                Ok((Err(e), _guards)) => build_failure(label, &e),
                Err(e) => Err(format!("{label} build task panicked: {e}")),
                Ok((Ok(_), _)) => unreachable!("the successful build arm returned above"),
            };
        }
    };
    // The rows this job publishes were captured at `begin`, and each one's
    // payload blob was staged before its WAL record, so before `begin`. The
    // blobs are `Relaxed`: until this barrier the publication could make a
    // row durable while its blob is still only in the page cache.
    if let Err(e) = payload_barrier(arc.name()).await {
        trace.end("failed");
        arc.with_write(|idx| {
            abort
                .take()
                .expect("abort callback is consumed only on failure")(&mut idx.backend)
        })
        .await;
        return Err(format!(
            "{label}: payload blobs not made durable before publishing: {e}"
        ));
    }
    crate::gate_at!(
        crate::failpoint::PlacementFailpoint::AfterPayloadBarrier,
        arc.name()
    );
    let cleanup = {
        let mut g = arc.write_async().await;
        trace.finish_lock();
        // Checked under the lock the drop commits under: the drop either
        // came after this publish, or this publish sees it. What was built
        // is dropped here, and its staging with it.
        if g.dropped {
            trace.end("failed");
            return Err(format!("{label}: the index was dropped while it was built"));
        }
        #[cfg(test)]
        note(arc.name(), "finish", None);
        match finish(&mut g.backend, built) {
            Ok(outcome) => {
                trace.finished();
                if let VectorBackend::Disk(d) = &g.backend {
                    super::recovery::warn_code_fallbacks(d, arc.name());
                }
                outcome
            }
            // BEFORE the commit point: nothing took effect, so undoing is
            // both safe and required.
            Err(e) => {
                abort
                    .take()
                    .expect("abort callback is consumed only on failure")(
                    &mut g.backend
                );
                trace.end("failed");
                return Err(format!("{label} finish failed: {e}"));
            }
        }
    };
    // AFTER it: the job is done and visible. Rolling back here would undo a
    // change the store has already published, and reporting failure would
    // have the ladder retry work that happened - so this is `Ran`, with the
    // leftovers reported as leftovers.
    if let Some(e) = cleanup.cleanup_error() {
        skeg_telemetry::tick_counter(skeg_telemetry::Counter::MaintenanceCleanupFailures);
        tracing::error!(
            job = label,
            error = %e,
            "{label} committed but could not reclaim what it replaced: the \
             change stands, something was left on disk"
        );
    }
    drop(guards);
    trace.end("ran");
    Ok(MaintenanceOutcome::Ran)
}

/// Which counter a maintenance label belongs to.
///
/// Counted here, at the single point every kind passes through, rather than at
/// four call sites that could drift apart.
fn maintenance_counter(label: &str) -> Option<skeg_telemetry::Counter> {
    use skeg_telemetry::Counter;
    match label {
        "flush" | "part-flush" | "small-flush" | "converted-flush" => {
            Some(Counter::MaintenanceFlush)
        }
        "consolidate" => Some(Counter::MaintenanceConsolidate),
        "runs-merge" => Some(Counter::MaintenanceRunsMerge),
        "delete-patch" => Some(Counter::MaintenanceDeletePatch),
        _ => None,
    }
}

/// Run one off-thread maintenance op on a vindex: `begin` under a short write
/// lock, `build` on the blocking pool with NO lock held (so queries to this
/// vindex do not stall for the whole rebuild), `finish` under a short write
/// lock. `begin` returning `None` means nothing to do. Best-effort: errors are
/// logged, not propagated. Returns true if an op actually ran.
///
/// No lock is held across the `.await` (the guards are confined to the sync
/// blocks), so the shard thread is free during the build. The ladder goes
/// through [`off_thread_maintenance_admitted`]; this is its tests' form.
#[cfg(test)]
pub(super) async fn off_thread_maintenance<T, B>(
    arc: &VectorEntry,
    label: &str,
    shard_id: usize,
    begin: impl FnOnce(&mut VectorBackend) -> std::io::Result<Option<T>>,
    build: impl FnOnce(T) -> std::io::Result<B> + Send + 'static,
    finish: impl FnOnce(&mut VectorBackend, B) -> skeg_vector::FinishResult,
) -> MaintenanceOutcome
where
    T: Send + 'static,
    B: Send + 'static,
{
    off_thread_maintenance_with_abort(arc, label, shard_id, false, begin, build, finish, |_| {})
        .await
}

/// [`off_thread_maintenance`], waiting for the fold budget when `wait`
/// instead of reporting it busy.
async fn off_thread_maintenance_admitted<T, B>(
    arc: &VectorEntry,
    label: &str,
    shard_id: usize,
    wait: bool,
    begin: impl FnOnce(&mut VectorBackend) -> std::io::Result<Option<T>>,
    build: impl FnOnce(T) -> std::io::Result<B> + Send + 'static,
    finish: impl FnOnce(&mut VectorBackend, B) -> skeg_vector::FinishResult,
) -> MaintenanceOutcome
where
    T: Send + 'static,
    B: Send + 'static,
{
    off_thread_maintenance_with_abort(arc, label, shard_id, wait, begin, build, finish, |_| {})
        .await
}

async fn off_thread_maintenance_with_abort<T, B>(
    arc: &VectorEntry,
    label: &str,
    shard_id: usize,
    wait_for_budget: bool,
    begin: impl FnOnce(&mut VectorBackend) -> std::io::Result<Option<T>>,
    build: impl FnOnce(T) -> std::io::Result<B> + Send + 'static,
    finish: impl FnOnce(&mut VectorBackend, B) -> skeg_vector::FinishResult,
    abort: impl FnOnce(&mut VectorBackend),
) -> MaintenanceOutcome
where
    T: Send + 'static,
    B: Send + 'static,
{
    match crate::diag_timing::with_shard(
        shard_id,
        try_off_thread_maintenance_with_abort(
            arc,
            label,
            wait_for_budget,
            begin,
            build,
            finish,
            abort,
        ),
    )
    .await
    {
        Ok(outcome) => {
            if outcome == MaintenanceOutcome::Ran
                && let Some(c) = maintenance_counter(label)
            {
                skeg_telemetry::tick_counter(c);
            }
            outcome
        }
        Err(e) => {
            // Automatic maintenance retries on the next tick - but the caller
            // is told it FAILED, not that there was nothing to do.
            error!("shard {shard_id}: {e}");
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::MaintenanceFailures);
            MaintenanceOutcome::Failed
        }
    }
}

#[cfg(test)]
mod build_failure_tests {
    use super::*;

    /// A build stopped because another job took its rows did nothing wrong:
    /// it is not a failure, and a real error still is.
    #[test]
    fn a_stopped_build_is_nothing_to_do_and_an_error_is_a_failure() {
        let stopped = std::io::Error::new(std::io::ErrorKind::Interrupted, "a fold took its rows");
        assert!(matches!(
            build_failure("flush", &stopped),
            Ok(MaintenanceOutcome::NotNeeded)
        ));
        let broken = std::io::Error::other("disk full");
        assert_eq!(
            build_failure("flush", &broken).err().as_deref(),
            Some("flush build failed: disk full")
        );
    }
}

#[cfg(test)]
mod configuration_tests {
    use super::valid_fold_concurrency;

    #[test]
    fn fold_concurrency_cannot_exceed_the_semaphore_capacity() {
        let max = tokio::sync::Semaphore::MAX_PERMITS;
        assert_eq!(valid_fold_concurrency(None, 2), 2);
        assert_eq!(valid_fold_concurrency(Some("0"), 2), 2);
        assert_eq!(valid_fold_concurrency(Some("bad"), 2), 2);
        assert_eq!(valid_fold_concurrency(Some(&max.to_string()), 2), max);
        assert_eq!(valid_fold_concurrency(Some(&(max + 1).to_string()), 2), 2);
        assert_eq!(valid_fold_concurrency(Some(&usize::MAX.to_string()), 2), 2);
    }
}
