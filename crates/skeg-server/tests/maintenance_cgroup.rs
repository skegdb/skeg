// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Release gate for the composition of ingest and graph maintenance.
//!
//! This test is ignored because its assertion is environmental: run it under
//! a real Linux cgroup, via `scripts/check-maintenance-cgroup.sh`. Running it
//! on a developer shell without `memory.max` would prove nothing.

use std::time::Duration;

use futures_util::StreamExt;
use skeg_core::vlog::{MAX_TOMBSTONE_LEDGER_BYTES, MAX_TRACKED_TAIL_BYTES, VLog};
use skeg_core::{Durability, S3Fifo};
use skeg_server::memory::Budget;
use skeg_server::shard::{ShardError, ShardSet};

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn row(id: usize, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|column| ((id.wrapping_mul(31) ^ column.wrapping_mul(17)) % 997) as f32 / 997.0)
        .collect()
}

/// What this process has asked the allocator for, and the highest it has held.
///
/// Process-wide and not per thread: recovery does its work on whatever thread
/// the runtime gives it, and a thread-local counter would measure whichever one
/// the test happens to sit on. Two atomics and no allocation of its own.
mod meter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicI64, Ordering};

    static LIVE: AtomicI64 = AtomicI64::new(0);
    static PEAK: AtomicI64 = AtomicI64::new(0);

    pub struct Counting;

    // SAFETY: every method forwards to `System` unchanged; the counters are
    // atomics that allocate nothing, so the contract is `System`'s.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let pointer = unsafe { System.alloc(layout) };
            if !pointer.is_null() {
                add(layout.size() as i64);
            }
            pointer
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            add(-(layout.size() as i64));
            unsafe { System.dealloc(pointer, layout) };
        }

        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let moved = unsafe { System.realloc(pointer, layout, new_size) };
            if !moved.is_null() {
                add(new_size as i64 - layout.size() as i64);
            }
            moved
        }
    }

    fn add(delta: i64) {
        let now = LIVE.fetch_add(delta, Ordering::Relaxed) + delta;
        PEAK.fetch_max(now, Ordering::Relaxed);
    }

    /// Bytes asked for and not yet returned.
    pub fn live() -> i64 {
        LIVE.load(Ordering::Relaxed)
    }

    /// Start a window at the current live total.
    pub fn reset_peak() {
        PEAK.store(LIVE.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    /// The highest live total since [`reset_peak`].
    pub fn peak() -> i64 {
        PEAK.load(Ordering::Relaxed)
    }
}

#[global_allocator]
static COUNTING: meter::Counting = meter::Counting;

/// What the cgroup says it is charged for, right now.
///
/// `anon` is the memory the processes own - what a table costs - while `file` is
/// page cache the kernel can drop, which writing hundreds of megabytes of log
/// necessarily charges here too. `max_hits` counts how many times the group has
/// run into `memory.max`: the kernel then reclaims, which is normal for page
/// cache and a warning for anything else.
#[derive(Clone, Copy, Debug)]
struct Charge {
    anon: u64,
    file: u64,
    /// tmpfs and shared pages. Counted INSIDE `file` by the kernel, and not
    /// reclaimable without swap, which this container does not have.
    shmem: u64,
    /// Page cache that cannot be dropped until it has been written back.
    file_dirty: u64,
    file_writeback: u64,
    /// Everything the kernel holds for this group - slab, page tables, kernel
    /// stacks, percpu, sockets - as one number. Its parts are not added to it
    /// anywhere: that would protect the same bytes twice.
    kernel: u64,
    /// The part of slab the kernel can give back under pressure.
    slab_reclaimable: u64,
    current: u64,
    max_hits: u64,
    /// Times the group could not reclaim its way under the limit. Not the same
    /// as `max_hits`, which counts reaching it at all.
    oom: u64,
}

/// Why a reading could not be taken.
///
/// A missing file is a host without cgroup v2 - a developer shell - while a
/// field that is absent or unreadable on a host that HAS those files is a
/// broken measurement, and the two must not arrive here as the same zero.
#[derive(Clone, Debug)]
enum NoCharge {
    /// No cgroup v2 on this host at all.
    Unavailable,
    /// The files are there and the reading is not: a field missing, a value
    /// that is not a number, a read that failed.
    Invalid(String),
}

fn field(text: &str, name: &str) -> std::result::Result<u64, NoCharge> {
    let line = text
        .lines()
        .find(|line| line.starts_with(name))
        .ok_or_else(|| NoCharge::Invalid(format!("no {name:?} in the reading")))?;
    line.split_whitespace()
        .nth(1)
        .ok_or_else(|| NoCharge::Invalid(format!("{name:?} has no value: {line:?}")))?
        .parse()
        .map_err(|_| NoCharge::Invalid(format!("{name:?} is not a number: {line:?}")))
}

/// The three readings, parsed. Separated from the files so every way they can
/// be wrong is testable without a cgroup: a field that is absent, a value that
/// is not a number, an `events` file with no `max`.
fn parse_charge(stat: &str, events: &str, current: &str) -> std::result::Result<Charge, NoCharge> {
    let max_hits = field(events, "max ")?;
    let oom = field(events, "oom ")?;
    Ok(Charge {
        anon: field(stat, "anon ")?,
        file: field(stat, "file ")?,
        shmem: field(stat, "shmem ")?,
        file_dirty: field(stat, "file_dirty ")?,
        file_writeback: field(stat, "file_writeback ")?,
        kernel: field(stat, "kernel ")?,
        slab_reclaimable: field(stat, "slab_reclaimable ")?,
        oom,
        current: current
            .trim()
            .parse()
            .map_err(|_| NoCharge::Invalid(format!("memory.current: {:?}", current.trim())))?,
        max_hits,
    })
}

fn charge() -> std::result::Result<Charge, NoCharge> {
    let stat = match std::fs::read_to_string("/sys/fs/cgroup/memory.stat") {
        Ok(stat) => stat,
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
            return Err(NoCharge::Unavailable);
        }
        Err(why) => return Err(NoCharge::Invalid(format!("memory.stat: {why}"))),
    };
    let events = std::fs::read_to_string("/sys/fs/cgroup/memory.events")
        .map_err(|why| NoCharge::Invalid(format!("memory.events: {why}")))?;
    let current = std::fs::read_to_string("/sys/fs/cgroup/memory.current")
        .map_err(|why| NoCharge::Invalid(format!("memory.current: {why}")))?;
    parse_charge(&stat, &events, &current)
}

/// What a phase's watch observed, beside the numbers it produced.
///
/// Every reading - the one before the work, the ones during it and the one
/// after - arrives through [`Watched::observe`]. There is no second path that
/// could turn a failure at an end into a zero or into silence.
#[derive(Default)]
struct Watched {
    peak_anon: u64,
    /// The highest protected estimate seen: what the capacity verdict judges.
    peak_protected: u64,
    /// The reading with the LEAST room, kept whole. The verdict and the fields
    /// printed beside it then describe the same instant; keeping the last
    /// reading instead described a moment the verdict was not about.
    tightest: Option<Capacity>,
    attempts: u64,
    valid: u64,
    /// Valid readings taken WHILE the work ran. The two at the ends are not
    /// samples of the phase: a watch that only has them describes its endpoints
    /// and knows nothing about what happened between.
    valid_during: u64,
    errors: Vec<String>,
}

impl Watched {
    /// Take in what another watch observed - the sampler's, which runs on its
    /// own task - so one receipt describes the whole phase.
    fn absorb(&mut self, other: &Self) {
        self.attempts += other.attempts;
        self.valid += other.valid;
        self.valid_during += other.valid_during;
        self.peak_anon = self.peak_anon.max(other.peak_anon);
        self.peak_protected = self.peak_protected.max(other.peak_protected);
        if let Some(theirs) = other.tightest
            && self
                .tightest
                .is_none_or(|held| theirs.margin_estimate < held.margin_estimate)
        {
            self.tightest = Some(theirs);
        }
        for why in &other.errors {
            if self.errors.len() < 8 {
                self.errors.push(why.clone());
            }
        }
    }

    /// Fold one reading in, whatever it turned out to be. `during` marks the
    /// ones taken while the work was running.
    fn observe(&mut self, outcome: std::result::Result<(Charge, Capacity), String>, during: bool) {
        self.attempts += 1;
        if during && outcome.is_ok() {
            self.valid_during += 1;
        }
        match outcome {
            Ok((charge, room)) => {
                self.valid += 1;
                self.peak_anon = self.peak_anon.max(charge.anon);
                self.peak_protected = self.peak_protected.max(room.protected_estimate);
                if self
                    .tightest
                    .is_none_or(|held| room.margin_estimate < held.margin_estimate)
                {
                    self.tightest = Some(room);
                }
            }
            // Kept, never averaged away, and as true of the first and last
            // readings as of the ones between.
            Err(why) => {
                if self.errors.len() < 8 {
                    self.errors.push(why);
                }
            }
        }
    }
}

/// How a phase gets its readings: the real cgroup in the cases, a script in the
/// tests that drive the watch itself.
type Reader = std::sync::Arc<
    dyn Fn() -> Option<std::result::Result<(Charge, Capacity), String>> + Send + Sync,
>;

/// One reading, as the watch wants it: the charge and what it says about room,
/// or why neither could be had.
///
/// `None` only where there is no cgroup v2 at all - a developer shell. On Linux
/// the runner's container always has these files, so everything else is an
/// error the receipt carries.
fn sample(limit_bytes: u64) -> Option<std::result::Result<(Charge, Capacity), String>> {
    match charge() {
        Ok(charge) => Some(match capacity_of(&charge, limit_bytes) {
            Some(room) => Ok((charge, room)),
            None => Err(format!(
                "a reading protected more than the group was charged for: \
                 anon={} shmem={} kernel={} current={}",
                charge.anon, charge.shmem, charge.kernel, charge.current
            )),
        }),
        Err(NoCharge::Unavailable) => {
            #[cfg(target_os = "linux")]
            panic!("no cgroup v2 files: this case cannot certify anything without them");
            #[cfg(not(target_os = "linux"))]
            None
        }
        Err(NoCharge::Invalid(why)) => Some(Err(why)),
    }
}

/// Watch `anon` while a phase runs, and judge what the phase OWNS.
///
/// The cgroup's `memory.peak` is the peak of everything the case did, page cache
/// and fixture building included, and it cannot be reset from inside the
/// container (the sysfs mount is read-only). So a phase is measured by its own
/// deltas: the highest `anon` seen while it ran, the reading at its start and
/// the reading at its END all folded into one maximum - a phase whose last
/// moment is its largest would otherwise report the sample before it.
///
/// A sampler that failed cannot certify a phase: attempts, valid samples and
/// errors are counted, and a watch that collected nothing between its ends says
/// so rather than reporting the ends alone as a peak.
///
/// Running into `memory.max` is recorded, not failed. Measured on the short-key
/// reclaim at 256 MiB: 55 hits while `file` fell from 193 MB to 67 MB and `anon`
/// peaked at 75 MB - the kernel dropping the page cache of the segments the pass
/// was reading, which is the kernel working. What is judged instead is
/// [`judge_capacity`]: the memory a conservative estimate says cannot be
/// reclaimed, against the declared margin.
async fn watching<F, T>(
    label: &str,
    limit_mib: usize,
    out: &mut dyn FnMut(&str),
    reading: Reader,
    work: F,
) -> (T, std::result::Result<(), String>)
where
    F: std::future::Future<Output = T>,
{
    let limit_bytes = (limit_mib * 1024 * 1024) as u64;
    let mut watch = Watched::default();
    let mut before: Option<Charge> = None;
    let mut after: Option<Charge> = None;
    // The reading before the work goes through the same path as every other,
    // and whether there is a cgroup at all is decided once, here.
    let on_cgroup = match reading() {
        Some(first) => {
            if let Ok((charge, _)) = &first {
                before = Some(*charge);
            }
            watch.observe(first, false);
            true
        }
        None => false,
    };

    // Sampled from its own task, on another worker thread. Beside the work on
    // one thread it took nothing at all: recovery reads its segments
    // synchronously inside an async fn, so the executor never came back to the
    // timer and the phase reported `during=0` - which the check below then
    // refused, as it should.
    let during = std::sync::Arc::new(std::sync::Mutex::new(Watched::default()));
    let sampling = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let sampler = if on_cgroup {
        let during = std::sync::Arc::clone(&during);
        let sampling = std::sync::Arc::clone(&sampling);
        let reading = std::sync::Arc::clone(&reading);
        Some(tokio::spawn(async move {
            while sampling.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(now) = reading() {
                    during
                        .lock()
                        .expect("the watch is not poisoned")
                        .observe(now, true);
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }))
    } else {
        None
    };
    let outcome = work.await;
    sampling.store(false, std::sync::atomic::Ordering::Relaxed);
    if let Some(sampler) = sampler {
        sampler.await.expect("the sampler task must not be lost");
    }
    // What the sampler saw is folded in here, so one watch holds every reading.
    {
        let during = during.lock().expect("the watch is not poisoned");
        watch.absorb(&during);
    }

    if on_cgroup {
        // And so does the reading after it: a phase largest at its last instant
        // is judged by that, and a last reading that cannot be had is an error
        // like any other rather than a maximum left untouched.
        if let Some(last) = reading() {
            if let Ok((charge, _)) = &last {
                after = Some(*charge);
            }
            watch.observe(last, false);
        }
    }

    let mut verdict = Ok(());
    if on_cgroup {
        // Judged whatever the ends did: a phase whose first or last reading
        // failed is a phase that was not measured, and returning `Ok` for it
        // would be the gate certifying its own blind spot.
        verdict = judge_sampling(&watch, after.map_or(0, |c| c.anon))
            .and_then(|()| {
                judge_capacity(
                    watch.peak_protected,
                    limit_bytes,
                    DECLARED_MARGIN_BYTES,
                    after
                        .map_or(0, |c| c.oom)
                        .saturating_sub(before.map_or(0, |c| c.oom)),
                )
            })
            .map_err(|why| format!("phase {label}: {why}"));
        // Named for what each number is. "Free" is not one of them: unused
        // space, an estimate of what could be reclaimed and an estimate of the
        // margin are three different claims. Emitted before the verdict is
        // returned, and emitted even when a reading is missing.
        let room = watch.tightest;
        out(&format!(
            "phase {label}: anon_before={:?} anon_peak={} anon_after={:?} \
             protected_peak={} unused_bytes={} reclaimable_estimate_bytes={} \
             protected_estimate_bytes={} margin_estimate_bytes={} \
             declared_margin_bytes={DECLARED_MARGIN_BYTES} \
             file_before={:?} file_after={:?} current_after={:?} limit_hits={} \
             samples={}/{} during={} sampler_errors={:?}",
            before.map(|c| c.anon),
            watch.peak_anon,
            after.map(|c| c.anon),
            watch.peak_protected,
            room.map_or(0, |r| r.unused),
            room.map_or(0, |r| r.reclaimable_estimate),
            room.map_or(0, |r| r.protected_estimate),
            room.map_or(0, |r| r.margin_estimate),
            before.map(|c| c.file),
            after.map(|c| c.file),
            after.map(|c| c.current),
            after
                .map_or(0, |c| c.max_hits)
                .saturating_sub(before.map_or(0, |c| c.max_hits)),
            watch.valid,
            watch.attempts,
            watch.valid_during,
            watch.errors
        ));
    }
    (outcome, verdict)
}

/// One phase's receipt: what it held, what it cost, and what it decided.
///
/// A value and not a `println!` so that a red verdict cannot swallow it: the
/// case prints this first and judges afterwards.
fn phase_receipt(
    label: &str,
    peak_live: i64,
    result_live: i64,
    allowed_overhead: i64,
    cost: skeg_core::vlog::RecoveryCost,
) -> String {
    format!(
        "phase {label}: overhead={} allowed={allowed_overhead} peak_live={peak_live} \
         result_live={result_live} rereads={} reread_bytes={} cache_hits={} \
         elapsed_ms={} full_scan={}",
        peak_live - result_live,
        cost.rereads,
        cost.reread_bytes,
        cost.cache_hits,
        cost.elapsed.as_millis(),
        cost.full_scan
    )
}

/// Emit a phase's receipt, THEN judge it.
///
/// The order is the contract, so it lives in one function that a test can drive
/// with its own sink: a phase that fails owes its numbers - what it held, what
/// it re-read, how long it took - and an assertion placed before the emission
/// would take exactly those with it.
fn report_and_judge(
    out: &mut dyn FnMut(&str),
    label: &str,
    peak_live: i64,
    result_live: i64,
    allowed_overhead: i64,
    cost: skeg_core::vlog::RecoveryCost,
    capacity: std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    out(&phase_receipt(
        label,
        peak_live,
        result_live,
        allowed_overhead,
        cost,
    ));
    judge_overhead(peak_live - result_live, allowed_overhead)
        .map_err(|why| format!("phase {label}: {why}"))?;
    capacity
}

/// What a reading says about room, in three quantities that are not each other.
///
/// `limit - anon` was neither: it counted no kernel memory, treated tmpfs pages
/// as droppable cache, and called the result "free". Measured on the receipt
/// that prompted this, the space actually unused was about 27 MiB where that
/// subtraction claimed 117.
#[derive(Clone, Copy, Debug)]
struct Capacity {
    /// Charged to nothing: the limit less what the group currently holds.
    unused: u64,
    /// What the kernel could take back under pressure: clean page cache -
    /// neither shared, dirty nor under writeback - plus reclaimable slab.
    reclaimable_estimate: u64,
    /// A CONSERVATIVE estimate of what the kernel is unlikely to take back:
    /// anonymous memory, shared pages, cache that still owes a writeback, and
    /// the kernel's own structures less the slab it can reclaim. Not a proof
    /// that none of it can move - swap, a writeback that completes or a kernel
    /// that shrinks a structure would all change it - which is why the verdict
    /// leaves a declared margin on top rather than filling the budget with it.
    protected_estimate: u64,
    /// The limit less what is protected: the room a phase really has.
    margin_estimate: u64,
}

/// The three quantities, or `None` when the reading contradicts itself.
///
/// No counter is added to one that contains it: `kernel` already holds slab,
/// page tables, kernel stacks, percpu and sockets, and `shmem` is already
/// inside `file` - so shared pages leave the reclaimable side and join the
/// protected one exactly once.
fn capacity_of(charge: &Charge, limit_bytes: u64) -> Option<Capacity> {
    let protected_estimate = charge.anon
        + charge.shmem
        + charge.file_dirty
        + charge.file_writeback
        + charge.kernel.saturating_sub(charge.slab_reclaimable);
    // A group cannot protect more than it is charged for; a reading that says
    // otherwise is not a measurement to draw a margin from.
    if protected_estimate > charge.current {
        return None;
    }
    let reclaimable_estimate = charge
        .file
        .saturating_sub(charge.shmem)
        .saturating_sub(charge.file_dirty)
        .saturating_sub(charge.file_writeback)
        + charge.slab_reclaimable;
    Some(Capacity {
        unused: limit_bytes.saturating_sub(charge.current),
        reclaimable_estimate,
        protected_estimate,
        margin_estimate: limit_bytes.saturating_sub(protected_estimate),
    })
}

/// Whether the watch itself is usable: a sampler that could read, samples
/// between the ends, and a peak that includes the last reading.
///
/// Nothing about how much memory was used - a broken measurement cannot judge
/// anything, and saying so separately keeps it from being mistaken for a
/// verdict on the workload.
fn judge_sampling(watched: &Watched, final_anon: u64) -> std::result::Result<(), String> {
    if !watched.errors.is_empty() {
        return Err(format!(
            "the sampler could not read the cgroup: {:?}",
            watched.errors
        ));
    }
    // Two readings at the ends are not a watch: a phase whose peak lies between
    // them would be reported as its endpoints.
    if watched.valid_during == 0 {
        return Err(format!(
            "no sample was taken while it ran ({} attempts, {} of them valid), \
             so the numbers are its endpoints and not its peak",
            watched.attempts, watched.valid
        ));
    }
    if watched.peak_anon < final_anon {
        return Err(format!(
            "the peak {} is below the final reading {final_anon}: the last \
             moment was never folded in",
            watched.peak_anon
        ));
    }
    Ok(())
}

/// What the phase spent to produce its result, against what its temporary
/// structures account for.
///
/// The allocator's own quantities, from one window: nothing here is a cgroup
/// number, and the result's own bytes are not charged to the phase that built
/// them.
fn judge_overhead(overhead: i64, allowed: i64) -> std::result::Result<(), String> {
    if overhead > allowed {
        return Err(format!(
            "it held {overhead} bytes above its result, over the {allowed} its \
             temporary structures account for"
        ));
    }
    Ok(())
}

/// Room left in the container, judged on a conservative estimate of the memory
/// unlikely to be reclaimable.
///
/// Not the cgroup's total, and not `anon` either: the total includes page cache,
/// which the kernel drops at the limit - rejecting that would be rejecting the
/// kernel doing its job - while `anon` alone ignores the kernel's own structures
/// and treats tmpfs pages as droppable. What has to fit is
/// [`Capacity::protected_estimate`], with the declared margin left over.
/// An OOM event is fatal whatever the margin says.
fn judge_capacity(
    protected: u64,
    limit_bytes: u64,
    margin_bytes: u64,
    oom_events: u64,
) -> std::result::Result<(), String> {
    if oom_events > 0 {
        return Err(format!("the cgroup reported {oom_events} OOM event(s)"));
    }
    let margin = limit_bytes.saturating_sub(protected);
    if margin < margin_bytes {
        return Err(format!(
            "protected memory reached {protected} of {limit_bytes}, leaving an \
             estimated margin of {margin} under the declared margin of \
             {margin_bytes}"
        ));
    }
    Ok(())
}

/// The room the container must keep beyond what the workload owns: the page
/// cache of the segments being read, the runtime's own allocations and the
/// allocator's slack. Declared here, not derived from a number already seen.
const DECLARED_MARGIN_BYTES: u64 = 64 << 20;

/// The hot-key cache's queues, under invalidation that never evicts.
///
/// Two million distinct keys inserted and removed, with one sentinel entry kept
/// alive so the cache never empties - an empty cache drops its queues whole,
/// which would hide exactly what this measures. Live bytes stay under a
/// mebibyte throughout: anything the container spends beyond that is structure,
/// and before the queues were bounded the tokens alone passed 512 MiB.
#[test]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
fn cache_remove_churn_stays_alive_under_the_cgroup_budget() {
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    let cycles = setting("SKEG_CGROUP_CACHE_CYCLES", 2_000_000);
    let key_len = setting("SKEG_CGROUP_CACHE_KEY_BYTES", 256);

    let mut cache: S3Fifo<u32> = S3Fifo::new(4 << 20);
    // The sentinel: one entry that is never removed, so the map is never empty.
    cache.insert(b"sentinel", 1, 4);

    let mut peak_live = 0usize;
    let mut peak_stale = 0usize;
    let mut peak_structural = 0usize;
    let mut key = vec![b'k'; key_len];
    for i in 0..cycles {
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        cache.insert(&key, 2, 4);
        cache.remove(&key);
        let (_tokens, structural, stale, ceiling) = cache.queue_state();
        peak_live = peak_live.max(cache.current_bytes());
        peak_stale = peak_stale.max(stale);
        peak_structural = peak_structural.max(structural);
        assert!(
            stale <= ceiling,
            "cycle {i}: stale queue bytes {stale} over the declared ceiling {ceiling}"
        );
    }

    assert_eq!(
        cache.get(b"sentinel"),
        Some(1),
        "the sentinel must survive the churn"
    );
    assert!(
        peak_live < (1 << 20),
        "the live set must stay under a mebibyte: peaked at {peak_live}"
    );
    println!(
        "cache churn: cycles={cycles} key_bytes={key_len} \
         peak_live={peak_live} peak_stale={peak_stale} peak_structural={peak_structural}"
    );
}

#[tokio::test]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
async fn ingest_and_fold_stay_alive_under_the_cgroup_budget() {
    let dim = setting("SKEG_CGROUP_DIM", 128);
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    let base_rows = setting(
        "SKEG_CGROUP_BASE_ROWS",
        if declared_limit == 256 {
            20_000
        } else {
            40_000
        },
    );
    let ingest_rows = setting("SKEG_CGROUP_INGEST_ROWS", 5_000);

    let dir = tempfile::TempDir::new().unwrap();
    let shards = ShardSet::open(dir.path(), 1).unwrap();
    let Budget::Room(room) = shards.memory().budget() else {
        panic!("the process is not observing a finite readable cgroup budget");
    };
    assert!(
        room < declared_limit as u64 * 1024 * 1024,
        "the governor did not subtract live usage and its reserve: room={room}"
    );

    shards
        .vindex_create("bounded", dim as u32, 1, 1)
        .await
        .unwrap();
    for id in 0..base_rows {
        shards
            .vset("bounded", id as u64, row(id, dim), 0, None, None)
            .await
            .unwrap();
    }

    let fold_shards = shards.clone();
    let fold = tokio::spawn(async move { fold_shards.vindex_consolidate("bounded").await });

    // Do not merely race two futures and call that concurrency. The byte
    // reservation is acquired before the fold snapshot and lives through the
    // blocking build, so a non-zero value proves ingest starts inside that
    // window. A conservative estimate may refuse the fold under 256 MiB; that
    // is also a valid bounded outcome, but this release gate deliberately uses
    // a shape which must fit so it exercises the composed peak.
    tokio::time::timeout(Duration::from_secs(30), async {
        while shards.memory().reserved_bytes() == 0 && !fold.is_finished() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("fold did not enter admission in 30 seconds");
    assert!(
        shards.memory().reserved_bytes() > 0,
        "fold was refused or completed before the overlap window"
    );

    let mut accepted = Vec::new();
    for id in base_rows..base_rows + ingest_rows {
        match shards
            .vset("bounded", id as u64, row(id, dim), 0, None, None)
            .await
        {
            Ok(()) => accepted.push(id),
            Err(ShardError::Admission(_)) => {
                // A typed refusal is the governor protecting the cgroup. The
                // process remaining alive and the previously accepted rows
                // remaining readable are the contract under pressure.
            }
            Err(other) => panic!("ingest failed outside admission: {other}"),
        }
    }
    fold.await.unwrap().expect("admitted fold failed");
    assert!(!accepted.is_empty(), "fold starved every concurrent write");
    assert!(
        shards.vget("bounded", 0).await.unwrap().is_some(),
        "fold lost a row accepted before its snapshot"
    );
    let last = *accepted.last().unwrap();
    assert!(
        shards.vget("bounded", last as u64).await.unwrap().is_some(),
        "fold lost a row accepted during its build"
    );

    shards.shutdown().await.expect("durable shutdown barrier");
    let reopened = ShardSet::open(dir.path(), 1).unwrap();
    assert!(reopened.vget("bounded", 0).await.unwrap().is_some());
    assert!(
        reopened
            .vget("bounded", last as u64)
            .await
            .unwrap()
            .is_some()
    );
    reopened.shutdown().await.unwrap();
}

/// The reclaim's tombstone ledger, on a store built to fill it.
///
/// A reclaim remembers, per deleted key, which tombstone keeps that key buried,
/// so the older copies can be dropped instead of copied forward. What it owns
/// is capped at 16 MiB - key buffers plus the slots its tables allocate - and a
/// cap only holds if the pass that reaches it keeps working inside a budget it
/// cannot exceed.
///
/// Two shapes, because they fill the ledger differently: long keys, where the
/// key buffers dominate, and short keys, where the TABLE does - a 16 MiB ledger
/// of 16-byte keys allocates far more slots than one of 1 KiB keys, which is
/// exactly the cost an accounting per live key would miss.
///
/// Every run: the ledger must actually FILL (a pass that never reached the cap
/// proves nothing about it), what it owns must stay inside the ceiling, the
/// live key must survive, and - after a reopen - every deleted key must still
/// be deleted. The last one is the consequence of the capped branch that
/// matters: tombstones the ledger could not deduplicate are carried forward,
/// which costs space, never a resurrection.
async fn reclaim_ledger_case(key_len: usize) {
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    // Enough distinct deleted keys to fill the ledger twice over, whichever
    // side of its accounting dominates: 49 bytes a slot, roughly 1.5 slots
    // allocated per entry, plus the key itself.
    let per_entry = key_len + 3 * 49 / 2;
    let keys = setting("SKEG_CGROUP_RECLAIM_KEYS", 2 * (16 << 20) / per_entry);
    let value_len = setting("SKEG_CGROUP_RECLAIM_VALUE_BYTES", 64);
    // Small segments so the pass has many to read and rewrite, which is where
    // its own working set comes from.
    let segment_bytes = setting("SKEG_CGROUP_RECLAIM_SEGMENT_BYTES", 8 << 20) as u64;
    // Each deleted key is deleted, rewritten and deleted again, so more than
    // one tombstone exists for it: past the cap those duplicates are the ones
    // the ledger cannot deduplicate.
    let duplicate_rounds = setting("SKEG_CGROUP_RECLAIM_TOMBSTONE_ROUNDS", 2);

    let dir = tempfile::tempdir().expect("tempdir");
    let value = vec![b'v'; value_len];
    let key_at = |i: usize| {
        let mut key = vec![b'k'; key_len];
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        key
    };
    // Built in batches: the store is the fixture, and one round trip per record
    // spends the gate's minutes on the write path instead of on the pass under
    // test.
    let batch = setting("SKEG_CGROUP_RECLAIM_BATCH", 4096);
    {
        let vlog = VLog::open_with_max_segment(dir.path(), segment_bytes)
            .await
            .expect("open the value log");
        for round in 0..duplicate_rounds {
            let mut made: Vec<Vec<u8>> = Vec::with_capacity(batch);
            for start in (0..keys).step_by(batch) {
                made.clear();
                for i in start..(start + batch).min(keys) {
                    made.push(key_at(i));
                }
                let pairs: Vec<(&[u8], &[u8])> = made
                    .iter()
                    .map(|key| (key.as_slice(), value.as_slice()))
                    .collect();
                vlog.set_many(&pairs, Durability::Relaxed)
                    .await
                    .expect("write the batch");
            }
            if round == 0 {
                // One key that stays: a store with nothing live in it lets the
                // pass drop whole segments without relocating anything, which
                // is the cheap path.
                vlog.set(b"resident", &value, Durability::Relaxed)
                    .await
                    .expect("write the resident key");
            }
            // Every delete is confirmed - a key that was not there would make
            // the ledger's size a number about nothing - but they are confirmed
            // in flight rather than one round trip at a time: the group commit
            // batches what arrives together, and a quarter of a million
            // sequential awaits is most of this gate's wall clock.
            let concurrency = setting("SKEG_CGROUP_RECLAIM_CONCURRENCY", 64);
            futures_util::stream::iter(0..keys)
                .map(|i| {
                    let key = key_at(i);
                    let vlog = &vlog;
                    async move {
                        let existed = vlog.del(&key, Durability::Relaxed).await.expect("delete");
                        assert!(existed, "key {i} was not there to delete in round {round}");
                    }
                })
                .buffer_unordered(concurrency)
                .for_each(|()| async {})
                .await;
        }

        let (stats, verdict) = watching(
            "reclaim",
            declared_limit,
            &mut |line| println!("{line}"),
            std::sync::Arc::new(move || sample((declared_limit * 1024 * 1024) as u64)),
            vlog.reclaim_all_dead_stats(),
        )
        .await;
        let stats = stats.expect("the reclaim must finish, not be killed");
        // Kept for the end: the receipt below is printed whatever the verdict.
        let capacity_verdict = verdict;
        assert!(
            stats.ledger_capped,
            "the ledger never filled, so this run says nothing about its \
             ceiling: {} bytes over {keys} keys of {key_len} bytes",
            stats.ledger_bytes
        );
        assert!(
            stats.ledger_bytes <= MAX_TOMBSTONE_LEDGER_BYTES,
            "ledger owned {} bytes, over the declared {MAX_TOMBSTONE_LEDGER_BYTES}",
            stats.ledger_bytes
        );
        assert_eq!(
            vlog.get(b"resident").await.expect("read").as_deref(),
            Some(value.as_slice()),
            "the live key must survive the pass"
        );
        println!(
            "reclaim ledger: keys={keys} key_bytes={key_len} \
             tombstone_rounds={duplicate_rounds} segments_completed={} \
             ledger_bytes={} ledger_ceiling={MAX_TOMBSTONE_LEDGER_BYTES} \
             capped={} scanned_bytes={} reclaimed_bytes={} limit_mib={declared_limit}",
            stats.completed_segments,
            stats.ledger_bytes,
            stats.ledger_capped,
            stats.scanned_bytes,
            stats.reclaimed_bytes
        );
        if let Err(why) = capacity_verdict {
            panic!("{why}");
        }
    }

    // After a reopen: what the pass decided has to be what the store says. A
    // tombstone dropped by mistake would bring its key back here.
    let reopened = VLog::open_with_max_segment(dir.path(), segment_bytes)
        .await
        .expect("reopen after the reclaim");
    assert_eq!(
        reopened.get(b"resident").await.expect("read").as_deref(),
        Some(value.as_slice()),
        "the live key must survive the reopen"
    );
    let checks = setting("SKEG_CGROUP_RECLAIM_CHECKS", 4096);
    for i in (0..keys).step_by((keys / checks).max(1)) {
        assert_eq!(
            reopened.get(&key_at(i)).await.expect("read"),
            None,
            "key {i} came back from the dead after the reclaim"
        );
    }
    assert_eq!(
        reopened.len(),
        1,
        "only the resident key may be live after the pass"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
async fn reclaim_ledger_stays_bounded_under_the_cgroup_budget() {
    reclaim_ledger_case(setting("SKEG_CGROUP_RECLAIM_KEY_BYTES", 1024)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
async fn reclaim_ledger_with_short_keys_stays_bounded_under_the_cgroup_budget() {
    // Where the table dominates: 16-byte keys fill 16 MiB with hundreds of
    // thousands of slots, and an accounting that charged only live keys let
    // that table allocate 26 MiB.
    reclaim_ledger_case(setting("SKEG_CGROUP_RECLAIM_SHORT_KEY_BYTES", 16)).await;
}

/// Recovery's fallback: the snapshot is abandoned and the whole log is read.
///
/// The risk this measures is two tables at once: the index recovery has ALREADY
/// sized from the snapshot's own cardinality, and the full scan's winners map
/// built beside it. So the snapshot here holds a declared, significant number of
/// keys - a fixture with one key in the snapshot would never build the first
/// table at all - and the tail then crosses the 64 MiB summary ceiling with many
/// short keys. Many short keys and not one enormous key: both cross the ceiling,
/// and the cheap one would say nothing about the table's cost.
///
/// Three claims, because the fallback alone is not one of them:
///  - the snapshot is USED before the ceiling is crossed (the positive control:
///    `recovered_from()` returning `None` proves a fallback only if the same
///    snapshot is otherwise honoured);
///  - the tail's winners win - overwrites and deletes of keys the snapshot
///    holds, checked by value, not by counting;
///  - the store comes back whole, inside the container's budget.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "must run through scripts/check-maintenance-cgroup.sh"]
async fn recovery_fallback_stays_within_the_cgroup_budget() {
    let declared_limit = setting("SKEG_CGROUP_LIMIT_MIB", 0);
    assert!(
        matches!(declared_limit, 256 | 512),
        "runner must name the real 256/512 MiB cgroup limit"
    );
    let key_len = setting("SKEG_CGROUP_TAIL_KEY_BYTES", 16);
    // The model the ceiling is written in: what summarising one key costs
    // beyond nothing, per distinct key of the tail.
    let modelled_per_key = 2 * key_len + 128;
    let tail_keys = setting(
        "SKEG_CGROUP_TAIL_KEYS",
        MAX_TRACKED_TAIL_BYTES / modelled_per_key + 1024,
    );
    // The snapshot's own cardinality, declared: the index recovery sizes from
    // it is the first of the two tables this case exists to hold at once.
    let snapshot_keys = setting("SKEG_CGROUP_SNAPSHOT_KEYS", 200_000);
    let value_len = setting("SKEG_CGROUP_TAIL_VALUE_BYTES", 16);
    let batch = setting("SKEG_CGROUP_TAIL_BATCH", 4096);
    // One segment for the lot: the tail's length is the point, and rotation
    // would only add files.
    let segment_bytes = setting("SKEG_CGROUP_TAIL_SEGMENT_BYTES", 512 << 20) as u64;

    // Values that name what wrote them, so a winner can be checked instead of
    // counted. Generated, never held: a second map of expectations would be the
    // very allocation this case is measuring.
    // The id goes in the first eight bytes and the writer's mark AFTER it: with
    // an eight-byte value the id would overwrite the mark, so the snapshot's
    // value and the tail's would be the same bytes and a recovery that keeps
    // the OLD one would pass.
    assert!(
        value_len >= 9,
        "a value must have room for the id and the mark that tells the writers \
         apart: {value_len} bytes"
    );
    let marked = |i: usize, mark: u8| {
        let mut value = vec![mark; value_len];
        value[..8].copy_from_slice(&(i as u64).to_le_bytes());
        value
    };
    let snapshot_value = |i: usize| marked(i, b's');
    let tail_value = |i: usize| marked(i, b't');
    let snapshot_key = |i: usize| {
        let mut key = vec![b'S'; key_len];
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        key
    };
    let tail_key = |i: usize| {
        let mut key = vec![b'T'; key_len];
        key[..8].copy_from_slice(&(i as u64).to_le_bytes());
        key
    };
    // Of the snapshot's keys: every third is overwritten by the tail, and every
    // seventh of the rest is deleted by it.
    let overwritten = |i: usize| i % 3 == 0;
    let deleted = |i: usize| !overwritten(i) && i % 7 == 0;

    let dir = tempfile::tempdir().expect("tempdir");
    let write_batches = async |vlog: &VLog,
                               count: usize,
                               key: &dyn Fn(usize) -> Vec<u8>,
                               value: &dyn Fn(usize) -> Vec<u8>| {
        let mut keys: Vec<Vec<u8>> = Vec::with_capacity(batch);
        let mut values: Vec<Vec<u8>> = Vec::with_capacity(batch);
        for start in (0..count).step_by(batch) {
            keys.clear();
            values.clear();
            for i in start..(start + batch).min(count) {
                keys.push(key(i));
                values.push(value(i));
            }
            let pairs: Vec<(&[u8], &[u8])> = keys
                .iter()
                .zip(values.iter())
                .map(|(key, value)| (key.as_slice(), value.as_slice()))
                .collect();
            vlog.set_many(&pairs, Durability::Relaxed)
                .await
                .expect("write the batch");
        }
    };

    {
        let vlog = VLog::open_with_max_segment(dir.path(), segment_bytes)
            .await
            .expect("open the value log");
        write_batches(&vlog, snapshot_keys, &snapshot_key, &snapshot_value).await;
        vlog.write_snapshot().await.expect("snapshot");
    }

    // The positive control, on the same snapshot, before any tail exists: it is
    // honoured, so a `None` later is the fallback and not a snapshot that is
    // always ignored.
    {
        let reopened = VLog::open_with_max_segment(dir.path(), segment_bytes)
            .await
            .expect("reopen over the snapshot");
        assert!(
            reopened.recovered_from().is_some(),
            "the snapshot is not usable even on its own, so nothing below \
             measures a fallback"
        );
        assert_eq!(
            reopened.len(),
            snapshot_keys,
            "the snapshot must seed every key it holds"
        );
    }

    {
        let vlog = VLog::open_with_max_segment(dir.path(), segment_bytes)
            .await
            .expect("reopen to write the tail");
        // The tail: fresh keys past the ceiling, plus overwrites and deletes of
        // keys the snapshot holds, so recovery has to prefer the tail's version.
        write_batches(&vlog, tail_keys, &tail_key, &tail_value).await;
        // Overwrites in batches, deletes one at a time: a delete is asserted to
        // have found its key, and a batch cannot say which of its keys was
        // missing.
        let mut keys: Vec<Vec<u8>> = Vec::with_capacity(batch);
        let mut values: Vec<Vec<u8>> = Vec::with_capacity(batch);
        for start in (0..snapshot_keys).step_by(batch) {
            keys.clear();
            values.clear();
            for i in start..(start + batch).min(snapshot_keys) {
                if overwritten(i) {
                    keys.push(snapshot_key(i));
                    values.push(tail_value(i));
                }
            }
            let pairs: Vec<(&[u8], &[u8])> = keys
                .iter()
                .zip(values.iter())
                .map(|(key, value)| (key.as_slice(), value.as_slice()))
                .collect();
            vlog.set_many(&pairs, Durability::Relaxed)
                .await
                .expect("overwrite the batch");
        }
        for i in 0..snapshot_keys {
            if deleted(i) {
                assert!(
                    vlog.del(&snapshot_key(i), Durability::Relaxed)
                        .await
                        .expect("delete"),
                    "snapshot key {i} was not there to delete"
                );
            }
        }
    }

    // The allocator window is the contract's own quantity: the peak of live
    // allocations against what the result still holds, both from the same
    // meter in the same window.
    let live_before = meter::live();
    meter::reset_peak();
    let (reopened, verdict) = watching(
        "recovery-fallback",
        declared_limit,
        &mut |line| println!("{line}"),
        std::sync::Arc::new(move || sample((declared_limit * 1024 * 1024) as u64)),
        VLog::open_with_max_segment(dir.path(), segment_bytes),
    )
    .await;
    let peak_live = meter::peak();
    let reopened = reopened.expect("recovery must finish, not be killed");
    let result_live = meter::live();
    assert!(
        reopened.recovered_from().is_none(),
        "the tail was short enough to summarise, so this run never took the \
         fallback it exists to measure: {tail_keys} keys of {key_len} bytes"
    );

    let deletions = (0..snapshot_keys).filter(|i| deleted(*i)).count();
    assert_eq!(
        reopened.len(),
        snapshot_keys + tail_keys - deletions,
        "the index must hold the snapshot's keys plus the tail's, less the \
         {deletions} the tail deleted"
    );
    // Winners, by value: every third snapshot key must read as the tail wrote
    // it, every seventh of the rest must be gone, the others must be as the
    // snapshot had them.
    // The three classes are sampled separately and counted. One stride over all
    // the keys landed only on multiples of three - every sample an overwrite,
    // no deletion and no untouched key checked at all.
    assert_ne!(
        snapshot_value(0),
        tail_value(0),
        "the two writers must be distinguishable, or an overwrite proves nothing"
    );
    let checks = setting("SKEG_CGROUP_WINNER_CHECKS", 1024);
    let mut checked = [0usize; 3];
    for (class, checked) in checked.iter_mut().enumerate() {
        let mut taken = 0;
        for i in 0..snapshot_keys {
            let is_class = match class {
                0 => overwritten(i),
                1 => deleted(i),
                _ => !overwritten(i) && !deleted(i),
            };
            if !is_class {
                continue;
            }
            taken += 1;
            // Spread over the range instead of the first N: a class checked
            // only at its start says nothing about the rest of the log.
            if taken % ((snapshot_keys / (checks * 3)).max(1)) != 0 {
                continue;
            }
            let got = reopened.get(&snapshot_key(i)).await.expect("read");
            match class {
                0 => assert_eq!(
                    got.as_deref(),
                    Some(tail_value(i).as_slice()),
                    "snapshot key {i} must read as the tail overwrote it"
                ),
                1 => assert_eq!(got, None, "snapshot key {i} was deleted by the tail"),
                _ => assert_eq!(
                    got.as_deref(),
                    Some(snapshot_value(i).as_slice()),
                    "snapshot key {i} must survive untouched"
                ),
            }
            *checked += 1;
        }
    }
    assert!(
        checked.iter().all(|count| *count > 0),
        "every class must be checked: overwritten={}, deleted={}, untouched={}",
        checked[0],
        checked[1],
        checked[2]
    );
    for i in (0..tail_keys).step_by((tail_keys / checks).max(1)) {
        assert_eq!(
            reopened.get(&tail_key(i)).await.expect("read").as_deref(),
            Some(tail_value(i).as_slice()),
            "tail key {i} must read as the tail wrote it"
        );
    }

    // The cgroup's peak, not the recovery's own cost: it is charged for
    // everything this case did, file cache included. It shows the case
    // completed inside the limit and nothing more.
    let peak = std::fs::read_to_string("/sys/fs/cgroup/memory.peak")
        .map_or_else(|_| "unavailable".to_owned(), |text| text.trim().to_owned());
    let cost = reopened.recovery_cost();
    // The temporary structures a full scan is allowed, named one by one:
    //  - the rehash that builds the winners' table: while it grows, the old
    //    table and the new one are both live, and the transient is bounded by
    //    the table the result ends up with;
    //  - the metadata cache: 65,536 slots of (position, timestamp, kind);
    //  - the record the comparison decoded, the scan's own buffer, and the
    //    members of a batch held until it completes.
    // Sized from the result's own cardinality, and fixed here before the run.
    let slots = ((reopened.len() * 8).div_ceil(7)).next_power_of_two();
    let final_table = slots * (std::mem::size_of::<Vec<u8>>() + 16 + 1);
    let fixed_allowance = 16 << 20;
    let allowed_overhead = (final_table + fixed_allowance) as i64;
    println!(
        "recovery allocator: live_before={live_before} keys={} final_table={final_table} \
         fixed_allowance={fixed_allowance}",
        reopened.len()
    );
    let outcome = report_and_judge(
        &mut |line| println!("{line}"),
        "recovery-fallback",
        peak_live,
        result_live,
        allowed_overhead,
        cost,
        verdict,
    );
    println!(
        "recovery cost: full_scan={} rereads={} reread_bytes={} cache_hits={} \
         elapsed_ms={}",
        cost.full_scan,
        cost.rereads,
        cost.reread_bytes,
        cost.cache_hits,
        cost.elapsed.as_millis()
    );
    println!(
        "recovery fallback: snapshot_keys={snapshot_keys} tail_keys={tail_keys} \
         key_bytes={key_len} overwritten={} deleted={deletions} \
         modelled_summary_bytes={} tail_ceiling={MAX_TRACKED_TAIL_BYTES} \
         checked_overwritten={} checked_deleted={} checked_untouched={} \
         cgroup_peak_bytes={peak} limit_mib={declared_limit}",
        (0..snapshot_keys).filter(|i| overwritten(*i)).count(),
        tail_keys * modelled_per_key,
        checked[0],
        checked[1],
        checked[2]
    );
    // Judged only now, after every number above has been printed.
    if let Err(why) = outcome {
        panic!("{why}");
    }
}

/// The measurement itself, exercised where a real cgroup cannot be made to
/// misbehave on demand: a field that is not there, a value that is not a
/// number, a watch that saw nothing, a sampler that failed, and a phase whose
/// last instant is its largest.
mod the_measurement {
    use super::{
        Charge, DECLARED_MARGIN_BYTES, NoCharge, Watched, judge_capacity, judge_overhead,
        judge_sampling, parse_charge, report_and_judge,
    };

    const STAT: &str = "anon 100\nfile 200\nkernel 5\nshmem 10\nfile_dirty 1\n\
                        file_writeback 2\nslab_reclaimable 3\n";
    const EVENTS: &str = "low 0\nhigh 0\nmax 7\noom 0\noom_kill 0\n";

    fn watched(peak: u64, valid: u64, errors: Vec<String>) -> Watched {
        Watched {
            peak_anon: peak,
            peak_protected: peak,
            tightest: None,
            attempts: valid + errors.len() as u64,
            valid,
            // Every valid sample in these fixtures stands for one taken while
            // the work ran; the tests that care about the difference build it
            // themselves.
            valid_during: valid,
            errors,
        }
    }

    #[test]
    fn a_complete_reading_parses() {
        let charge: Charge = parse_charge(STAT, EVENTS, "4096\n").expect("a valid reading");
        assert_eq!(
            (
                charge.anon,
                charge.file,
                charge.shmem,
                charge.file_dirty,
                charge.file_writeback,
                charge.kernel,
                charge.slab_reclaimable,
                charge.current,
                charge.max_hits,
                charge.oom
            ),
            (100, 200, 10, 1, 2, 5, 3, 4096, 7, 0)
        );
    }

    #[test]
    fn a_missing_or_unreadable_field_is_not_a_zero() {
        // The whole point of the type: "the kernel says zero" and "this gate
        // cannot read the kernel" must not arrive as the same number.
        for (stat, events, current, what) in [
            ("file 200\n", EVENTS, "1", "anon missing"),
            ("anon 100\n", EVENTS, "1", "file missing"),
            ("anon x\nfile 200\n", EVENTS, "1", "anon not a number"),
            (STAT, "low 0\n", "1", "events has no max"),
            (STAT, "max nine\noom 0\n", "1", "max not a number"),
            (STAT, "max 1\n", "1", "events has no oom"),
            (STAT, EVENTS, "  ", "current empty"),
            (STAT, EVENTS, "many", "current not a number"),
        ] {
            let outcome = parse_charge(stat, events, current);
            assert!(
                matches!(outcome, Err(NoCharge::Invalid(_))),
                "{what} must be invalid, got {outcome:?}"
            );
        }
    }

    #[test]
    fn a_watch_with_no_sample_between_its_ends_is_refused() {
        let outcome = judge_sampling(&watched(1_000, 0, Vec::new()), 1_000);
        assert!(
            outcome.is_err_and(|why| why.contains("no sample")),
            "endpoints alone are not a peak"
        );
    }

    #[test]
    fn a_sampler_that_failed_cannot_certify_a_phase() {
        let outcome = judge_sampling(
            &watched(1_000, 5, vec!["memory.stat: permission denied".to_owned()]),
            1_000,
        );
        assert!(
            outcome.is_err_and(|why| why.contains("could not read")),
            "a failed sampler must not be ignored"
        );
    }

    #[test]
    fn a_peak_below_the_final_reading_is_refused() {
        // The caller folds the last reading into the peak; if it ever stops
        // doing that, this is what says so.
        let outcome = judge_sampling(&watched(900, 5, Vec::new()), 1_000);
        assert!(
            outcome.is_err_and(|why| why.contains("never folded in")),
            "a phase largest at its last instant must be judged by that"
        );
    }

    #[test]
    fn the_three_judgments_answer_for_different_things() {
        // The discriminating case: unreclaimable memory ABOVE the criterion
        // this contract replaced - half the budget - with the overhead inside
        // its allowance and room still left in the container. It passes,
        // because what was replaced was the question, not the standard.
        let budget = 256 * 1024 * 1024u64;
        let above_the_old_half = budget / 2 + (8 << 20);
        assert!(
            judge_sampling(
                &watched(above_the_old_half, 9, Vec::new()),
                above_the_old_half
            )
            .is_ok()
        );
        assert!(judge_overhead(17_302_178, 59_768_832).is_ok());
        assert!(
            judge_capacity(above_the_old_half, budget, DECLARED_MARGIN_BYTES, 0).is_ok(),
            "{above_the_old_half} of {budget} leaves more than the declared margin"
        );

        // And the same numbers with no room left: capacity is what refuses it,
        // not the overhead, which is unchanged.
        let almost_all = budget - (16 << 20);
        assert!(judge_overhead(17_302_178, 59_768_832).is_ok());
        assert!(
            judge_capacity(almost_all, budget, DECLARED_MARGIN_BYTES, 0)
                .is_err_and(|why| why.contains("declared margin")),
            "unreclaimable memory this close to the limit leaves no room"
        );
        // An OOM event is fatal on its own, whatever the margin says.
        assert!(
            judge_capacity(1 << 20, budget, DECLARED_MARGIN_BYTES, 1)
                .is_err_and(|why| why.contains("OOM")),
            "an OOM event cannot be outvoted by a comfortable margin"
        );
    }

    /// A reading with every field the capacity model needs, as the kernel
    /// prints them.
    fn stat_of(
        anon: u64,
        file: u64,
        shmem: u64,
        dirty: u64,
        writeback: u64,
        kernel: u64,
        slab_reclaimable: u64,
    ) -> String {
        format!(
            "anon {anon}\nfile {file}\nkernel {kernel}\nshmem {shmem}\n\
             file_dirty {dirty}\nfile_writeback {writeback}\n\
             slab_reclaimable {slab_reclaimable}\nslab {slab_reclaimable}\n"
        )
    }

    fn capacity_of(stat: &str, current: u64) -> super::Capacity {
        let charge = parse_charge(stat, EVENTS, &current.to_string()).expect("a valid reading");
        super::capacity_of(&charge, 256 * 1024 * 1024).expect("a coherent reading")
    }

    #[test]
    fn kernel_memory_that_cannot_be_reclaimed_shrinks_the_margin() {
        let quiet = capacity_of(
            &stat_of(100 << 20, 40 << 20, 0, 0, 0, 8 << 20, 4 << 20),
            148 << 20,
        );
        let heavy = capacity_of(
            &stat_of(100 << 20, 40 << 20, 0, 0, 0, 40 << 20, 4 << 20),
            180 << 20,
        );
        assert!(
            heavy.margin_estimate < quiet.margin_estimate,
            "32 MiB more unreclaimable kernel memory must cost margin: \
             {} against {}",
            heavy.margin_estimate,
            quiet.margin_estimate
        );
        assert_eq!(
            quiet.margin_estimate - heavy.margin_estimate,
            32 << 20,
            "and cost exactly what it added"
        );
    }

    #[test]
    fn shared_memory_is_not_discardable_cache() {
        // `shmem` is counted inside `file`, and a model that treated `file` as
        // cache would hand back tmpfs pages that no one can reclaim.
        let cache = capacity_of(
            &stat_of(100 << 20, 40 << 20, 0, 0, 0, 8 << 20, 4 << 20),
            148 << 20,
        );
        let shared = capacity_of(
            &stat_of(100 << 20, 40 << 20, 32 << 20, 0, 0, 8 << 20, 4 << 20),
            148 << 20,
        );
        assert_eq!(
            cache.margin_estimate - shared.margin_estimate,
            32 << 20,
            "shared memory must be protected, not counted as reclaimable"
        );
        assert!(
            shared.reclaimable_estimate < cache.reclaimable_estimate,
            "and it must leave the reclaimable estimate"
        );
    }

    #[test]
    fn overlapping_counters_are_not_counted_twice() {
        // `kernel` already contains slab, pagetables, kernel_stack, percpu and
        // sock; `shmem` is already inside `file`. A model that added the parts
        // to their whole would protect the same bytes twice.
        let reading = capacity_of(
            &stat_of(
                100 << 20,
                40 << 20,
                8 << 20,
                1 << 20,
                1 << 20,
                20 << 20,
                5 << 20,
            ),
            160 << 20,
        );
        let protected = (100 << 20) + (8 << 20) + (1 << 20) + (1 << 20) + ((20 << 20) - (5 << 20));
        assert_eq!(
            reading.protected_estimate, protected,
            "the formula is anon + shmem + dirty + writeback + (kernel - slab_reclaimable)"
        );
        let reclaimable = (40 << 20) - (8 << 20) - (1 << 20) - (1 << 20) + (5 << 20);
        assert_eq!(
            reading.reclaimable_estimate, reclaimable,
            "clean page cache plus reclaimable slab, and nothing else"
        );
        assert!(
            reading.protected_estimate + reading.reclaimable_estimate <= 160 << 20,
            "protected and reclaimable together cannot exceed what is charged"
        );
    }

    #[test]
    fn a_field_the_model_needs_is_not_a_zero() {
        for missing in [
            "shmem",
            "file_dirty",
            "file_writeback",
            "kernel",
            "slab_reclaimable",
        ] {
            let full = stat_of(
                1 << 20,
                1 << 20,
                1 << 20,
                1 << 20,
                1 << 20,
                1 << 20,
                1 << 20,
            );
            let without: String = full
                .lines()
                .filter(|line| !line.starts_with(&format!("{missing} ")))
                .map(|line| format!("{line}\n"))
                .collect();
            let outcome = parse_charge(&without, EVENTS, "1048576");
            assert!(
                matches!(outcome, Err(NoCharge::Invalid(_))),
                "{missing} missing must invalidate the reading, got {outcome:?}"
            );
        }
        let malformed = "anon x\nfile 1\nkernel 1\nshmem 1\nfile_dirty 1\n\
                         file_writeback 1\nslab_reclaimable 1\n";
        assert!(matches!(
            parse_charge(malformed, EVENTS, "1"),
            Err(NoCharge::Invalid(_))
        ));
    }

    #[test]
    fn an_incoherent_reading_is_invalid_rather_than_generous() {
        // Protected above what the group is charged for cannot be true; a model
        // that returned a margin from it would be inventing room.
        let charge = parse_charge(
            &stat_of(200 << 20, 0, 0, 0, 0, 0, 0),
            EVENTS,
            &(10 << 20).to_string(),
        )
        .expect("a parseable reading");
        assert!(
            super::capacity_of(&charge, 256 * 1024 * 1024).is_none(),
            "protected above current is incoherent"
        );
    }

    #[test]
    fn the_declared_margin_is_the_line() {
        let budget = 256 * 1024 * 1024u64;
        let exactly = budget - DECLARED_MARGIN_BYTES;
        assert!(
            judge_capacity(exactly, budget, DECLARED_MARGIN_BYTES, 0).is_ok(),
            "the declared margin exactly is inside it"
        );
        assert!(
            judge_capacity(exactly + 1, budget, DECLARED_MARGIN_BYTES, 0)
                .is_err_and(|why| why.contains("declared margin")),
            "one byte under the margin is outside it"
        );
        assert!(
            judge_capacity(1 << 20, budget, DECLARED_MARGIN_BYTES, 1)
                .is_err_and(|why| why.contains("OOM")),
            "an OOM event is a refusal whatever the margin says"
        );
    }

    fn charge_and_room(
        anon: u64,
        file: u64,
        shmem: u64,
        kernel: u64,
        current: u64,
    ) -> (Charge, super::Capacity) {
        let stat = stat_of(anon, file, shmem, 0, 0, kernel, 0);
        let charge = parse_charge(&stat, EVENTS, &current.to_string()).expect("a reading");
        let room = super::capacity_of(&charge, 256 * 1024 * 1024).expect("coherent");
        (charge, room)
    }

    #[test]
    fn an_invalid_reading_at_either_end_fails_the_receipt() {
        // The ends must not be special: a first sample that turns an incoherent
        // reading into a zero, or a last that leaves the maximum alone, would
        // let valid samples in between carry a green verdict past a broken end.
        for broken_end in ["first", "last"] {
            let mut watch = Watched::default();
            let good = || Ok(charge_and_room(10 << 20, 20 << 20, 0, 1 << 20, 40 << 20));
            let bad = || Err("memory.stat: permission denied".to_owned());
            if broken_end == "first" {
                watch.observe(bad(), false);
                watch.observe(good(), true);
                watch.observe(good(), false);
            } else {
                watch.observe(good(), false);
                watch.observe(good(), true);
                watch.observe(bad(), false);
            }
            assert_eq!(watch.valid, 2, "{broken_end}: the good samples still count");
            assert_eq!(
                watch.errors.len(),
                1,
                "{broken_end}: the broken reading must be recorded"
            );
            assert!(
                judge_sampling(&watch, watch.peak_anon)
                    .is_err_and(|why| why.contains("could not read")),
                "{broken_end}: a broken end must fail the receipt"
            );
        }
    }

    #[test]
    fn the_receipt_describes_the_sample_with_the_least_room() {
        // Comfortable, then tight, then comfortable again: the verdict is about
        // the tight moment, so the fields printed beside it have to be that
        // moment's - not the last reading's.
        let mut watch = Watched::default();
        let roomy = charge_and_room(10 << 20, 20 << 20, 0, 1 << 20, 40 << 20);
        let tight = charge_and_room(150 << 20, 20 << 20, 8 << 20, 20 << 20, 200 << 20);
        watch.observe(Ok(roomy), false);
        watch.observe(Ok(tight), true);
        watch.observe(Ok(roomy), false);
        let kept = watch.tightest.expect("a sample was kept");
        assert_eq!(
            (
                kept.protected_estimate,
                kept.reclaimable_estimate,
                kept.unused,
                kept.margin_estimate
            ),
            (
                tight.1.protected_estimate,
                tight.1.reclaimable_estimate,
                tight.1.unused,
                tight.1.margin_estimate
            ),
            "every field must come from the tight sample"
        );
        assert_eq!(
            watch.peak_protected, tight.1.protected_estimate,
            "and the verdict is about that same moment"
        );
    }

    #[test]
    fn cache_owing_a_writeback_is_protected_and_not_counted_twice() {
        // dirty and writeback leave the reclaimable side and join the protected
        // one exactly once - the case the overlap test did not cover.
        let clean = capacity_of(
            &stat_of(100 << 20, 40 << 20, 0, 0, 0, 8 << 20, 4 << 20),
            148 << 20,
        );
        let owing = capacity_of(
            &stat_of(100 << 20, 40 << 20, 0, 6 << 20, 2 << 20, 8 << 20, 4 << 20),
            148 << 20,
        );
        assert_eq!(
            clean.margin_estimate - owing.margin_estimate,
            8 << 20,
            "eight mebibytes owing a writeback cost exactly that much margin"
        );
        assert_eq!(
            clean.reclaimable_estimate - owing.reclaimable_estimate,
            8 << 20,
            "and leave the reclaimable estimate by the same amount"
        );
        assert_eq!(
            owing.protected_estimate,
            clean.protected_estimate + (8 << 20),
            "counted on the protected side once, not twice"
        );
    }

    /// Drive the real `watching` with a scripted sampler and a collecting sink.
    ///
    /// The work waits until the sampler has been called `during` times beyond
    /// the first reading, so "a sample was taken while it ran" is a fact of the
    /// test and not of the clock.
    fn watch_with(
        script: Vec<std::result::Result<(Charge, super::Capacity), String>>,
        during: usize,
    ) -> (Vec<String>, std::result::Result<(), String>) {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        // Shared with the sampler task, which is why these are `Arc`s: the
        // watch samples from its own thread, exactly as the cases do.
        let calls = Arc::new(AtomicUsize::new(0));
        // The sampler takes a reading as soon as it starts and again every tick
        // until the work is over, so how many it takes is the clock's. A script
        // that runs out repeats its last reading: one more sample of the same
        // kind never changes a verdict, where an error would.
        let script: Vec<_> = script.into_iter().collect();
        let last = script.last().cloned();
        let script = Arc::new(std::sync::Mutex::new(script.into_iter()));
        let reading = {
            let calls = Arc::clone(&calls);
            let script = Arc::clone(&script);
            Arc::new(move || {
                calls.fetch_add(1, Ordering::SeqCst);
                script.lock().expect("not poisoned").next().or(last.clone())
            })
        };
        let mut emitted = Vec::new();
        // With no sample wanted during the work, the sampler must not run
        // before it ends: on one thread it cannot, as the work is ready at its
        // first poll. Beside it, on another worker, it could take its first
        // reading before the work is over, and that is a sample during it.
        let mut runtime = if during == 0 {
            tokio::runtime::Builder::new_current_thread()
        } else {
            let mut b = tokio::runtime::Builder::new_multi_thread();
            b.worker_threads(2);
            b
        };
        let verdict = runtime
            .enable_time()
            .build()
            .expect("a runtime")
            .block_on(async {
                let ((), verdict) = super::watching(
                    "scripted",
                    256,
                    &mut |line| emitted.push(line.to_owned()),
                    reading,
                    async {
                        while calls.load(Ordering::SeqCst) < during + 1 {
                            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                        }
                    },
                )
                .await;
                verdict
            });
        (emitted, verdict)
    }

    fn readable() -> std::result::Result<(Charge, super::Capacity), String> {
        Ok(charge_and_room(10 << 20, 20 << 20, 0, 1 << 20, 40 << 20))
    }

    #[test]
    fn a_broken_reading_at_an_end_fails_the_phase_and_still_reports() {
        // The bypass this closes: the verdict was only computed when BOTH ends
        // were readable, so a broken one returned Ok and skipped the receipt
        // and the capacity check with it.
        for broken_end in ["first", "last"] {
            let bad = Err("memory.stat: permission denied".to_owned());
            let script = if broken_end == "first" {
                vec![bad, readable(), readable()]
            } else {
                vec![readable(), readable(), bad]
            };
            let (emitted, verdict) = watch_with(script, 1);
            assert!(
                verdict.is_err_and(|why| why.contains("could not read")),
                "{broken_end}: a phase with an unreadable end must fail"
            );
            assert!(
                emitted.iter().any(|line| line.contains("sampler_errors")),
                "{broken_end}: and must still say what it saw: {emitted:?}"
            );
        }
    }

    #[test]
    fn two_ends_are_not_a_watch() {
        // Both ends valid and nothing in between: the counters said two valid
        // samples, and the check that asked for "any" was satisfied by the
        // endpoints it was written to reject.
        let (emitted, verdict) = watch_with(vec![readable(), readable()], 0);
        assert!(
            verdict
                .as_ref()
                .is_err_and(|why| why.contains("no sample was taken while it ran")),
            "endpoints alone cannot certify a phase: {verdict:?}"
        );
        assert!(emitted.iter().any(|line| line.contains("during=0")));

        // One reading between them is what makes it a watch.
        let (emitted, verdict) = watch_with(vec![readable(), readable(), readable()], 1);
        assert!(
            verdict.is_ok(),
            "one sample during the work is a watch: {verdict:?}"
        );
        // At least one: the sampler keeps its own clock, and a slow host lets it
        // take a second before the work notices the first.
        assert!(
            emitted
                .iter()
                .any(|line| line.contains("during=") && !line.contains("during=0")),
            "{emitted:?}"
        );
    }

    #[test]
    fn a_red_verdict_still_owes_the_cost_of_the_phase() {
        // Driven through the path the case uses, with this test's own sink: a
        // phase that fails owes its numbers, so the emission has to happen
        // BEFORE the judgment. Judging first would leave the sink empty.
        let cost = skeg_core::vlog::RecoveryCost {
            rereads: 12,
            reread_bytes: 1536,
            cache_hits: 400,
            elapsed: std::time::Duration::from_millis(77),
            full_scan: true,
            ..skeg_core::vlog::RecoveryCost::default()
        };
        let mut emitted: Vec<String> = Vec::new();
        let outcome = report_and_judge(
            &mut |line| emitted.push(line.to_owned()),
            "recovery-fallback",
            900,
            100,
            10,
            cost,
            Ok(()),
        );
        assert!(
            outcome.is_err_and(|why| why.contains("temporary structures")),
            "an overhead of 800 against an allowance of 10 must be refused"
        );
        let receipt = emitted.join("\n");
        for owed in [
            "overhead=800",
            "allowed=10",
            "rereads=12",
            "reread_bytes=1536",
            "cache_hits=400",
            "elapsed_ms=77",
            "full_scan=true",
        ] {
            assert!(
                receipt.contains(owed),
                "a red phase still owes {owed}: {receipt:?}"
            );
        }
    }

    #[test]
    fn an_overhead_over_its_allowance_is_refused() {
        assert!(judge_overhead(59_768_832, 59_768_832).is_ok());
        assert!(
            judge_overhead(59_768_833, 59_768_832)
                .is_err_and(|why| why.contains("temporary structures")),
            "the allowance is the one its structures account for"
        );
    }
}
