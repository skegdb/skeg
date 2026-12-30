// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The shard worker: one thread per shard, a mailbox of requests, and one
//! handler per request.
//!
//! `run_shard` owns the shard's state for the life of the thread and drains
//! the mailbox; `process` is the read-only guard and an exhaustive `match`
//! that delegates each request to its handler. The match is the table: a
//! new `ShardReq` variant is a compile error here until it has a handler.
//!
//! [`WorkerCx`] is everything a handler may touch, by reference, and it is
//! `Copy`: a handler takes it by value and passes it on by value. Every
//! handler opens with `let WorkerCx { .. } = cx;` naming only the fields its
//! body uses, so an unused field is a warning and a missing one does not
//! compile. Handlers are `pub(in crate::shard)`: reachable from `process`,
//! from nothing outside the shard module.
//!
//! | file | handlers |
//! |---|---|
//! | `kv.rs` | get, set, mset, append, delete, mget, sizes, per-tenant counts |
//! | `vindex.rs` | create, drop, list, check, consolidate, evict, snapshot, the three small questions |
//! | `tenant.rs` | erase by tenant and by prefix, reclaim, payload blob count, stats |
//! | `vector.rs` | vset, vdel, vsearch, vget, version probe, samples, live ids, reshard collections |
//!
//! `process` remains the exhaustive dispatcher; handlers own the behavior for
//! their request family and expose no surface outside the shard module.

mod gauges;
pub(super) mod kv;
pub(super) mod tenant;
pub(super) mod vector;
pub(super) mod vindex;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::RwLock;
use skeg_core::VLog;
use skeg_vector::QuantKind;
use tokio::sync::mpsc::Receiver;
use tracing::error;

use super::{
    COMPACTION_INTERVAL, IdentityCatalogue, MAX_INFLIGHT_PER_SHARD, SNAPSHOT_INTERVAL, ShardMsg,
    ShardReady, ShardReq, ShardResp, VectorEntry, VindexSet, VsearchPool, collect_live_rows,
    count_dropped_index_blobs, idle_maint_interval, recover_vindexes, snapshot_and_payload_indexes,
    unscope_key, warm_payload_indexes,
};

/// Everything a request handler may touch, by reference. `Copy` so a
/// handler passes it on by value. `read_only` is not here: it is consumed
/// by the guard in `process` and by no handler.
#[derive(Clone, Copy)]
pub(super) struct WorkerCx<'a> {
    pub(super) vlog: &'a VLog,
    pub(super) vindexes: &'a RwLock<VindexSet>,
    /// The identity of every index this shard holds, resident or evicted:
    /// what an identity probe reads, and all it reads. Built at start from
    /// what recovery opened (every registry entry, fail-closed), extended
    /// by a create, cut by a drop; an eviction closes the index and leaves
    /// its identity here. Never read through a `Vindex` lock: a search
    /// walk holds that lock for its whole duration, and a probe that
    /// waited on it would stall this shard's runtime.
    pub(super) catalogue: &'a RwLock<IdentityCatalogue>,
    /// The blob namespaces this shard certified (see `shard::provenance`).
    pub(super) provenance: &'a parking_lot::Mutex<crate::shard::provenance::Provenance>,
    pub(super) dir: &'a Path,
    pub(super) vsearch_pool: Option<&'a VsearchPool>,
    pub(super) quota: &'a Arc<crate::quota::TenantVectorQuota>,
    pub(super) memory: &'a Arc<crate::memory::MemoryGovernor>,
    pub(super) tier: QuantKind,
    pub(super) mmap_tier: bool,
    pub(super) mmap_graph: bool,
    /// Serve mode: a lazy reopen must open read-only too, or it writes the
    /// tier cache and removes incomplete runs under a server that promised
    /// to write nothing .
    pub(super) read_only: bool,
    /// Where a write refused for memory asks for a flush. `None` on a store a
    /// conversion writes, which has its own.
    pub(super) pressure: Option<&'a Pressure>,
}

/// The indexes whose writes are refused for memory, waiting for a
/// maintenance turn before the next sweep.
#[derive(Default)]
pub(super) struct Pressure {
    names: parking_lot::Mutex<HashSet<String>>,
    wake: tokio::sync::Notify,
}

impl Pressure {
    pub(super) fn press(&self, name: &str) {
        let mut names = self.names.lock();
        if !names.contains(name) {
            names.insert(name.to_owned());
            self.wake.notify_one();
        }
    }

    /// One maintenance turn for each index waiting, its delta flushed from the
    /// smallest part up. False when none that had a part to flush could: asking
    /// again before the next sweep would not help.
    pub(super) async fn relieve(
        &self,
        vindexes: &RwLock<VindexSet>,
        dir: &Path,
        shard_id: usize,
    ) -> bool {
        let names = std::mem::take(&mut *self.names.lock());
        let (mut due, mut ran) = (false, false);
        for name in names {
            let Some(arc) = vindexes.read().get(&name).cloned() else {
                continue;
            };
            if arc.with_read(|idx| idx.backend.delta_len()).await <= super::SMALL_FLUSH_ROWS {
                continue;
            }
            due = true;
            let vdir = dir.join(format!("vindex-{name}"));
            let rows = super::SMALL_FLUSH_ROWS + 1;
            ran |= super::maintenance_tick_of(&arc, &vdir, shard_id, false, rows, false)
                .await
                .is_some();
        }
        ran || !due
    }
}

/// One pass of the idle maintenance loop over the resident indexes.
///
/// Each entry is resolved by name as the sweep gets to it, and the clone is
/// gone before the next: a sweep that cloned every entry up front held them
/// all for its whole duration - a consolidate on one index is minutes - and
/// an eviction, which succeeds only when no clone is held, answered Busy for
/// every index on the shard meanwhile .
/// Every lock it and the tick take, they take asynchronously: a walk holding
/// one keeps this task waiting and the runtime free. Testing the lock here
/// and taking it in the tick would prove nothing: a walk can take it in
/// between.
#[cfg(test)]
pub(in crate::shard) async fn idle_maintenance_sweep(
    vindexes: &RwLock<VindexSet>,
    dir: &Path,
    shard_id: usize,
    prev: &mut HashMap<String, u64>,
) {
    idle_maintenance_sweep_of(vindexes, dir, shard_id, prev, false).await;
}

/// The credit a held request's task takes on this build, the most of the
/// workers started: what whoever sends such requests leaves room for.
pub(in crate::shard) static TASK_CREDIT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Test probe: the shard directories whose worker has finished its startup
/// and entered its request loop, past what it allocates once after its
/// readiness. A test that watches allocations waits here, not on a timer.
#[cfg(test)]
pub(crate) mod serving {
    use std::path::{Path, PathBuf};
    use std::sync::{Condvar, Mutex};

    static ENTERED: (Mutex<Vec<PathBuf>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

    /// Requests a worker held for a place among its tasks, every place taken.
    pub(in crate::shard) static WAITED_FOR_A_PLACE: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);
    /// The most tasks a worker's set held, ended and not reaped, as a held
    /// request's task was promised.
    pub(in crate::shard) static ENDED_AT_A_PROMISE: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    pub(in crate::shard) fn entered(dir: &Path) {
        if !super::super::TEST_REGISTRIES.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        ENTERED
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(dir.to_path_buf());
        ENTERED.1.notify_all();
    }

    /// Block until every one of `dirs` has entered its loop.
    ///
    /// # Panics
    ///
    /// If one has not within `bound`: a shard that never starts.
    pub(crate) fn wait(dirs: &[PathBuf], bound: std::time::Duration) {
        let deadline = std::time::Instant::now() + bound;
        let mut seen = ENTERED
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !dirs.iter().all(|d| seen.contains(d)) {
            let left = deadline
                .checked_duration_since(std::time::Instant::now())
                .expect("the shards did not start in time");
            seen = ENTERED
                .1
                .wait_timeout(seen, left)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
    }
}

/// [`idle_maintenance_sweep`]; `flush_only` on a store a conversion writes.
pub(in crate::shard) async fn idle_maintenance_sweep_of(
    vindexes: &RwLock<VindexSet>,
    dir: &Path,
    shard_id: usize,
    prev: &mut HashMap<String, u64>,
    flush_only: bool,
) {
    let names: Vec<String> = vindexes.read().keys().cloned().collect();
    // A name no longer resident - dropped or evicted - keeps no stamp: the
    // map would otherwise grow with every index this shard ever held.
    prev.retain(|n, _| names.contains(n));
    for name in names {
        let Some(arc) = vindexes.read().get(&name).cloned() else {
            continue; // dropped or evicted since the sweep listed it
        };
        crate::search_gate_at!(crate::failpoint::SearchFailpoint::SweepHoldsTheEntry, &name);
        // Not the delta's length, which overwrites of the same ids leave
        // where it was, nor the WAL's record count, which maintenance lowers
        // and writes raise back: the index's write stamp.
        let writes = arc.with_read(|idx| idx.backend.write_stamp()).await;
        // A test parks the sweep here, write count in hand, and starts a walk on
        // this index before the tick: the tick must wait for that walk
        // without stalling the shard.
        crate::search_gate_at!(crate::failpoint::SearchFailpoint::SweepBeforeTheTick, &name);
        // Idle == no write since the previous tick.
        let idle = prev.insert(name.clone(), writes) == Some(writes);
        let vdir = dir.join(format!("vindex-{name}"));
        // A fold reopens the index: the new object has a stamp of its own,
        // so the next sweep does not take it for quiet.
        let flush_rows = if flush_only {
            super::CONVERSION_FLUSH_ROWS
        } else {
            super::FLUSH_ROWS
        };
        super::maintenance_tick_of(&arc, &vdir, shard_id, idle, flush_rows, flush_only).await;
    }
}

// With `read_only` set the shard rejects every mutation and skips background
// compaction and snapshots: the `--mode serve` path over an offline-built
// index.
#[allow(clippy::needless_pass_by_value)]
/// A full scan's loan of the governor's memory: the reservation it holds, grown
/// as the scan asks and returned when the scan is over.
struct GovernorLoan {
    memory: Arc<crate::memory::MemoryGovernor>,
    held: Option<crate::memory::MemoryReservation>,
}

impl skeg_core::ScanLoan for GovernorLoan {
    fn resize(&mut self, bytes: u64) -> std::io::Result<()> {
        let refused = |why| std::io::Error::new(std::io::ErrorKind::OutOfMemory, why);
        match self.held.as_mut() {
            Some(held) => held.resize(bytes).map_err(refused),
            None => {
                self.held = Some(self.memory.try_reserve(bytes).map_err(refused)?);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod governor_loan_tests;

pub(super) fn run_shard(
    shard_id: usize,
    dir: PathBuf,
    mut rx: Receiver<ShardMsg>,
    read_only: bool,
    // The store a conversion is writing: its maintenance only flushes.
    converting: bool,
    tier: QuantKind,
    workers: usize,
    mmap_tier: bool,
    mmap_graph: bool,
    #[cfg(test)] snapshot_tick: Arc<crate::shard::LoopProbe>,
    #[cfg(test)] compaction_tick: Arc<crate::shard::LoopProbe>,
    quota: Arc<crate::quota::TenantVectorQuota>,
    memory: Arc<crate::memory::MemoryGovernor>,
    disk_counter: skeg_core::SharedTenantDisk,
    // Names whose catalogue fan-out never finished, decided by the coordinator
    // because deciding needs every shard's registry at once. Writable: remove
    // them. Read-only: decline to serve them.
    in_flight: Vec<String>,
    // Scoped names with a semantic router, decided by the coordinator because
    // the sidecars live beside the shards rather than inside them. A routed
    // index can hold the same logical row on two shards, so its rows are
    // reported as IDS to be deduplicated; everything else is reported as a
    // count. See `ShardReady`.
    routed: Arc<HashSet<String>>,
    // The shard's store lock, when the opener took it before deciding to
    // open - it is handed over, never released and taken again.
    lock: Option<skeg_platform::ExclusiveDirLock>,
    // What the opener promised for this shard's disk indexes before they
    // load; what is left goes back once the shard is ready.
    mut admitted: Option<crate::memory::MemoryReservation>,
    // Reports the shard's startup outcome to `ShardSet::open`: `Ok` once recovery
    // is done and the request loop is about to run, `Err` if the store cannot be
    // opened (e.g. already locked by another process). `open` blocks on this and
    // aborts startup if any shard reports `Err`. Dropping the sender without
    // signalling (a panic) unblocks the waiter with a recv error.
    ready: std::sync::mpsc::Sender<Result<ShardReady, String>>,
) -> Result<(), String> {
    // First, so it goes last: the worker's exit, whatever path it takes.
    #[cfg(test)]
    let _exit = crate::shard::spawn_fault::started(shard_id);
    // The task cells of this shard's new segments, paid until the runtime
    // that frees them has ended. This one stays here; the runtime's work
    // gets its own handle, and the credit is taken out here once the
    // runtime is gone, whoever else still holds a handle.
    let cells: std::rc::Rc<std::cell::RefCell<Cells>> = std::rc::Rc::default();
    skeg_platform::pin_current_thread_to_performance_core();
    let vsearch_pool = match (workers > 0).then(|| VsearchPool::new(workers)) {
        Some(Ok(pool)) => Some(pool),
        Some(Err(e)) => {
            let msg = format!("vsearch pool startup failed: {e}");
            let _ = ready.send(Err(msg.clone()));
            return Err(msg);
        }
        None => None,
    };

    let mut rt = tokio::runtime::Builder::new_current_thread();
    rt.thread_name("skeg-shard-io").enable_all();
    if converting {
        rt.max_blocking_threads(crate::shard::SHARD_IO_CONVERTING);
    }
    let rt = match rt.build() {
        Ok(rt) => rt,
        Err(e) => {
            let msg = format!("shard {shard_id}: runtime build failed: {e}");
            error!("{msg}");
            let _ = ready.send(Err(msg.clone()));
            return Err(msg);
        }
    };

    let store_cells = std::rc::Rc::clone(&cells);
    let ran = rt.block_on(async move {
        // A converting store's shards recover their logs one after another.
        let one_recovery = if converting {
            Some(
                super::maintenance::converting_opens()
                    .acquire()
                    .await
                    .expect("the conversion's opens are never closed"),
            )
        } else {
            None
        };
        #[cfg(test)]
        crate::shard::open_probe(&dir);
        // A full-scan recovery holds what the governor lends it: the shards
        // of a set open together, so what they hold together is what it
        // can spare, and an open that cannot be done within it is refused
        // before the process runs out of memory. A conversion's destination
        // is not asked: its open was measured and is charged to the
        // conversion's own budget before it starts.
        if !converting {
            let memory = Arc::clone(&memory);
            disk_counter.lock().set_scan_credit(Arc::new(move || {
                Box::new(GovernorLoan {
                    memory: Arc::clone(&memory),
                    held: None,
                }) as Box<dyn skeg_core::ScanLoan>
            }));
        }
        let opened = match (read_only, lock) {
            (true, _) => VLog::open_read_only_with_shared_disk(&dir, disk_counter).await,
            (false, Some(lock)) => {
                VLog::open_with_shared_disk_locked(&dir, disk_counter, lock).await
            }
            (false, None) => VLog::open_with_shared_disk(&dir, disk_counter).await,
        };
        drop(one_recovery);
        let vlog = match opened {
            Ok(v) => v,
            Err(e) => {
                // Report the failure so `ShardSet::open` aborts startup instead
                // of binding a server whose storage never came up.
                let msg = format!("shard {shard_id}: VLog::open: {e}");
                let _ = ready.send(Err(msg.clone()));
                return Err(msg);
            }
        };
        let recovery = vlog.recovery_cost();
        if recovery.full_scan {
            tracing::warn!(
                shard = shard_id,
                passes = recovery.passes,
                peak_bytes = recovery.peak_bytes,
                scanned_bytes = recovery.scanned_bytes,
                rereads = recovery.rereads,
                elapsed_ms = u64::try_from(recovery.elapsed.as_millis()).unwrap_or(u64::MAX),
                "log recovered by a full scan: no usable snapshot"
            );
        }
        // Every maintenance job on this thread syncs this log before it
        // publishes: the rows it makes durable name payload blobs in it.
        super::maintenance::install_blob_log(&vlog, shard_id);
        #[cfg(test)]
        if super::TEST_REGISTRIES.load(std::sync::atomic::Ordering::Relaxed) {
            super::maintenance::VLOG_FILE_KEYS
                .lock()
                .push((dir.clone(), vlog.active_file_key()));
        }
        // A conversion reads each value once: a cache would only hold memory
        // its budget charges.
        if converting {
            vlog.set_cache_budget(super::CONVERSION_VALUE_CACHE);
        }
        // A converting store's new segments, charged before it makes them;
        // each credit is held by what it covers and goes when that does, the
        // task cells' by this worker until its runtime is gone.
        if converting && !read_only {
            let memory = Arc::clone(&memory);
            let cells = std::rc::Rc::clone(&store_cells);
            vlog.hold_growth(move |bytes, keeper| {
                let credit = memory
                    .try_reserve(bytes)
                    .map_err(|why| std::io::Error::new(std::io::ErrorKind::OutOfMemory, why))?;
                match keeper {
                    skeg_core::vlog::Keeper::Store => Ok(Box::new(credit) as Box<dyn Send>),
                    skeg_core::vlog::Keeper::Runtime => {
                        let mut kept = cells.borrow_mut();
                        match kept.0.as_mut() {
                            Some(kept) => kept.merge(credit).expect("one governor"),
                            None => kept.0 = Some(credit),
                        }
                        Ok(Box::new(()))
                    }
                }
            });
        }

        // Each request runs as its own task on the LocalSet, so concurrent
        // writes to this shard are batched into one group commit. `VLog` is
        // `!Send` (Rc-backed), so `spawn_local` is required.
        // Caps the number of request tasks running at once on this shard.
        let inflight = std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_INFLIGHT_PER_SHARD));
        // Vector indexes: disk-backed ones are recovered from the registry;
        // flat ones are in-RAM and start empty. Shared across the
        // per-request tasks on this single-threaded LocalSet via Rc/RefCell.
        // `Arc<RwLock>` (instead of the previous `Rc<RefCell>`) so the
        // VindexSet is `Send + Sync`: dedicated VSEARCH workers can own an
        // index lock while the shard runtime continues serving KV work.
        // The read/write locks are uncontended in inline mode (~10ns acquire
        // on M1), so there is no measurable cost for the default path.
        let (vindexes, resolved) = match recover_vindexes(
            shard_id,
            &dir,
            tier,
            mmap_tier,
            mmap_graph,
            read_only,
            &in_flight,
            &memory,
            &mut admitted,
        ) {
            Ok((vindexes, resolved)) => (Arc::new(RwLock::new(vindexes)), resolved),
            Err(e) => {
                let msg = e.to_string();
                let _ = ready.send(Err(msg.clone()));
                return Err(msg);
            }
        };
        let vindexes: Arc<RwLock<VindexSet>> = vindexes;
        // Nothing else runs on this shard yet, so the per-index reads
        // below contend with no one.
        let provenance = Arc::new(parking_lot::Mutex::new(
            crate::shard::provenance::Provenance::load(&dir),
        ));
        let catalogue: Arc<RwLock<IdentityCatalogue>> = Arc::new(RwLock::new(
            vindexes
                .read()
                .iter()
                .map(|(name, entry)| {
                    let identity = entry.read().identity();
                    let held = admitted
                        .as_mut()
                        .and_then(|pool| pool.split(crate::shard::catalogue_entry_bytes(name)));
                    let cataloged = match held {
                        Some(held) => crate::shard::Cataloged::new(identity, held),
                        None => crate::shard::Cataloged::recovered(name, identity, &memory),
                    };
                    (name.clone(), cataloged)
                })
                .collect(),
        ));
        drop(admitted);
        // The registry entry and the directory went during recovery, which is
        // what stops the index being served. Its payload blobs are KV keys and
        // need the VLog, so they go here - otherwise finishing a drop would
        // leave behind exactly the blobs a completed drop reclaims, and a later
        // index reusing the name and id would serve one of them.
        for name in resolved {
            if let Err(e) = count_dropped_index_blobs(&vlog, unscope_key(&name).0, &name).await {
                error!("shard {shard_id}: reclaiming blobs of resolved '{name}': {e}");
            }
        }
        // What this shard now holds, read once and used twice: to reclaim the
        // blobs nothing names any more, and to report the rows the vector
        // quota has to be rebuilt from. Inside the readiness barrier for both
        // reasons: the store is quiescent, the registry has just been read,
        // no request has had a chance to stage a blob whose commit has not
        // landed YET - the one state the reclamation must not mistake for
        // garbage - and no write can be admitted against a count that is not
        // in place, because `open` has not returned.
        //
        // Skipped entirely in read-only: it admits no writes, so there is no
        // quota to enforce and nothing to reclaim, and this is the one O(rows)
        // pass in a serve-mode open.
        let mut report = ShardReady {
            shard: shard_id,
            // Whatever the mode: the coordinator's reading of it - whether
            // a name is the same index on every shard - does not depend on
            // whether this store admits writes.
            indexes: catalogue
                .read()
                .iter()
                .map(|(name, identity)| (name.clone(), **identity))
                .collect(),
            ..ShardReady::default()
        };
        if !read_only {
            let live = collect_live_rows(&vindexes);
            for (name, (_, rows)) in &live {
                if routed.contains(name.as_str()) {
                    report
                        .routed_ids
                        .push((name.clone(), rows.iter().map(|&(id, _)| id).collect()));
                } else {
                    report.counts.push((name.clone(), rows.len() as u64));
                }
            }
            let (kept, collected) =
                crate::shard::blobs::collect_unclaimed_blobs(&vlog, &live, &provenance).await;
            if collected > 0 {
                skeg_telemetry::add_counter(
                    skeg_telemetry::Counter::PayloadBlobsReclaimedAtOpen,
                    collected,
                );
                tracing::info!(
                    shard = shard_id,
                    collected,
                    "collected payload blobs of certified namespaces no live row names"
                );
            }
            crate::shard::blobs::compact_provenance(&vlog, &live, &provenance);
            if kept > 0 {
                skeg_telemetry::add_counter(skeg_telemetry::Counter::PayloadBlobsKeptAtOpen, kept);
                tracing::warn!(
                    shard = shard_id,
                    kept,
                    "keys of a payload blob's shape no live row names are kept: their provenance \
                     cannot be told"
                );
            }
        }
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                // Recovery (incl. the multi-second quant-tier build at 500k+)
                // is done. Warm the payload indexes too, then signal ready so
                // `open` returns and the listener can bind: the barrier is
                // there so the port opening means queryable, and a search that
                // still has to rebuild an index is not being served, it is
                // finishing the startup someone else skipped.
                let rebuilt = warm_payload_indexes(&vlog, &vindexes, &dir, &memory).await;
                let _ = ready.send(Ok(report));
                // Ready first, then persist: the file is an optimisation for the
                // next open, never a precondition for serving this one.
                //
                // A warm that had to rebuild from the log just paid for the
                // expensive path, and until now it threw the result away unless
                // the process happened to survive to the next snapshot five
                // minutes later. Worse, the snapshot is written on its own
                // schedule whether or not the payload index can be persisted, so
                // a store that kept missing that window was guaranteed a slow
                // open every single time. Pay once.
                // Always, not only after a rebuild. Recovery replays whatever
                // the log holds past the last snapshot, and a store that
                // restarts more often than the snapshot interval never gets a
                // fresh one: this open replayed 3.667.425 records and took 21
                // minutes for exactly that reason. Snapshotting here caps the
                // next replay at whatever is written from now on, and the open
                // that just finished has already paid far more than this costs.
                let _ = rebuilt;
                // A store being converted writes no snapshot of its own: what
                // one holds is not the conversion's to charge, and the store
                // is not served until the conversion is done.
                if !read_only && !converting {
                    snapshot_and_payload_indexes(
                        &vlog,
                        &vindexes,
                        &dir,
                        shard_id,
                        &mut HashMap::new(),
                        true,
                    )
                    .await;
                }
                // Every background loop is owned by this shard lifecycle. A
                // watch channel wakes sleeping loops during shutdown; work
                // already inside an operation finishes before the final file
                // barriers below are allowed to run.
                let (background_stop, background_stop_rx) = tokio::sync::watch::channel(false);
                let pressure = std::rc::Rc::new(Pressure::default());
                let mut background = tokio::task::JoinSet::new();

                // A conversion's destination is not served, so nobody scrapes
                // it.
                if !converting {
                    let (vlog, vindexes) = (vlog.clone(), vindexes.clone());
                    let mut stop = background_stop_rx.clone();
                    background.spawn_local(async move {
                        loop {
                            gauges::publish(&vlog, &vindexes);
                            tokio::select! {
                                () = tokio::time::sleep(gauges::INTERVAL) => {}
                                _ = stop.changed() => break,
                            }
                        }
                    });
                }

                // Background compaction and snapshots only earn their keep when
                // the shard accepts writes; a serve-mode shard skips both.
                if !read_only {
                    // Background compaction: reclaim dead space on this shard.
                    // Telemetry tick each time a compaction run starts. Not
                    // while converting: what it reads and rewrites is not the
                    // conversion's to charge, and the store is not served
                    // until the conversion is done.
                    if !converting {
                        let cvlog = vlog.clone();
                        let mut stop = background_stop_rx.clone();
                        #[cfg(test)]
                        let compaction_tick = compaction_tick.clone();
                        #[cfg(test)]
                        compaction_tick
                            .loops
                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        background.spawn_local(async move {
                            let mut last_reclaim: Option<std::time::Instant> = None;
                            loop {
                                #[cfg(test)]
                                tokio::select! {
                                    () = tokio::time::sleep(COMPACTION_INTERVAL) => {}
                                    () = compaction_tick.tick.notified() => {}
                                    changed = stop.changed() => {
                                        let _ = changed;
                                        break;
                                    }
                                }
                                #[cfg(not(test))]
                                tokio::select! {
                                    () = tokio::time::sleep(COMPACTION_INTERVAL) => {}
                                    changed = stop.changed() => {
                                        let _ = changed;
                                        break;
                                    }
                                }
                                match super::compaction_turn(&cvlog, &mut last_reclaim).await {
                                    Ok(super::CompactionTurn::Compacted(_)) => {
                                        #[cfg(test)]
                                        compaction_tick
                                            .worked
                                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                        skeg_telemetry::tick_counter(
                                            skeg_telemetry::Counter::CompactionRunsTotal,
                                        );
                                    }
                                    Ok(super::CompactionTurn::Reclaimed) => {
                                        #[cfg(test)]
                                        compaction_tick
                                            .worked
                                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                    }
                                    Ok(super::CompactionTurn::Idle) => { /* nothing to do this tick */ }
                                    Err(e) => {
                                        error!("shard {shard_id}: compaction failed: {e}");
                                    }
                                }
                                #[cfg(test)]
                                compaction_tick
                                    .passes
                                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                            }
                        });
                    }

                    // Background snapshot: keep restart recovery fast. Not
                    // while converting, as at the open.
                    if !converting {
                        let svlog = vlog.clone();
                        let svindexes = vindexes.clone();
                        let sdir = dir.clone();
                        let mut stop = background_stop_rx.clone();
                        #[cfg(test)]
                        let snapshot_tick = snapshot_tick.clone();
                        #[cfg(test)]
                        snapshot_tick
                            .loops
                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        background.spawn_local(async move {
                            // Stamp of the last cache written per vindex, so an
                            // idle store stops rewriting the same bytes.
                            let mut written: HashMap<String, crate::shard::PayloadMemo> =
                                HashMap::new();
                            let mut quiet = crate::shard::QuietSnapshot::default();
                            // A deadline, not a sleep made anew on every turn:
                            // the looks for quiet come round far more often
                            // and must not push the regular pass away.
                            let mut regular = tokio::time::Instant::now() + SNAPSHOT_INTERVAL;
                            loop {
                                #[cfg(test)]
                                let wake = tokio::select! {
                                    () = tokio::time::sleep_until(regular) => Some(false),
                                    () = snapshot_tick.tick.notified() => Some(false),
                                    () = snapshot_tick.quiet.notified() => {
                                        if !quiet.due(&svlog) {
                                            continue;
                                        }
                                        Some(false)
                                    }
                                    () = svlog.segment_retired() => Some(true),
                                    changed = stop.changed() => {
                                        let _ = changed;
                                        None
                                    }
                                };
                                #[cfg(not(test))]
                                let wake = tokio::select! {
                                    () = tokio::time::sleep_until(regular) => Some(false),
                                    () = tokio::time::sleep(crate::shard::SNAPSHOT_QUIET_INTERVAL) => {
                                        if !quiet.due(&svlog) {
                                            continue;
                                        }
                                        Some(false)
                                    }
                                    () = svlog.segment_retired() => Some(true),
                                    changed = stop.changed() => {
                                        let _ = changed;
                                        None
                                    }
                                };
                                regular = tokio::time::Instant::now() + SNAPSHOT_INTERVAL;
                                match wake {
                                    None => break,
                                    Some(true) => {
                                        let passes = crate::shard::snapshot_after_retirement(
                                            &svlog,
                                            &svindexes,
                                            &sdir,
                                            shard_id,
                                            &mut written,
                                            crate::shard::RETIRED_SNAPSHOT_DELAY,
                                            &mut stop,
                                        )
                                        .await;
                                        // The stop signal was consumed on the way: the
                                        // next wait would not see it again.
                                        if passes == 0 {
                                            break;
                                        }
                                        continue;
                                    }
                                    Some(false) => {}
                                }
                                snapshot_and_payload_indexes(
                                    &svlog,
                                    &svindexes,
                                    &sdir,
                                    shard_id,
                                    &mut written,
                                    false,
                                )
                                .await;
                                #[cfg(test)]
                                snapshot_tick
                                    .passes
                                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                            }
                        });
                    }

                    // Idle consolidation: a bulk load leaves an un-consolidated
                    // delta (RAM + a per-query flat scan). Once a vindex's writes
                    // go quiet - its delta is unchanged across a tick - fold it,
                    // so the served index is lean BY DEFAULT, not only after an
                    // explicit VINDEX.CONSOLIDATE. The fold runs on a blocking
                    // thread so the build does not stall the shard runtime.
                    // The rebuild runs off the write lock (begin/build/finish via
                    // off_thread_maintenance), so a query to that vindex does not
                    // wait for the fold. The lock is taken only for the initial
                    // snapshot and the final swap, both short.
                    let kvindexes = vindexes.clone();
                    let kdir = dir.clone();
                    let kpressure = pressure.clone();
                    let mut stop = background_stop_rx.clone();
                    background.spawn_local(async move {
                        // Phase-shift shards so their idle folds (each a graph
                        // rebuild) do not all run at once and stack their build
                        // buffers into one RSS spike. A process-wide
                        // permit would serialise them exactly; the stagger is the
                        // cheap version with no cross-shard plumbing.
                        tokio::select! {
                            () = tokio::time::sleep(Duration::from_secs(shard_id as u64 * 2)) => {}
                            changed = stop.changed() => {
                                let _ = changed;
                                return;
                            }
                        }
                        let mut prev: HashMap<String, u64> = HashMap::new();
                        let mut next = tokio::time::Instant::now() + idle_maint_interval();
                        // Writes refused for memory are heard between sweeps
                        // as long as answering them does some work.
                        let mut listen = !converting;
                        loop {
                            tokio::select! {
                                () = tokio::time::sleep_until(next) => {}
                                () = kpressure.wake.notified(), if listen => {
                                    listen = kpressure.relieve(&kvindexes, &kdir, shard_id).await;
                                    continue;
                                }
                                changed = stop.changed() => {
                                    let _ = changed;
                                    break;
                                }
                            }
                            idle_maintenance_sweep_of(
                                &kvindexes, &kdir, shard_id, &mut prev, converting,
                            )
                            .await;
                            next = tokio::time::Instant::now() + idle_maint_interval();
                            listen = !converting;
                        }
                    });
                }

                // The request's task, built the same way for every request: one
                // type, so its size is known before any request is admitted.
                let make_task = |msg: ShardMsg, permit: tokio::sync::OwnedSemaphorePermit| {
                    let vlog = vlog.clone();
                    let vindexes = vindexes.clone();
                    let catalogue = catalogue.clone();
                    let provenance = provenance.clone();
                    let dir = dir.clone();
                    let quota = quota.clone();
                    let memory_task = memory.clone();
                    let vsearch_pool = vsearch_pool.clone();
                    let pressure = pressure.clone();
                    let shard_id_u16 = shard_id as u16;
                    async move {
                        // Telemetry: classify the op, time the work, record.
                        // `op_kind` is borrowed-only · no Send cost on the
                        // hot path (the enum is `Copy`).
                        let op_kind = telemetry_op(&msg.req);
                        let t0 = std::time::Instant::now();
                        // A converted write's credit stays here, beside its
                        // request, until the write is done: unwrapped
                        // rather than handled inside `process`, which would
                        // box a second copy of its own future per write.
                        let (req, credit) = unhold(msg.req);
                        if credit.is_some() {
                            crate::gate_at!(
                                crate::failpoint::PlacementFailpoint::ConvertedWriteHeld,
                                held_index(&req)
                            );
                        }
                        #[cfg(any(test, feature = "failpoints"))]
                        let applied_key = credit.is_some().then(|| held_index(&req).to_owned());
                        #[cfg(any(test, feature = "failpoints"))]
                        let answered = answered_key(&req);
                        // A converted row or tombstone waits out the
                        // conversion's flush of its index, and a row the
                        // flush of a full delta, before it is written.
                        let gated = match &req {
                            ShardReq::Vset { name, .. } | ShardReq::Vdel { name, .. }
                                if credit.is_some() =>
                            {
                                let row = matches!(req, ShardReq::Vset { .. });
                                let arc = vindexes.read().get(name).cloned();
                                match arc {
                                    Some(arc) => super::maintenance::converted_write_gate(
                                        &arc, &dir, name, shard_id, row,
                                    )
                                    .await
                                    .err(),
                                    None => None,
                                }
                            }
                            _ => None,
                        };
                        let resp = if let Some(e) = gated {
                            ShardResp::Refused(e)
                        } else {
                            process(
                                crate::shard::worker::WorkerCx {
                                    vlog: &vlog,
                                    vindexes: &vindexes,
                                    catalogue: &catalogue,
                                    provenance: &provenance,
                                    dir: &dir,
                                    vsearch_pool: vsearch_pool.as_deref(),
                                    quota: &quota,
                                    memory: &memory_task,
                                    tier,
                                    mmap_tier,
                                    mmap_graph,
                                    read_only,
                                    pressure: (!converting).then_some(&*pressure),
                                },
                                req,
                                read_only,
                                Some(&msg.reply),
                            )
                            .await
                        };
                        #[cfg(any(test, feature = "failpoints"))]
                        if let Some(key) = &applied_key {
                            crate::gate_at!(
                                crate::failpoint::PlacementFailpoint::ConvertedWriteApplied,
                                key
                            );
                        }
                        // VSearch is recorded once by the scatter in `vsearch`,
                        // not once per shard: it is the only op that fans out to
                        // every worker, so a per-shard tick multiplies the count
                        // by the shard number and times a fragment of the search
                        // instead of the search. Per-shard counters carry no
                        // information for it either, since every shard receives
                        // exactly one message per search.
                        if let Some(op) = op_kind
                            && op != skeg_telemetry::Op::VSearch
                        {
                            skeg_telemetry::record_op(op, shard_id_u16, t0.elapsed());
                        }
                        #[cfg(any(test, feature = "failpoints"))]
                        if let Some(key) = answered {
                            crate::search_gate_at!(
                                crate::failpoint::SearchFailpoint::ShardAnswered,
                                &key
                            );
                        }
                        let _ = msg.reply.send(resp);
                        #[cfg(any(test, feature = "failpoints"))]
                        if let Some(key) = &applied_key {
                            crate::gate_at!(
                                crate::failpoint::PlacementFailpoint::ConvertedWriteAnswered,
                                key
                            );
                        }
                        // After the reply: handed to the caller, which holds
                        // its own, or already dropped with the send's error.
                        drop(msg.hold);
                        drop(permit); // release on completion
                        // Handed to the worker, which lets it go once it has
                        // reaped this task: the answer, the task and what it
                        // held are freed by then.
                        credit
                    }
                };
                let task_bytes = {
                    let (reply, _) = tokio::sync::oneshot::channel();
                    let probe = ShardMsg {
                        req: ShardReq::VindexExists {
                            name: String::new(),
                        },
                        reply,
                        hold: None,
                    };
                    let permit = inflight
                        .clone()
                        .try_acquire_owned()
                        .expect("no request is in flight yet");
                    // Built, measured and dropped unpolled: nothing of it runs.
                    std::mem::size_of_val(&make_task(probe, permit))
                };
                // The task's own bytes, the copy of the shard's directory it
                // takes, and the reply's block while the task holds its end:
                // the caller's promise for that block goes with the caller,
                // which may finish first. A process serves one store, its
                // shards' paths a byte apart at most: the longest. A test's
                // process starts many stores, and expects the last one's.
                let credit = admitted_bytes(task_bytes)
                    + dir.as_os_str().len() as u64
                    + crate::shard::reply_bytes();
                #[cfg(not(test))]
                TASK_CREDIT.fetch_max(credit, std::sync::atomic::Ordering::Relaxed);
                #[cfg(test)]
                TASK_CREDIT.store(credit, std::sync::atomic::Ordering::Relaxed);
                let mut requests = tokio::task::JoinSet::new();
                let mut failures = Vec::new();
                #[cfg(test)]
                serving::entered(&dir);
                loop {
                    // A finished task is reaped as soon as it ends, freed, and
                    // only then does a converted write's credit go back: it
                    // covered the task. An idle shard keeps none.
                    let msg = tokio::select! {
                        msg = rx.recv() => match msg {
                            Some(msg) => msg,
                            None => break,
                        },
                        Some(done) = requests.join_next(), if !requests.is_empty() => {
                            reaped(done, shard_id, &mut failures);
                            continue;
                        }
                    };

                    // Block here once MAX_INFLIGHT_PER_SHARD tasks are running;
                    // this stops draining the inbox and propagates backpressure.
                    let permit = match inflight.clone().try_acquire_owned() {
                        Ok(permit) => permit,
                        Err(_) => {
                            #[cfg(test)]
                            serving::WAITED_FOR_A_PLACE
                                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                            inflight
                                .clone()
                                .acquire_owned()
                                .await
                                .expect("inflight semaphore is never closed")
                        }
                    };
                    // A request that carries credit (a store being converted) has
                    // its task promised before the task exists: the future, the
                    // wrapper that holds the promise, and the runtime's own
                    // bookkeeping. Refused, the request is answered and not run.
                    let task_credit = if matches!(msg.req, ShardReq::Held { .. }) {
                        // A write's sender sees it answered; its task ends just
                        // after, on this thread, before this loop runs again;
                        // its credit goes back only once the task is reaped.
                        // The select above reaps or takes a message as either
                        // comes, and the wait for a place lets more tasks end:
                        // so the ended ones are reaped here, with no await
                        // between this and the promise. The new task is then
                        // promised beside the tasks still running only, which
                        // a sender bounds by the writes it has unanswered.
                        while let Some(done) = requests.try_join_next() {
                            reaped(done, shard_id, &mut failures);
                        }
                        #[cfg(test)]
                        serving::ENDED_AT_A_PROMISE.fetch_max(
                            requests.len().saturating_sub(
                                MAX_INFLIGHT_PER_SHARD - inflight.available_permits() - 1,
                            ),
                            std::sync::atomic::Ordering::AcqRel,
                        );
                        match memory.try_reserve(credit) {
                            Ok(credit) => Some(credit),
                            Err(e) => {
                                let _ = msg.reply.send(ShardResp::Refused(
                                    crate::shard::ShardError::Admission(
                                        crate::admission::AdmissionError::MemoryAtWrite(e),
                                    ),
                                ));
                                continue;
                            }
                        }
                    } else {
                        None
                    };
                    let task = make_task(msg, permit);
                    match task_credit {
                        Some(credit) => {
                            requests.spawn_local(Admitted {
                                task: Box::pin(task),
                                credit: Some(credit),
                            });
                        }
                        None => {
                            requests.spawn_local(async move { (task.await, None) });
                        }
                    }
                }
                // Wake sleepers now. A loop already compacting, snapshotting
                // or building maintenance completes and is joined below; it
                // must not race the final file barriers.
                let _ = background_stop.send(true);
                // Closing the inbox stops NEW work. Requests already accepted
                // by the shard are part of the shutdown barrier even if their
                // connection task hit its own drain deadline: cancelling the
                // waiter must not cancel a half-applied mutation.
                while let Some(done) = requests.join_next().await {
                    if let Err(e) = done {
                        let failure =
                            format!("shard {shard_id}: request task failed while draining: {e}");
                        error!("{failure}");
                        failures.push(failure);
                    }
                }
                crate::search_gate_at!(
                    crate::failpoint::SearchFailpoint::ShutdownBeforeBackgroundDrain,
                    "shutdown-background-drain"
                );
                while let Some(done) = background.join_next().await {
                    if let Err(e) = done {
                        failures.push(format!(
                            "shard {shard_id}: background task failed while draining: {e}"
                        ));
                    }
                }

                // Segment files are immutable and synced before publication,
                // but each disk index has a mutable append WAL. Synchronise
                // every one and retain every error before moving to the VLog.
                let indexes: Vec<(String, VectorEntry)> = {
                    let g = vindexes.read();
                    g.iter()
                        .map(|(name, arc)| (name.clone(), arc.clone()))
                        .collect()
                };
                for (name, index) in indexes {
                    if let Err(e) = index.read().backend.sync_wal() {
                        failures.push(format!(
                            "shard {shard_id}: vector WAL sync for '{name}' failed: {e}"
                        ));
                    }
                }
                // Channel closed: flush the active committer for durability.
                //
                // The last barrier this shard gets, and the one nobody is
                // waiting on - which is exactly why its result must not go
                // into `let _`: a shutdown that could not land its final batch
                // would look identical to a clean one. The committer counts it
                // in `skeg_vlog_flush_failures_total`; this line says which
                // shard, and is the only place the reason is written down.
                #[cfg(feature = "failpoints")]
                if let Some(ms) = std::env::var("SKEG_TEST_SHUTDOWN_FLUSH_DELAY_MS")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                {
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                }
                #[cfg(feature = "failpoints")]
                let injected = std::env::var("SKEG_TEST_SHUTDOWN_FLUSH_ERROR")
                    .ok()
                    .map(|kind| {
                        let errno = match kind.as_str() {
                            "EIO" => 5,
                            "ENOSPC" => 28,
                            other => panic!("unknown shutdown flush failpoint {other}"),
                        };
                        Err(skeg_core::Error::Io(std::io::Error::from_raw_os_error(
                            errno,
                        )))
                    });
                #[cfg(not(feature = "failpoints"))]
                let injected: Option<Result<(), skeg_core::Error>> = None;
                let flush = match injected {
                    Some(result) => result,
                    None => vlog.flush().await,
                };
                if let Err(e) = flush {
                    failures.push(format!(
                        "shard {shard_id}: final flush before shutdown failed: {e}"
                    ));
                } else if !read_only && !converting {
                    // The periodic pass runs every few minutes, so a store
                    // stopped soon after its last writes would leave the next
                    // open to replay them and to rebuild every payload index
                    // from the log, one read per row. Saved here, as the open
                    // saves them, over a log the flush has just made durable.
                    snapshot_and_payload_indexes(
                        &vlog,
                        &vindexes,
                        &dir,
                        shard_id,
                        &mut HashMap::new(),
                        false,
                    )
                    .await;
                }
                if failures.is_empty() {
                    Ok(())
                } else {
                    for failure in &failures {
                        error!("{failure}");
                    }
                    Err(failures.join("; "))
                }
            })
            .await
    });
    #[cfg(test)]
    crate::shard::runtime_probe(crate::shard::RuntimeEnd::Ran);
    drop(rt);
    #[cfg(test)]
    crate::shard::runtime_probe(crate::shard::RuntimeEnd::Gone);
    drop(std::mem::take(&mut *cells.borrow_mut()));
    #[cfg(test)]
    crate::shard::runtime_probe(crate::shard::RuntimeEnd::Returned);
    ran
}

/// The task cells' credit a worker keeps for its stores.
#[derive(Default)]
struct Cells(Option<crate::memory::MemoryReservation>);

#[cfg(test)]
impl Drop for Cells {
    fn drop(&mut self) {
        if self.0.is_some() {
            crate::shard::runtime_probe(crate::shard::RuntimeEnd::Released);
        }
    }
}

/// True for requests that change durable state. A serve-mode shard rejects
/// these so an offline-built index is served strictly read-only.
fn is_mutation(req: &ShardReq) -> bool {
    // A held request is what it holds: a converted write, or a read.
    if let ShardReq::Held { req, .. } | ShardReq::Answered { req, .. } = req {
        return is_mutation(req);
    }
    matches!(
        req,
        ShardReq::Set(..)
            | ShardReq::SetMany(..)
            | ShardReq::SetConverted(..)
            | ShardReq::Append(..)
            | ShardReq::IncrBy(..)
            | ShardReq::Del(..)
            | ShardReq::EraseTenant { .. }
            | ShardReq::ErasePrefix { .. }
            | ShardReq::Reclaim
            | ShardReq::VindexCreate { .. }
            | ShardReq::VindexRecode { .. }
            | ShardReq::VindexAlter { .. }
            | ShardReq::VindexDrop { .. }
            | ShardReq::VindexConsolidate { .. }
            | ShardReq::SnapshotAndPayloadIndexes
            | ShardReq::Vset { .. }
            | ShardReq::Vdel { .. }
    )
}

/// Map a `ShardReq` to the corresponding telemetry op classifier.
///
/// Returns `None` for ops that should not appear in the operation
/// counters (e.g. internal `Stats` ping). Kept as a free function so
/// the hot-path call site stays trivially inlineable.
#[inline]
fn telemetry_op(req: &ShardReq) -> Option<skeg_telemetry::Op> {
    use skeg_telemetry::Op;
    match req {
        #[cfg(test)]
        ShardReq::PayloadLoaded { .. } => None,
        #[cfg(test)]
        ShardReq::FlushNow { .. } => None,
        #[cfg(test)]
        ShardReq::Census { .. } => None,
        #[cfg(test)]
        ShardReq::Contents => None,
        ShardReq::Get(..) | ShardReq::MgetBatch(..) | ShardReq::MgetBounded(..) => Some(Op::Get),
        // The size probe is not an operation a client asked for: it is the
        // first half of the `MgetBounded` that follows it, and counting both
        // would double every KV read in the op counters.
        ShardReq::ValueSizes(..) => None,
        ShardReq::Set(..) | ShardReq::SetMany(..) | ShardReq::Append(..) | ShardReq::IncrBy(..) => {
            Some(Op::Set)
        }
        ShardReq::Del(..) => Some(Op::Del),
        ShardReq::Vset { .. } => Some(Op::VSet),
        ShardReq::Vsearch { .. } => Some(Op::VSearch),
        ShardReq::Vdel { .. } => Some(Op::VDel),
        // An erase is one request but N deletes; counting it as a single Del
        // would understate it and counting it as N would hide its latency, so
        // it stays out of the op counters until it has its own classifier.
        ShardReq::EraseTenant { .. }
        | ShardReq::ErasePrefix { .. }
        | ShardReq::Reclaim
        | ShardReq::SetConverted(..)
        | ShardReq::Held { .. }
        | ShardReq::ContentsWindow { .. }
        | ShardReq::Answered { .. }
        | ShardReq::CountTenantKeys(_)
        | ShardReq::Vget { .. }
        | ShardReq::VgetWithPayload { .. }
        | ShardReq::RowRead { .. }
        | ShardReq::SampleVectors { .. }
        | ShardReq::CollectMoves { .. }
        | ShardReq::LiveIds { .. }
        | ShardReq::PayloadBlobs { .. }
        | ShardReq::StillCurrent { .. }
        | ShardReq::CollectBoundary { .. }
        | ShardReq::GraphSample { .. }
        | ShardReq::VindexCreate { .. }
        | ShardReq::VindexList
        | ShardReq::VindexInfo { .. }
        | ShardReq::VindexExists { .. }
        | ShardReq::VindexIdentity { .. }
        | ShardReq::VindexCheck { .. }
        | ShardReq::WantsIvf { .. }
        | ShardReq::VindexRecode { .. }
        | ShardReq::VindexAlter { .. }
        | ShardReq::VindexDrop { .. }
        | ShardReq::VindexConsolidate { .. }
        | ShardReq::SnapshotAndPayloadIndexes
        | ShardReq::Evict { .. }
        | ShardReq::IndexStats
        | ShardReq::TenantCacheBytes(_)
        | ShardReq::Stats => None,
    }
}

/// A request's task and the credit promised for it before it was spawned:
/// the task boxed once that promise was taken, and the promise handed back
/// with the task's own output, to be let go once the set has reaped the task
/// and freed its cell.
struct Admitted<F> {
    task: std::pin::Pin<Box<F>>,
    credit: Option<crate::memory::MemoryReservation>,
}

impl<F: std::future::Future> std::future::Future for Admitted<F> {
    type Output = (F::Output, Option<crate::memory::MemoryReservation>);

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        this.task
            .as_mut()
            .poll(cx)
            .map(|out| (out, this.credit.take()))
    }
}

/// A request's task reaped: it and its cell are freed, so the request's
/// credit, then the task's, go. A task that failed is said and kept for the
/// shard's exit.
fn reaped<A, B>(
    done: Result<(A, B), tokio::task::JoinError>,
    shard_id: usize,
    failures: &mut Vec<String>,
) {
    match done {
        Ok((credit, task)) => {
            drop(credit);
            drop(task);
        }
        Err(e) => {
            let failure = format!("shard {shard_id}: request task failed: {e}");
            error!("{failure}");
            failures.push(failure);
        }
    }
}

/// What the runtime allocates for one task spawned into a `JoinSet` beyond
/// the future it runs: the task's cell around an [`Admitted`], and the set's
/// entry for it. The runtime's, not ours to size: measured on this build's
/// tokio as a 256-byte cell around a 24-byte [`Admitted`] and a 56-byte entry,
/// and checked against the allocator by
/// `conversion_tests::a_task_s_bookkeeping_is_within_its_bound`.
pub(in crate::shard) const TASK_BOOKKEEPING: usize = 232 + 56;

/// The credit an admitted request's task takes: its future of
/// `future` bytes, boxed, the [`Admitted`] holding it, and the runtime's
/// bookkeeping.
pub(in crate::shard) fn admitted_bytes(future: usize) -> u64 {
    (future + std::mem::size_of::<Admitted<std::future::Pending<()>>>() + TASK_BOOKKEEPING) as u64
}

/// [`Admitted`] spawned into `set` on `credit`: the production path, named for
/// the test that checks its bookkeeping bound.
#[cfg(test)]
pub(in crate::shard) fn spawn_admitted<F>(
    set: &mut tokio::task::JoinSet<(F::Output, Option<crate::memory::MemoryReservation>)>,
    task: F,
    credit: crate::memory::MemoryReservation,
) where
    F: std::future::Future + 'static,
    F::Output: 'static,
{
    set.spawn_local(Admitted {
        task: Box::pin(task),
        credit: Some(credit),
    });
}

/// A converted write and its credit apart; any other request as it is.
fn unhold(req: ShardReq) -> (ShardReq, Option<crate::memory::MemoryReservation>) {
    match req {
        ShardReq::Held { req, credit } => (*req, Some(credit)),
        req => (req, None),
    }
}

/// The index a held write is for: the key its gate is armed under.
fn held_index(req: &ShardReq) -> &str {
    match req {
        ShardReq::Vset { name, .. } | ShardReq::Vdel { name, .. } => name,
        _ => "",
    }
}

async fn process(
    cx: crate::shard::worker::WorkerCx<'_>,
    req: ShardReq,
    read_only: bool,
    // Where this reply is going, so that work which can still be stopped can
    // notice nobody is waiting for it: a caller whose deadline fired, or whose
    // task was dropped, has already let go of the other end.
    reply: Option<&tokio::sync::oneshot::Sender<ShardResp>>,
) -> ShardResp {
    if read_only && is_mutation(&req) {
        return ShardResp::Err("server is in serve mode (read-only)".to_owned());
    }
    match req {
        // ── vector ops (synchronous; no await while the RefCell is borrowed) ──
        ShardReq::VindexCreate {
            name,
            dim,
            kind,
            disk,
            persistence,
            l_search,
            generation,
            contract,
        } => {
            crate::shard::worker::vindex::on_vindex_create(
                cx,
                name,
                dim,
                kind,
                disk,
                persistence,
                l_search,
                generation,
                contract,
            )
            .await
        }
        #[cfg(test)]
        ShardReq::FlushNow { name } => crate::shard::worker::vindex::on_flush_now(cx, name).await,
        #[cfg(test)]
        ShardReq::PayloadLoaded { name } => {
            crate::shard::worker::vindex::on_payload_loaded(cx, name).await
        }
        #[cfg(test)]
        ShardReq::Census { name } => crate::shard::worker::vindex::on_census(cx, name).await,
        ShardReq::WantsIvf { name } => crate::shard::worker::vindex::on_wants_ivf(cx, name).await,
        ShardReq::VindexCheck { name } => {
            crate::shard::worker::vindex::on_vindex_check(cx, name).await
        }
        ShardReq::VindexList => crate::shard::worker::vindex::on_vindex_list(cx).await,
        ShardReq::VindexIdentity { name } => {
            crate::shard::worker::vindex::on_vindex_identity(cx, &name)
        }
        ShardReq::VindexExists { name } => {
            crate::shard::worker::vindex::on_vindex_exists(cx, name).await
        }
        ShardReq::VindexInfo {
            name,
            sample_rows,
            sample_bytes,
        } => {
            crate::shard::worker::vindex::on_vindex_info(cx, name, sample_rows, sample_bytes).await
        }
        ShardReq::SnapshotAndPayloadIndexes => {
            crate::shard::worker::vindex::on_snapshot_and_payload_indexes(cx).await
        }
        ShardReq::VindexConsolidate { name, turn } => {
            let _turn = turn;
            crate::gate_at!(
                crate::failpoint::PlacementFailpoint::ConsolidateHeld,
                &cx.dir.display().to_string()
            );
            crate::shard::worker::vindex::on_vindex_consolidate(cx, name).await
        }
        ShardReq::Evict { name } => crate::shard::worker::vindex::on_evict(cx, name).await,
        ShardReq::IndexStats => crate::shard::worker::vindex::on_index_stats(cx).await,
        ShardReq::VindexRecode {
            name,
            contract,
            codes,
        } => crate::shard::worker::vindex::on_vindex_recode(cx, name, contract, codes).await,
        ShardReq::VindexAlter {
            name,
            contract,
            codes,
        } => crate::shard::worker::vindex::on_vindex_alter(cx, name, contract, codes).await,
        ShardReq::VindexDrop {
            name,
            tenant,
            credit,
            require_present,
        } => {
            crate::shard::worker::vindex::on_vindex_drop(cx, name, tenant, credit, require_present)
                .await
        }
        ShardReq::CountTenantKeys(tenant) => {
            crate::shard::worker::kv::on_count_tenant_keys(cx, tenant).await
        }
        ShardReq::EraseTenant { tenant, durability } => {
            crate::shard::worker::tenant::on_erase_tenant(cx, tenant, durability).await
        }
        ShardReq::ErasePrefix {
            tenant,
            subject,
            durability,
        } => crate::shard::worker::tenant::on_erase_prefix(cx, tenant, subject, durability).await,
        ShardReq::Reclaim => crate::shard::worker::tenant::on_reclaim(cx).await,
        ShardReq::Vset {
            name,
            id,
            vector,
            tenant,
            limit,
            disk_limit,
            effect,
            version,
            payload,
        } => {
            #[cfg(any(test, feature = "failpoints"))]
            let done = format!("{name}#{id}");
            let resp = crate::shard::worker::vector::on_vset(
                cx, name, id, vector, tenant, limit, disk_limit, effect, version, payload,
            )
            .await;
            #[cfg(any(test, feature = "failpoints"))]
            crate::gate_at!(crate::failpoint::PlacementFailpoint::VsetDone, &done);
            resp
        }
        ShardReq::Vget { name, id } => crate::shard::worker::vector::on_vget(cx, name, id).await,
        ShardReq::VgetWithPayload { name, id } => {
            crate::shard::worker::vector::on_vget_with_payload(cx, name, id).await
        }
        ShardReq::RowRead { name, id } => crate::shard::conversion::on_row_read(cx, name, id).await,
        ShardReq::SampleVectors { name, count } => {
            crate::shard::worker::vector::on_sample_vectors(cx, name, count).await
        }
        ShardReq::CollectMoves {
            name,
            centroids,
            own,
            after,
            limit,
            tenant,
        } => {
            crate::shard::worker::vector::on_collect_moves(
                cx, name, centroids, own, after, limit, tenant,
            )
            .await
        }
        ShardReq::CollectBoundary {
            name,
            centroids,
            after,
            limit,
            tau,
            tenant,
        } => {
            crate::shard::worker::vector::on_collect_boundary(
                cx, name, centroids, after, limit, tau, tenant,
            )
            .await
        }
        ShardReq::LiveIds { name } => crate::shard::worker::vector::on_live_ids(cx, name).await,
        ShardReq::SetConverted(key, value) => {
            crate::shard::conversion::on_set_converted(cx, key, value).await
        }
        // Unwrapped by the worker before it gets here.
        ShardReq::Held { .. } => {
            ShardResp::Err("a held request reached the handlers wrapped".to_owned())
        }
        #[cfg(test)]
        ShardReq::Contents => crate::shard::conversion::on_contents(cx).await,
        ShardReq::Answered { req, credit } => {
            #[cfg(any(test, feature = "failpoints"))]
            let dir = cx.dir.display().to_string();
            let resp = Box::pin(process(cx, *req, read_only, reply)).await;
            let answered = ShardResp::Answered(Box::new(crate::shard::conversion::Answered {
                resp,
                _credit: credit,
            }));
            #[cfg(any(test, feature = "failpoints"))]
            crate::gate_at!(crate::failpoint::PlacementFailpoint::ReadAnswered, &dir);
            answered
        }
        ShardReq::ContentsWindow {
            cursor,
            records,
            bytes,
            credit,
        } => {
            #[cfg(any(test, feature = "failpoints"))]
            let dir = cx.dir.display().to_string();
            let window =
                crate::shard::conversion::on_contents_window(cx, cursor, records, bytes, credit)
                    .await;
            #[cfg(any(test, feature = "failpoints"))]
            crate::gate_at!(crate::failpoint::PlacementFailpoint::WindowBuilt, &dir);
            window
        }
        ShardReq::PayloadBlobs { tenant, name } => {
            crate::shard::worker::tenant::on_payload_blobs(cx, tenant, name).await
        }
        ShardReq::StillCurrent { name, id, version } => {
            crate::shard::worker::vector::on_still_current(cx, name, id, version).await
        }
        ShardReq::GraphSample { name, count } => {
            crate::shard::worker::vector::on_graph_sample(cx, name, count).await
        }
        ShardReq::Vdel {
            name,
            id,
            tenant,
            effect,
            version,
        } => crate::shard::worker::vector::on_vdel(cx, name, id, tenant, effect, version).await,
        ShardReq::Vsearch {
            name,
            query,
            k,
            l_search,
            tenant,
            want_payload,
            filter,
            explain,
            authority,
            #[cfg(feature = "diag-timing")]
            diag,
        } => {
            #[cfg(not(feature = "diag-timing"))]
            let diag = (0, 0);
            crate::shard::worker::vector::on_vsearch(
                cx,
                name,
                query,
                k,
                l_search,
                tenant,
                want_payload,
                filter,
                explain,
                authority,
                diag,
                reply,
            )
            .await
        }

        ShardReq::Get(key, tenant) => crate::shard::worker::kv::on_get(cx, key, tenant).await,
        ShardReq::Set(key, val, dur, tenant, disk_limit) => {
            crate::shard::worker::kv::on_set(cx, key, val, dur, tenant, disk_limit).await
        }
        ShardReq::SetMany(pairs, dur, tenant, disk_limit) => {
            crate::shard::worker::kv::on_set_many(cx, pairs, dur, tenant, disk_limit).await
        }
        ShardReq::Append(key, val, dur, tenant, disk_limit) => {
            crate::shard::worker::kv::on_append(cx, key, val, dur, tenant, disk_limit).await
        }
        ShardReq::IncrBy(key, delta, dur, tenant, disk_limit) => {
            crate::shard::worker::kv::on_incr_by(cx, key, delta, dur, tenant, disk_limit).await
        }
        ShardReq::Del(key, dur) => crate::shard::worker::kv::on_del(cx, key, dur).await,
        ShardReq::TenantCacheBytes(tenant) => {
            crate::shard::worker::kv::on_tenant_cache_bytes(cx, tenant).await
        }
        ShardReq::ValueSizes(items, tenant) => {
            crate::shard::worker::kv::on_value_sizes(cx, items, tenant).await
        }
        ShardReq::MgetBounded(items, tenant) => {
            crate::shard::worker::kv::on_mget_bounded(cx, items, tenant).await
        }
        ShardReq::MgetBatch(items, tenant) => {
            crate::shard::worker::kv::on_mget_batch(cx, items, tenant).await
        }
        ShardReq::Stats => crate::shard::worker::tenant::on_stats(cx).await,
    }
}

/// The key a test parks a request's answer under: a bounded KV read's first
/// key as its owner wrote it, a `VGET`'s index name.
#[cfg(any(test, feature = "failpoints"))]
fn answered_key(req: &ShardReq) -> Option<String> {
    match req {
        ShardReq::MgetBounded(items, _) => items
            .first()
            .and_then(|(_, key, _)| skeg_core::keyspace::split(key))
            .map(|(_, key)| String::from_utf8_lossy(key).into_owned()),
        ShardReq::Vget { name, .. } | ShardReq::VgetWithPayload { name, .. } => Some(name.clone()),
        _ => None,
    }
}
