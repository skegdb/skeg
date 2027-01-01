// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Thread-per-core sharding.
//!
//! Each shard owns a `VLog` and runs on a dedicated thread pinned to a
//! performance core. Shards are shared-nothing: the `VLog` is touched only by
//! its own worker thread, so no locking is needed on the storage fast path.
//!
//! Requests reach a shard over an `mpsc` channel; the worker replies on a
//! per-request `tokio::oneshot`. Keys route deterministically by
//! `xxh3_64(key) % n_shards`.
//!
//! # Placement authority, and the order its locks are taken in
//!
//! A semantically-resharded vindex cannot compute an id's shard, so the
//! coordinator keeps an owner map for it. That map is read to DECIDE where a
//! point op goes and written to RECORD where it put a row, while
//! `rebuild_owner_maps` replaces the whole thing from a fresh scan. Ordering
//! those two is not optional: a publish that lands between a decision and its
//! commit can silently undo it (`docs/adr-placement-authority.md`).
//!
//! So each index has ONE authority - `ShardSetInner::placement`, a
//! `tokio::sync::RwLock` per SCOPED NAME:
//!
//! - **exclusive** for the whole per-name body of a rebuild (scan AND publish)
//!   and for `drop_router_state`;
//! - **shared for the whole decision-and-commit** of `vset` (routed), `vdel`,
//!   `vget`, `owners_of`, `check`, the cardinality read of `vindex_drop`, and
//!   the per-row body of `reshard` and `overlap`;
//! - **per name, never global**: a global lock would make one tenant's reshard
//!   stall every other tenant's point ops.
//!
//! **Lock order: `placement(read|write)` -> `owner_stripe(name, id)` -> shard
//! mailbox.** Never re-entered, and never taken in the other order.
//! `tokio::sync::RwLock` is FIFO, so a reader that waits for something a
//! queued writer needs is a deadlock; what keeps the mailbox out of that cycle
//! is that a shard worker never touches `placement`. `ensure_owner_map` is the
//! only thing that may upgrade to the exclusive lock, so it runs at the TOP of
//! an entry point, before any stripe and with no guard in hand. The owner map
//! itself is reachable only through accessors that take the guard as an
//! argument, so reading it without the authority does not compile - except
//! for a search, which reads it without the authority by design: each shard
//! through an `Authority` while it scores, the coordinator once at the
//! merge (`authorise_merged`).
//!
//! # Where things live
//!
//! `ShardSet` is one inherent impl spread over sibling files, one method
//! group each; every file is the same type and the same methods, so a
//! `self.` call crosses files without indirection.
//!
//! | file | group |
//! |---|---|
//! | `mod.rs` | the state, its substrate (lifecycle, placement, versions), the request protocol, the free helpers |
//! | `kv.rs` | the KV data path: get, set, mset, mget, append |
//! | `vector.rs` | the vector data path: vset, vget, vdel, vsearch and payloads |
//! | `vindex.rs` | vindex lifecycle: create, drop, list, consolidate, erase |
//! | `tenant.rs` | the scoped tenant view, quota, erasure, reclaim |
//! | `health.rs` | stats, health, check, the control handle, broadcast |
//! | `reshard.rs` | reshard, overlap, the IVF router and its training |
//! | `maintenance.rs` | the LSM ladder: one decision per vindex per tick, the fold budget, the off-thread build protocol |
//! | `blobs.rs` | payload blob keys, live rows, orphan reclaim, the sweeps |
//! | `registry.rs` | the on-disk vindex registry: format, read, write, persist |
//! | `recovery.rs` | opening every registered index at start, reopening one lazily |
//! | `worker/mod.rs` | `WorkerCx`, `run_shard`, `process` (the read-only guard and the exhaustive match), `is_mutation`, `telemetry_op` |
//! | `worker/kv.rs` | `on_get` .. `on_count_tenant_keys` |
//! | `worker/vindex.rs` | `on_vindex_create` .. `on_payload_loaded` |
//! | `worker/tenant.rs` | `on_erase_tenant` .. `on_stats` |
//! | `worker/vector.rs` | `on_vset` .. `on_collect_boundary` |
//!
//! Methods a sibling file needs that are not public API are `pub(super)`;
//! the handlers, reached from `process`, are `pub(in crate::shard)`; nothing
//! is widened further than that.

#[cfg(test)]
mod alter_tests;
mod blobs;
#[cfg(test)]
mod catalogue_race_tests;
pub(crate) mod code_policy;
mod conversion;
#[cfg(test)]
mod conversion_tests;
pub(crate) mod provenance;
#[cfg(test)]
mod provenance_tests;
#[cfg(test)]
mod vget_row_tests;
#[cfg(test)]
pub(crate) use conversion::ShardContents;
#[cfg(test)]
pub(crate) use conversion::hold;
pub(crate) use conversion::{
    Cursor, Next, Record, blob_key_bytes, kv_write_bytes, payload_blob_of, request_bytes,
    row_write_bytes, tombstone_write_bytes, window_bytes,
};

/// The caller's end of a reply channel and the promise that covers the
/// channel while it holds it. The receiver is declared first: it goes first,
/// and the promise after it, whether the answer is taken or the caller gives
/// up.
struct Reply {
    rx: oneshot::Receiver<ShardResp>,
    _credit: Option<crate::memory::MemoryReservation>,
}

impl std::future::Future for Reply {
    type Output = Result<ShardResp, oneshot::error::RecvError>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        std::pin::Pin::new(&mut self.rx).poll(cx)
    }
}

/// What a request's reply channel allocates: one block holding the answer's
/// slot and the channel's state, freed by whichever end goes last. Measured on
/// this build's tokio (a 336-byte [`ShardResp`] in a 400-byte block); checked
/// by `conversion_tests::a_reply_channel_is_within_its_bound`.
pub(crate) fn reply_bytes() -> u64 {
    (std::mem::size_of::<ShardResp>() + REPLY_CHANNEL_STATE) as u64
}

/// The channel's own state beside the answer's slot: its flags, the two
/// ends' wakers and the shared count.
const REPLY_CHANNEL_STATE: usize = 64;

/// The credit a held request's task takes, as the workers measured it at
/// startup: zero before any worker has started.
pub(crate) fn request_task_credit() -> u64 {
    worker::TASK_CREDIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// What the shards reserve for `requests` held requests in flight at once,
/// each its task ([`request_task_credit`]) and its reply's channel
/// ([`reply_bytes`]): theirs, taken from the same budget, beside whatever
/// the requests' sender holds. `None` on overflow.
pub(crate) fn request_tasks_bytes(requests: usize) -> Option<u64> {
    (requests as u64).checked_mul(request_task_credit().checked_add(reply_bytes())?)
}
use std::collections::BTreeMap;

use blobs::{collect_live_rows, count_dropped_index_blobs, count_payload_blobs, sweep_prefix};
mod health;
mod index_lock;
mod kv;
mod lock_queue;
mod maintenance;
#[path = "../memory_report.rs"]
pub(crate) mod memory_report;
mod payload_budget;
#[cfg(test)]
use maintenance::Rung;
#[cfg(test)]
use maintenance::maintenance_tick;
pub use maintenance::{DEFAULT_FOLD_CONCURRENCY, fold_concurrency, install_fold_concurrency};
use maintenance::{MaintenanceOutcome, maintenance_tick_of, try_off_thread_maintenance};
pub use payload_budget::{
    DEFAULT_READ_SLOTS as DEFAULT_PAYLOAD_READ_SLOTS,
    install_read_slots as install_payload_read_slots,
};
// Seen by the tests through `use super::*`.
#[cfg(test)]
use maintenance::{
    LsmState, fold_budget_for_tests, fold_budget_size_for_tests, is_budgeted, ladder_plan,
    maintenance_tick_at, maintenance_tick_waiting, off_thread_maintenance,
    try_off_thread_maintenance_with_abort, try_off_thread_maintenance_with_abort_and_budget,
};
#[cfg(test)]
pub(crate) mod create_crash_tests;
#[cfg(all(test, feature = "diag-timing"))]
mod diag_job_tests;
#[cfg(test)]
mod filtered_profile_tests;
#[cfg(test)]
mod inspect;
#[cfg(test)]
mod inspect_kernels;
#[cfg(test)]
mod intent_table_tests;
#[cfg(test)]
mod legacy_store_tests;
#[cfg(test)]
mod payload_cache_tests;
mod recovery;
#[cfg(test)]
mod settle_tests;
use recovery::{get_or_reopen, recover_vindexes};
mod registry;
pub(crate) use registry::MAX_VINDEXES_PER_SHARD;
use registry::{persist_registry, persist_registry_removing, read_registry};
// Seen by the tests through `use super::*`.
#[cfg(test)]
use registry::{VINDEX_REGISTRY, VINDEX_REGISTRY_V2_MAGIC, write_registry};
mod job;
mod reshard;
mod reshard_page;
mod routed_pool;
mod tenant;
mod vector;
/// The fixture that writes a pre-generation `SVI2` registry, for the crate's
/// other tests: the alternative is a second copy of that byte layout in every
/// module that needs one.
#[cfg(test)]
pub(crate) use vector::tests::write_legacy_registry_named;
pub use vector::{ProbeCost, SearchExplain};
mod vindex;
mod worker;
#[cfg(test)]
pub(crate) use worker::serving;
mod writable;
use parking_lot::{Mutex, RwLock};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
#[cfg(test)]
pub(crate) use worker::vindex::generation_millis;
pub(crate) use writable::WritableRoot;

/// Monotonic milliseconds since process start. Cheap; used to stamp a vindex's
/// `last_access` for the tiering controller's LRU ordering.
fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Upper bounds on the attacker-controlled VSEARCH knobs. `l_search` sizes the
/// disk-graph beam (and thus a `SmallVec::with_capacity`); `k` sizes the result
/// set and rerank pool. Generous enough for any real query, low enough that a
/// single request cannot drive a multi-GiB allocation into `panic=abort`.
pub(crate) const MAX_VSEARCH_K: usize = 4_096;
/// The request-side clamp is the engine's own ceiling: the same number
/// bounds what a query asks for and what an index may be created with.
const MAX_VSEARCH_L_SEARCH: u32 = skeg_vector::MAX_L_SEARCH as u32;

/// How often each shard checks whether a segment needs compacting.
const COMPACTION_INTERVAL: Duration = Duration::from_secs(60);

/// How often each shard writes an index snapshot for fast recovery.
const SNAPSHOT_INTERVAL: Duration = Duration::from_secs(300);

/// How long after a compaction retired a segment the snapshot is written
/// again. The retirement removes the snapshot, and a store that is killed
/// before the next regular pass opens by reading every segment. Retirements
/// that follow one another inside the delay share one pass.
const RETIRED_SNAPSHOT_DELAY: Duration = if cfg!(test) {
    Duration::from_millis(20)
} else {
    Duration::from_secs(30)
};

/// How often each shard looks whether it has gone quiet with writes its
/// snapshot does not cover. A test wakes the look itself.
#[cfg_attr(test, allow(dead_code))]
pub(in crate::shard) const SNAPSHOT_QUIET_INTERVAL: Duration = Duration::from_secs(10);

/// The fewest unsaved changes a quiet store is saved for ahead of the regular
/// pass. An open after a crash reads every one of them back, and for a
/// payload index that is a read per row.
const QUIET_SNAPSHOT_MIN_CHANGES: u64 = if cfg!(test) { 8 } else { 1024 };

/// A quiet store is saved early only when its unsaved changes are at least
/// one in this many of the keys it holds: a snapshot costs what the store
/// holds, so a small burst on a large store waits for the regular pass.
const QUIET_SNAPSHOT_SHARE: u64 = 16;

/// Tells a store that has stopped being written with enough behind its
/// snapshot: the end of a bulk load, which the regular pass would leave
/// unsaved for minutes.
#[derive(Default)]
pub(in crate::shard) struct QuietSnapshot {
    seen: Option<(u64, u64)>,
}

impl QuietSnapshot {
    /// One look, every [`SNAPSHOT_QUIET_INTERVAL`]: true when nothing changed
    /// since the look before and what is unsaved is worth a snapshot.
    pub(in crate::shard) fn due(&mut self, vlog: &VLog) -> bool {
        let lag = vlog.snapshot_lag();
        let quiet = self.seen == Some(lag.state);
        self.seen = Some(lag.state);
        quiet
            && lag.changes >= QUIET_SNAPSHOT_MIN_CHANGES
            && lag.changes.saturating_mul(QUIET_SNAPSHOT_SHARE) >= vlog.len() as u64
    }
}

/// The least a reclaim for tombstones is worth asking for: below it the
/// tombstones a recovery holds are too few to matter.
const TOMBSTONE_RECLAIM_MIN_BYTES: u64 = if cfg!(test) { 1 } else { 64 << 20 };

/// How long after one reclaim for tombstones the next may start.
const TOMBSTONE_RECLAIM_INTERVAL: Duration = Duration::from_secs(600);

/// What one turn of a shard's background compaction did.
#[derive(Debug, PartialEq, Eq)]
enum CompactionTurn {
    /// A segment below the live ratio was rewritten and removed.
    Compacted(u16),
    /// Tombstones were a quarter of the log or more, and the reclaim that
    /// takes out the ones that bury nothing ran.
    Reclaimed,
    Idle,
}

/// One turn of the compaction loop: the segment below the live ratio, if
/// there is one; otherwise, when a quarter of what the shard has read is
/// tombstones and the last reclaim for them is old enough, a reclaim.
///
/// The compactor alone cannot take a tombstone out - it cannot see every
/// segment a key's older values may be in - so a store that deletes keys it
/// never writes again keeps one tombstone for each, and every restart
/// without a snapshot has to hold them.
async fn compaction_turn(
    vlog: &VLog,
    last_reclaim: &mut Option<std::time::Instant>,
) -> Result<CompactionTurn, skeg_core::Error> {
    if let Some(segment) = vlog.maybe_compact().await? {
        return Ok(CompactionTurn::Compacted(segment));
    }
    let (tombstones, used) = vlog.tombstone_bytes();
    let due = last_reclaim.is_none_or(|at| at.elapsed() >= TOMBSTONE_RECLAIM_INTERVAL);
    if due && tombstones >= TOMBSTONE_RECLAIM_MIN_BYTES && tombstones.saturating_mul(4) >= used {
        *last_reclaim = Some(std::time::Instant::now());
        vlog.reclaim_all_dead().await?;
        return Ok(CompactionTurn::Reclaimed);
    }
    Ok(CompactionTurn::Idle)
}

/// Passes tried for one retirement, the delay apart, when writing fails. Past
/// that the regular pass is the only retry: a disk that refuses is not asked
/// again every half minute.
const RETIRED_SNAPSHOT_ATTEMPTS: u32 = 3;

/// Default of `search.deadline_ms`.
pub const DEFAULT_VSEARCH_DEADLINE: Duration = Duration::from_secs(30);
/// Default of `maintenance.idle_interval_ms`.
pub const DEFAULT_IDLE_MAINT_INTERVAL: Duration = Duration::from_secs(10);

static VSEARCH_DEADLINE: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
static IDLE_MAINT_INTERVAL: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();

/// Set the process's VSEARCH deadline (`search.deadline_ms`), once, before
/// the first search. `Err` with the deadline already installed when they
/// differ.
pub fn install_vsearch_deadline(deadline: Duration) -> Result<(), Duration> {
    install_once(&VSEARCH_DEADLINE, deadline)
}

/// Set how often shards check their disk vindexes for maintenance
/// (`maintenance.idle_interval_ms`), once, before the shards start. `Err`
/// with the interval already installed when they differ.
pub fn install_idle_maint_interval(interval: Duration) -> Result<(), Duration> {
    install_once(&IDLE_MAINT_INTERVAL, interval)
}

fn install_once<T: Copy + PartialEq>(cell: &std::sync::OnceLock<T>, value: T) -> Result<(), T> {
    match *cell.get_or_init(|| value) {
        held if held == value => Ok(()),
        held => Err(held),
    }
}

/// How long a VSEARCH waits for any one shard before it fails closed. Not a
/// latency target - searches answer in milliseconds - but the bound that
/// turns "a shard never answered" from a search held open forever, permit
/// and all, into a named error. The installed value; without one,
/// `SKEG_VSEARCH_DEADLINE_MS` at each search, else the default.
pub fn vsearch_deadline() -> Duration {
    VSEARCH_DEADLINE.get().copied().unwrap_or_else(|| {
        std::env::var("SKEG_VSEARCH_DEADLINE_MS")
            .ok()
            .and_then(|s| s.parse().ok())
            .map_or(DEFAULT_VSEARCH_DEADLINE, Duration::from_millis)
    })
}

/// How often a shard checks its disk vindexes for maintenance (runs-merge /
/// delete-patch / idle consolidate). The installed value; without one,
/// `SKEG_IDLE_MAINT_MS` at each check, else the default.
pub fn idle_maint_interval() -> Duration {
    IDLE_MAINT_INTERVAL.get().copied().unwrap_or_else(|| {
        std::env::var("SKEG_IDLE_MAINT_MS")
            .ok()
            .and_then(|s| s.parse().ok())
            .map_or(DEFAULT_IDLE_MAINT_INTERVAL, Duration::from_millis)
    })
}

/// Only fold an idle delta once it is at least this large; below this the flat
/// scan is cheap and a rebuild would churn the graph for little gain.
const IDLE_CONSOLIDATE_MIN: usize = 4096;

/// Flush the delta (L0) into a run off-thread once it reaches this many rows.
/// The server disables the engine's inline auto-flush and drives it here, so
/// ingest never blocks on a run build.
pub(crate) const FLUSH_ROWS: usize = 4096;

/// The parts a delta is flushed in when there is no memory to flush it whole,
/// by the name of their estimate, largest first. The small one is what room
/// is left for after any other flush or merge, whose promise was larger.
const PART_FLUSHES: [(&str, usize); 2] = [
    ("part-flush", FLUSH_ROWS),
    ("small-flush", SMALL_FLUSH_ROWS),
];
const SMALL_FLUSH_ROWS: usize = FLUSH_ROWS / 4;

/// The most rows one flush of a store a conversion writes takes. A write to
/// an index whose delta holds this many waits for the flush that takes them.
pub(crate) const CONVERSION_FLUSH_ROWS: usize = 1024;

/// The delta a converted row waits at for a flush: a test that measures the
/// writes' heap raises it, so no flush runs beside them.
#[cfg(test)]
pub(crate) static CONVERTED_GATE_ROWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(CONVERSION_FLUSH_ROWS);

/// The value cache of a store opened for its conversion, per shard: one
/// byte, which no entry fits.
pub(crate) const CONVERSION_VALUE_CACHE: usize = 1;

/// Fold the LSM runs into one (cheap, O(runs), base untouched) once the run
/// count reaches this. Keeps per-query walk cost bounded under churn without
/// waiting for a full consolidate. Fires regardless of idle - it is cheap and
/// takes only two short locks around an off-thread build.
const RUNS_MERGE_TRIGGER: usize = 4;

/// Reclaim dead base rows in place (delete-patch, O(deleted)) once tombstones
/// reach base/this (~6%): frequent enough to stay in delete-patch's cheap
/// regime, so the base stays clean without a full O(live) rebuild.
const DELETE_PATCH_DEAD_DIVISOR: usize = 16;

/// Below this base size a full consolidate is already cheap; don't bother with
/// an in-place delete-patch.
const DELETE_PATCH_MIN_BASE: usize = 4096;

use bytes::Bytes;
use futures_util::stream::StreamExt;
use skeg_core::{Durability, VLog};

use crate::payload::{Filter, PayloadIndex, parse_fields};
use skeg_vector::{
    ConsolidateBuilt, ConsolidateJob, DeletePatchBuilt, DeletePatchJob, DiskVamanaIndex, FlatIndex,
    FlushBuilt, FlushJob, IvfBuilt, IvfJob, MaintenanceKind, PayloadRef, QuantKind, RunMergeBuilt,
    RunMergeJob, VectorVersion,
};
use tokio::sync::mpsc::Sender;
use tokio::sync::{Semaphore, oneshot};
use tracing::error;
use xxhash_rust::xxh3::xxh3_64;

/// Per-shard vector indexes, keyed by VINDEX name. Each shard holds the
/// fragment of every index whose `vec_id` hashes to that shard; a VSEARCH
/// scatters across all shards and the results are merged.
///
/// Each entry is wrapped in its own `Arc<IndexLock>` (a `RwLock` with its resident RAM mirrored beside it) so vector ops on
/// **different** vindexes can run in parallel (the outer map is locked
/// only for the duration of the lookup, then released). Ops on the
/// **same** vindex still serialize, which is required for correctness:
/// `VectorBackend::search` takes `&mut self` because the disk path
/// mutates the working-set cache and the streaming-insert buffer.
/// A vindex: the vector backend plus its payload index, behind one lock so a
/// VSET updates both atomically and a filtered VSEARCH reads a consistent view.
struct Vindex {
    backend: VectorBackend,
    /// Declared, like `backend`, before the promises below that cover them:
    /// fields drop in declaration order, and a heap must be freed before the
    /// credit that covered it goes back.
    payload: PayloadIndex,
    /// The same process-wide governor used by socket and delta admission.
    /// Maintenance reads it from the entry so every path through the shared
    /// scheduler is budgeted and a new call site cannot forget to pass it.
    governor: Arc<crate::memory::MemoryGovernor>,
    /// Whether this copy is expected to survive a restart. See
    /// [`Persistence`]: separate from the backend on purpose, which is the
    /// whole point of the split.
    persistence: Persistence,
    /// What this index has promised the process-wide governor for the heap its
    /// delta is holding. Resized as the delta grows, and released when the
    /// `Vindex` is dropped.
    ///
    /// Held for as long as the memory is. The part in use is marked as landed
    /// ([`Vindex::settle_memory`]) once a new reading of the headroom has it,
    /// so a live source does not count it twice and the bound does not depend
    /// on how quickly `memory.current` catches up.
    memory: Option<crate::memory::MemoryReservation>,
    /// What the shard keeps for this index beside its engine (its resident
    /// and catalogue entries), and for a disk index its engine's fixed
    /// heap, held for as long as the index is.
    catalog_memory: Option<crate::memory::MemoryReservation>,
    /// What this index has promised the process-wide governor for
    /// `payload`'s mutable delta heap (`shadowed`/`by_field`/`by_id`) -
    /// the same governor and the same chunked grow/shrink shape as
    /// `memory` above, kept as a SEPARATE promise because the two grow on
    /// different writes and a shared one would let a payload-only VSET
    /// double-charge the vector delta it never touched.
    payload_memory: Option<crate::memory::MemoryReservation>,
    /// Quantization kind accepted at creation or resolved from the registry;
    /// a CREATE never substitutes another representation.
    kind: u8,
    /// The contract of a disk index: what the registry records and the open
    /// is held to. `None` for a flat one, which is never recorded.
    contract: Option<skeg_vector::contract::IndexContract>,
    /// Which incarnation of this name the open index is. Minted at
    /// `VINDEX.CREATE`, persisted in the registry, and part of every payload
    /// blob key this index writes.
    generation: IndexGeneration,
    /// True once the payload index reflects all stored blobs. A freshly created
    /// vindex starts loaded (VSETs fill the index directly); a recovered one
    /// starts unloaded and is rebuilt from the blobs on the first filtered
    /// search (see `ensure_payload_loaded`).
    payload_loaded: bool,
    /// One HEAVY maintenance job at a time for THIS vindex (consolidate,
    /// runs-merge, delete-patch, ivf). The engine's comments assumed a single
    /// outstanding job; nothing enforced it, so an explicit command could
    /// overlap the automatic loop and two runs-merges could snapshot the same
    /// runs. The flush is deliberately NOT gated: it is designed to coexist
    /// (it preserves delta/flushing) and must never queue behind a heavy job
    /// waiting on the global budget.
    ///
    /// An `Arc` so a caller can clone it under a brief read lock and then
    /// acquire it holding NO lock at all.
    heavy: Arc<tokio::sync::Semaphore>,
    /// Set by a committed VINDEX.DROP, under this entry's write lock. A
    /// maintenance job still holding the entry checks it under the same
    /// lock before it begins or publishes: the name may already belong to a
    /// new index, and whatever this one built is not its to install.
    dropped: bool,
    /// Consecutive maintenance ticks the flush has won while a merge was
    /// also due. Fixed priority plus an early return means a permanently-hot
    /// rung starves the ones below it forever; this is the aging that breaks
    /// the tie.
    flush_streak: AtomicU64,
    /// Set while the conversion's one flush works on this index, from
    /// before its estimate to after its finish: the converted writes wait
    /// it out, so the flush's rows and tombstones are bounded by the writes
    /// already past that check.
    converted_flushing: std::sync::atomic::AtomicBool,
}

/// Bytes reserved in one step. The delta grows a row at a time and the
/// governor is an atomic compare-exchange, so asking per row would be correct
/// and wasteful; a megabyte is about a thousand rows at 256 dimensions.
const MEMORY_CHUNK: u64 = 1024 * 1024;

/// The step in force: [`MEMORY_CHUNK`] unless the process chose another.
static PROMISE_STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(MEMORY_CHUNK);

/// Choose the step an index's promise moves by, for the whole process and
/// before any index is made or loaded. A promise always covers the heap it
/// is for, whatever the step: a smaller one keeps less beyond that heap and
/// asks the governor more often. A conversion, whose budget is counted to
/// the byte and whose every index would otherwise keep a megabyte, takes a
/// small one.
pub fn install_promise_step(bytes: u64) {
    PROMISE_STEP.store(bytes.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// `want` rounded up to a whole number of `step`s.
fn stepped(want: u64, step: u64) -> u64 {
    want.div_ceil(step).saturating_mul(step)
}

/// A fold's candidate and the credit covering it. Fields drop in order: the
/// payload is freed before its credit.
struct FoldCandidate {
    payload: PayloadIndex,
    credit: crate::memory::MemoryReservation,
}

impl Vindex {
    /// Hold a promise covering `want` bytes of delta, rounded up to whole
    /// chunks. Grows and SHRINKS: a flush that gave the heap back is picked up
    /// here on the next write, which is the only moment the answer matters.
    /// An idle index keeps its last promise, which is memory it is not using -
    /// harmless, because an idle store is not the one under pressure.
    ///
    /// Growing takes the new promise BEFORE dropping the old, so a refusal
    /// leaves the existing one intact. It also means the two overlap for an
    /// instant; chunking makes that instant rare.
    #[cfg(test)]
    fn reserve_memory(
        &mut self,
        governor: &Arc<crate::memory::MemoryGovernor>,
        want: u64,
    ) -> Result<(), crate::memory::MemoryRejected> {
        Self::reserve_into(&mut self.memory, governor, want)
    }

    /// [`Self::reserve_memory`]'s counterpart for `payload`'s delta heap.
    /// Same chunked grow/shrink promise, a separate `Option` so the two
    /// budgets never overwrite each other.
    fn reserve_payload_memory(
        &mut self,
        governor: &Arc<crate::memory::MemoryGovernor>,
        want: u64,
    ) -> Result<(), crate::memory::MemoryRejected> {
        Self::reserve_into(&mut self.payload_memory, governor, want)
    }

    /// Admit the two mutable heaps of one VSET as one decision.
    ///
    /// A vector promise must not become wider if the payload half of the same
    /// write is refused (nor vice versa).  The first growth is rolled back by
    /// resizing its existing RAII promise, so there is neither a stale chunk
    /// nor a double-reservation peak while the two admissions are decided.
    fn reserve_write_memory(
        &mut self,
        governor: &Arc<crate::memory::MemoryGovernor>,
        vector_want: u64,
        payload_want: Option<u64>,
    ) -> Result<(), crate::memory::MemoryRejected> {
        let vector_before = Self::reservation_bytes(&self.memory);
        let vector_grew = Self::grow_into(&mut self.memory, governor, vector_want)?;
        if let Some(want) = payload_want
            && let Err(rejected) = Self::grow_into(&mut self.payload_memory, governor, want)
        {
            if vector_grew {
                Self::set_reservation(&mut self.memory, governor, vector_before)
                    .expect("rolling a reservation back to a smaller size cannot refuse");
            }
            return Err(rejected);
        }
        Ok(())
    }

    /// Refuse a write that would take the last room a flush needs: deltas that
    /// fill the budget to the end can never leave memory again. A delta past
    /// the smallest part keeps the room of a part; a smaller one that of the
    /// smallest, since many small indexes fill the budget as a large one does.
    /// Not where no flush would fit even with nothing else in memory, nor
    /// while a job of this index runs, whose own room comes back when it ends.
    fn leaves_room_to_flush(
        &self,
        governor: &crate::memory::MemoryGovernor,
        vector_want: u64,
        payload_want: Option<u64>,
    ) -> Result<(), crate::memory::MemoryRejected> {
        let grows = |promise, want| {
            Self::chunked_memory(want).saturating_sub(Self::reservation_bytes(promise))
        };
        let grows = grows(&self.memory, vector_want)
            + payload_want.map_or(0, |want| grows(&self.payload_memory, want));
        let VectorBackend::Disk(index) = &self.backend else {
            return Ok(());
        };
        if grows == 0 || index.job_in_flight() {
            return Ok(());
        }
        for (part, _) in PART_FLUSHES
            .iter()
            .filter(|(_, rows)| index.delta_len() > *rows)
        {
            // The estimate grows a little with the rows the next step admits.
            let room = self
                .backend
                .maintenance_working_set_bytes(part)
                .saturating_add(MEMORY_CHUNK);
            // Out of reach even with the whole delta on disk: a smaller part.
            if governor.excess(room)? <= index.delta_vector_bytes() {
                return governor.has_room(grows.saturating_add(room));
            }
        }
        if index.delta_len() <= SMALL_FLUSH_ROWS {
            let room = index
                .flush_working_set_bytes_of(SMALL_FLUSH_ROWS)
                .saturating_add(((SMALL_FLUSH_ROWS as u64) << 11) + MEMORY_CHUNK);
            if governor.excess(room)? <= governor.reserved_bytes() {
                return governor.has_room(grows.saturating_add(room));
            }
        }
        Ok(())
    }

    fn reservation_bytes(promise: &Option<crate::memory::MemoryReservation>) -> u64 {
        promise
            .as_ref()
            .map_or(0, crate::memory::MemoryReservation::bytes)
    }

    /// Grow only.  A write that has not committed must not shrink a promise
    /// which still covers the old heap; [`Self::settle_memory`], at the
    /// release of the write lock, owns shrinking.
    fn grow_into(
        promise: &mut Option<crate::memory::MemoryReservation>,
        governor: &Arc<crate::memory::MemoryGovernor>,
        want: u64,
    ) -> Result<bool, crate::memory::MemoryRejected> {
        let need = Self::chunked_memory(want);
        let held = Self::reservation_bytes(promise);
        if need <= held {
            return Ok(false);
        }
        match promise {
            Some(reservation) => reservation.resize(need)?,
            None => *promise = Some(governor.try_reserve(need)?),
        }
        Ok(true)
    }

    fn set_reservation(
        promise: &mut Option<crate::memory::MemoryReservation>,
        governor: &Arc<crate::memory::MemoryGovernor>,
        bytes: u64,
    ) -> Result<(), crate::memory::MemoryRejected> {
        let need = Self::chunked_memory(bytes);
        match (promise.as_mut(), need) {
            (Some(_), 0) => *promise = None,
            (Some(reservation), _) => reservation.resize(need)?,
            (None, 0) => {}
            (None, _) => *promise = Some(governor.try_reserve(need)?),
        }
        Ok(())
    }

    fn chunked_memory(want: u64) -> u64 {
        stepped(
            want,
            PROMISE_STEP.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Bring the vector promise to the heap the backend holds now, so it lies
    /// in `[resident, chunked(resident)]`. Every release of the write lock
    /// and every load passes through here, so a maintenance job that grew or
    /// gave back heap, and an index loaded from disk, are charged for what
    /// they hold rather than for what the last write asked.
    ///
    /// Short of the heap, the promise is reconciled to it exactly, past the
    /// budget if need be: the heap exists already, and the excess makes the
    /// next admission refuse. Wider than a whole chunk over it, it shrinks to
    /// the chunk. In between it stays, so a write that grew it by a chunk is
    /// not given back and asked for again on every row.
    ///
    /// What is covered is the backend's own estimate, `resident_bytes`:
    /// graph, ids, quantised tier, delta and flush staging, tombstones,
    /// retiring segments, IVF router and attributes. Not covered here:
    /// `versions` (see `memory_breakdown`), the payload index (its own
    /// promise), and allocator overhead.
    fn settle_memory(&mut self) {
        let resident = self.backend.resident_bytes();
        let held = Self::reservation_bytes(&self.memory);
        if held < resident {
            match self.memory.as_mut() {
                Some(promise) => promise.reconcile_resident(resident),
                None => self.memory = Some(self.governor.charge_resident(resident)),
            }
        } else if held > Self::chunked_memory(resident) {
            let _shrink_cannot_refuse =
                Self::set_reservation(&mut self.memory, &self.governor, resident);
        }
        if let Some(promise) = self.memory.as_mut() {
            promise.land(resident);
        }
    }

    /// The chunked grow/shrink promise both `memory` and `payload_memory`
    /// use, parameterised over which one - one formula, checked against the
    /// governor the same way regardless of which delta is growing.
    fn reserve_into(
        promise: &mut Option<crate::memory::MemoryReservation>,
        governor: &Arc<crate::memory::MemoryGovernor>,
        want: u64,
    ) -> Result<(), crate::memory::MemoryRejected> {
        let need = Self::chunked_memory(want);
        if promise.as_ref().is_some_and(|r| r.bytes() == need) {
            return Ok(()); // the common case: same chunk count as last time
        }
        Self::set_reservation(promise, governor, need)?;
        Ok(())
    }

    /// Swap `payload`'s mutable delta for the mapped `disk` a fold just wrote
    /// to `payload.idx`, freeing the heap the delta was holding - but ONLY if
    /// this is still the same incarnation (`generation`), nothing mutated the
    /// index (`epoch_before` still current) since the caller took the
    /// snapshot it persisted, AND the new index's directory (an ordinary
    /// heap `BTreeMap` - only the postings become a mapping) fits the
    /// governor's admission. A write that committed in between must never
    /// vanish from the postings a filtered search relies on, and a directory
    /// too large to admit must never become resident anyway: either failure
    /// leaves the old, fully-populated index published and the file just
    /// sitting on disk as a warm-start candidate for the next open or the
    /// next successful fold.
    ///
    /// `candidate_credit` is the candidate's OWN reservation, taken by the
    /// caller before `disk` was opened and parsed. It is deliberately NOT
    /// drawn from `self.payload_memory`: the live index keeps its credit for
    /// as long as its memory is alive, and this call either transfers the
    /// candidate's credit in (on a swap, where the old memory dies with the
    /// assignment) or drops it (on any refusal). Nothing here ever has to
    /// re-buy credit it gave up - a shrink-then-restore cannot be made safe
    /// on a governor other indexes draw from, because the room released in
    /// between is free for any of them to take and no restore can demand it
    /// back.
    ///
    /// Returns why the swap did not happen, if it did not.
    fn try_fold_payload(
        &mut self,
        generation: u128,
        epoch_before: u64,
        disk: crate::payload_disk::DiskPostings,
        candidate_credit: crate::memory::MemoryReservation,
    ) -> Result<(), FoldRefusal> {
        // One owner before any refusal: whichever way this returns, the
        // candidate is freed while its credit still covers it.
        let mut candidate = FoldCandidate {
            payload: PayloadIndex::from_disk(disk),
            credit: candidate_credit,
        };
        if self.generation.get() != generation || self.payload.epoch() != Some(epoch_before) {
            return Err(FoldRefusal::Stale);
        }
        // Measured through the SAME `payload_heap_bytes` every other
        // admission site uses - wrapping `disk` costs nothing, so measuring
        // the real value costs nothing either, and it is what keeps this
        // from silently drifting from a second formula. The parsed size can
        // exceed the pre-parse estimate the caller reserved against (a
        // `BTreeMap`'s nodes are not in the serialized bytes), so the
        // candidate's own promise grows here if it must.
        let need = Self::chunked_memory(candidate.payload.payload_heap_bytes());
        if candidate.credit.resize(need).is_err() {
            return Err(FoldRefusal::CandidateGrowth);
        }
        // One step, so there is no instant where the published payload and
        // the promise covering it disagree: the old payload's memory is
        // freed by the assignment, and the old promise is dropped by the
        // one that replaces it.
        let FoldCandidate { payload, credit } = candidate;
        self.payload = payload;
        self.payload_memory = Some(credit);
        Ok(())
    }

    /// False when this copy cannot take a write safely: registered before
    /// generations, or logging its delta in a format without row versions.
    fn takes_writes(&self) -> bool {
        !self.generation.is_legacy() && self.backend.records_versions()
    }

    fn writable(&self, name: &str) -> Result<(), ShardError> {
        if self.takes_writes() {
            Ok(())
        } else {
            Err(ShardError::IndexNeedsConversion {
                index: name.to_owned(),
                form: if self.generation.is_legacy() {
                    self.legacy_form()
                } else {
                    LegacyForm::Unversioned
                },
            })
        }
    }

    /// The form of this copy were it recorded before generations, from the
    /// layout it opened in. Read only for such a copy, which takes no write
    /// and no maintenance job (`takes_writes`): nothing installs a base or
    /// rewrites its log while it is open, and a reopen reads the layout
    /// again. A flat index is never recorded, so never one.
    fn legacy_form(&self) -> LegacyForm {
        match &self.backend {
            VectorBackend::Disk(d) => {
                LegacyForm::of_legacy(d.opened_from_slot(), d.records_versions(), true)
            }
            VectorBackend::Flat(_) => LegacyForm::Rewritten,
        }
    }

    /// An index of this server, at a fixed generation. Used by the tests that
    /// build a `Vindex` by hand, where there is no catalogue to have minted
    /// one; a test that wants the pre-generation index asks `new_at` for it.
    #[cfg(test)]
    fn new(backend: VectorBackend, kind: u8) -> Self {
        Self::new_with_governor(
            backend,
            kind,
            crate::memory::MemoryGovernor::unlimited_for_tests(),
        )
    }

    #[cfg(test)]
    fn new_with_governor(
        backend: VectorBackend,
        kind: u8,
        governor: Arc<crate::memory::MemoryGovernor>,
    ) -> Self {
        Self::new_at(backend, kind, IndexGeneration::new(1), governor)
    }

    fn new_at(
        backend: VectorBackend,
        kind: u8,
        generation: IndexGeneration,
        governor: Arc<crate::memory::MemoryGovernor>,
    ) -> Self {
        // Derived from the backend, which is exactly what the two
        // properties being one field always meant: a flat index nobody
        // declared durable is ephemeral, a disk index is its files. The
        // create path passes an explicit value once the wire carries one;
        // until then this keeps behaviour identical while the TYPES stop
        // conflating the two.
        let persistence = match &backend {
            VectorBackend::Flat(_) => Persistence::Ephemeral,
            VectorBackend::Disk(_) => Persistence::Durable,
        };
        // Every disk index this build creates is cosine at the built-in
        // parameters, so its contract follows from its code and its `L`. An
        // index reopened from a registry that records one takes that instead
        // ([`Self::with_contract`]).
        #[allow(clippy::cast_possible_truncation)] // L is u32 on disk
        let contract = match &backend {
            VectorBackend::Flat(_) => None,
            VectorBackend::Disk(d) => QuantKind::from_wire(kind).map(|code| {
                skeg_vector::contract::IndexContract::legacy_cosine(code, d.l_search() as u32)
            }),
        };
        Self {
            backend,
            contract,
            governor,
            persistence,
            memory: None,
            catalog_memory: None,
            payload_memory: None,
            kind,
            generation,
            payload: PayloadIndex::default(),
            payload_loaded: true,
            heavy: Arc::new(tokio::sync::Semaphore::new(1)),
            dropped: false,
            flush_streak: AtomicU64::new(0),
            converted_flushing: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Start from a promise already taken: what the index allocates as it is
    /// made, promised before. Settled to its resident bytes from there.
    fn with_memory(mut self, promise: crate::memory::MemoryReservation) -> Self {
        self.memory = Some(promise);
        self
    }

    /// Hold what the shard keeps for this index beside its engine: given
    /// back with the index, never settled with the engine's own promise.
    fn with_catalog_memory(mut self, held: crate::memory::MemoryReservation) -> Self {
        self.catalog_memory = Some(held);
        self
    }

    /// Say what this copy's persistence is, instead of taking the one
    /// `new_at` derives from the backend. The create path uses this to
    /// carry what the REQUEST said; nothing else should need it.
    fn with_persistence(mut self, persistence: Persistence) -> Self {
        self.persistence = persistence;
        self
    }

    /// Take `contract` instead of the one `new_at` derives: the engine
    /// builds and reranks with its parameters from here on.
    ///
    /// # Errors
    ///
    /// The engine's refusal, when `contract` does not describe the index.
    fn with_contract(
        mut self,
        contract: skeg_vector::contract::IndexContract,
    ) -> Result<Self, String> {
        self.set_contract(contract)?;
        Ok(self)
    }

    /// [`with_contract`](Self::with_contract) on an index in service.
    fn set_contract(
        &mut self,
        contract: skeg_vector::contract::IndexContract,
    ) -> Result<(), String> {
        if let VectorBackend::Disk(d) = &mut self.backend {
            d.apply_contract(&contract).map_err(|e| e.to_string())?;
        }
        self.contract = Some(contract);
        Ok(())
    }

    /// Take the contract `to` holds the codes of, and return the way back.
    fn recode(&mut self, to: skeg_vector::Recoded) -> std::io::Result<skeg_vector::Recoded> {
        let VectorBackend::Disk(d) = &mut self.backend else {
            return Err(std::io::Error::other("a flat index has no codes"));
        };
        let contract = *to.contract();
        let back = d.recode_finish(to)?;
        self.contract = Some(contract);
        self.kind = contract.code.to_wire().unwrap_or(self.kind);
        Ok(back)
    }

    /// A vindex reopened from disk: its payload index is empty and must be
    /// rebuilt from the stored blobs before a filtered search can use it.
    /// What the shard keeps for it while it is open is already in the heap,
    /// and charged as such - see [`resident_entry_bytes`].
    fn recovered(
        name: &str,
        backend: VectorBackend,
        kind: u8,
        generation: IndexGeneration,
        governor: Arc<crate::memory::MemoryGovernor>,
    ) -> Self {
        let fixed = match &backend {
            VectorBackend::Disk(_) => skeg_vector::index_fixed_heap_bytes() as u64,
            VectorBackend::Flat(_) => 0,
        };
        let held = governor.charge_resident(resident_entry_bytes(name) + fixed);
        Self {
            payload_loaded: false,
            ..Self::new_at(backend, kind, generation, governor)
        }
        .with_catalog_memory(held)
    }

    /// [`Self::recovered`], from a promise taken before the backend was
    /// opened: the engine's bound ([`reopened_engine_bytes`]). Settled to
    /// its resident bytes once the lock takes it.
    fn recovered_within(
        name: &str,
        backend: VectorBackend,
        kind: u8,
        generation: IndexGeneration,
        governor: Arc<crate::memory::MemoryGovernor>,
        mut admitted: crate::memory::MemoryReservation,
    ) -> std::io::Result<Self> {
        let entry = resident_entry_bytes(name) + skeg_vector::index_fixed_heap_bytes() as u64;
        let held = admitted.split(entry).ok_or_else(|| {
            std::io::Error::other(format!("index '{name}': admitted for less than its entry"))
        })?;
        Ok(Self {
            payload_loaded: false,
            ..Self::new_at(backend, kind, generation, governor)
        }
        .with_memory(admitted)
        .with_catalog_memory(held))
    }

    /// The identity of this copy: only an alter changes it, under the
    /// entry's write lock, so a reader that holds the guard for anything else
    /// reads it for free.
    #[allow(clippy::cast_possible_truncation)] // dim and L are u32 on disk
    fn identity(&self) -> IndexIdentity {
        let (disk, l_search) = match &self.backend {
            VectorBackend::Flat(_) => (false, 0),
            VectorBackend::Disk(d) => (true, d.l_search() as u32),
        };
        IndexIdentity {
            dim: self.backend.dim() as u32,
            kind: self.kind,
            disk,
            persistence: self.persistence,
            l_search,
            contract: self.contract,
            incarnation: Incarnation::of(self.generation, self.legacy_form()),
        }
    }

    /// One canonical snapshot for every reporting surface.  The lock mirror
    /// and `VINDEX.INFO` must not each rebuild this accounting independently:
    /// doing so lets `SKEG.STATS`, `IndexStat`, and the operator-facing info
    /// disagree about the same index.
    fn memory_snapshot(&self) -> index_lock::ResidentSnapshot {
        let engine = self.backend.memory_breakdown();
        let (payload_directory_heap, payload_postings_mapped, payload_delta_heap) =
            self.payload.memory_bytes();
        let report = memory_report::per_index(
            self.backend.approx_ram_bytes() as usize,
            self.backend.len(),
            memory_report::EngineMemory {
                vectors_heap: engine.vectors_heap,
                graph_heap: engine.graph_heap,
                graph_mapped: engine.graph_mapped,
                quant_heap: engine.quant_heap,
                quant_mapped: engine.quant_mapped,
                ids_versions_maps_heap: engine.ids_versions_maps_heap,
                mutable_heap: engine.mutable_heap,
                router_heap: engine.router_heap,
                query_cache_heap: engine.query_cache_heap,
            },
            payload_directory_heap,
            payload_postings_mapped,
            payload_delta_heap,
            skeg_vector::process_query_cache().stats().limit,
        );
        index_lock::ResidentSnapshot {
            resident_bytes: report.legacy_resident_bytes,
            bytes_ram: report.bytes_ram,
            bytes_mapped: report.bytes_mapped,
            query_cache_bytes: report.query_cache_bytes,
            query_cache_budget: report.query_cache_budget,
            vectors: report.vectors,
        }
    }
}

type VectorEntry = Arc<index_lock::IndexLock>;
type VindexSet = HashMap<String, VectorEntry>;

fn index_is_busy_for_eviction(entry: &VectorEntry) -> bool {
    entry.is_busy() || Arc::strong_count(entry) > 1
}
/// The identity of every index this shard holds, resident or evicted, by
/// scoped name: the registry's entries plus the flat indexes that live in
/// RAM only. Filled at start from what recovery opened, extended by a
/// create, cut by a drop; an eviction leaves it alone. An identity probe
/// reads this and nothing else - not a file, and not the per-index lock a
/// search walk holds for its whole duration. See `WorkerCx::catalogue`.
type IdentityCatalogue = HashMap<String, Cataloged>;

/// An index's entry in the identity catalogue. It holds what the shard
/// keeps for the index whether its engine is open or not - see
/// [`catalogue_entry_bytes`] - and gives it back when it leaves the
/// catalogue, which only a drop does.
#[derive(Debug)]
pub(super) struct Cataloged {
    identity: IndexIdentity,
    _held: crate::memory::MemoryReservation,
}

impl Cataloged {
    pub(super) fn new(identity: IndexIdentity, held: crate::memory::MemoryReservation) -> Self {
        Self {
            identity,
            _held: held,
        }
    }

    /// The entry's identity after an alter; what it holds stays the same.
    pub(super) fn set_identity(&mut self, identity: IndexIdentity) {
        self.identity = identity;
    }

    /// An entry recovery found: what it holds is already in the heap.
    pub(super) fn recovered(
        name: &str,
        identity: IndexIdentity,
        governor: &Arc<crate::memory::MemoryGovernor>,
    ) -> Self {
        Self::new(
            identity,
            governor.charge_resident(catalogue_entry_bytes(name)),
        )
    }

    #[cfg(test)]
    pub(super) fn held(&self) -> u64 {
        self._held.bytes()
    }
}

impl std::ops::Deref for Cataloged {
    type Target = IndexIdentity;
    fn deref(&self) -> &IndexIdentity {
        &self.identity
    }
}

/// A heap copy of `name`, its allocation rounded up to the allocator's class.
fn named(name: &str) -> usize {
    name.len() + 16
}

/// A hash or B-tree entry's share of its table, growth and spare room
/// included: a table holds at most about half again as many slots as it
/// has entries once grown, and a B-tree node can be little over half full.
const TABLE_SLOTS: usize = 3;

/// What one shard keeps for an index beside its engine while the engine is
/// open: the index's lock and its entry in the shard's map of resident
/// indexes, each with a copy of the name.
pub(super) fn resident_entry_bytes(name: &str) -> u64 {
    let fixed = size_of::<index_lock::IndexLock>()
        + 2 * size_of::<usize>()
        + TABLE_SLOTS * (size_of::<(String, VectorEntry)>() + 1);
    (fixed + 2 * named(name)) as u64
}

/// What one shard keeps for an index it holds, resident or not: its
/// entries in the identity catalogue and in the provenance, each with a
/// copy of the name.
pub(super) fn catalogue_entry_bytes(name: &str) -> u64 {
    let fixed = TABLE_SLOTS * (size_of::<(String, Cataloged)>() + 1)
        + TABLE_SLOTS * size_of::<provenance::Entry>();
    (fixed + 2 * named(name)) as u64
}

/// What the read-only reopen of the disk index `name` at `vdir` holds at
/// most: its engine at its files' bound, and the entry the shard keeps for
/// the engine. Promised before the open, so the open is admitted rather
/// than accounted for once loaded. `recorded`: the tier the registry
/// records for the index, which its open takes; without one, the bound
/// from its files alone.
pub(super) fn reopened_engine_bytes(
    name: &str,
    vdir: &Path,
    recorded: Option<QuantKind>,
) -> std::io::Result<u64> {
    let engine = match recorded {
        Some(tier) => skeg_vector::open_heap_bound_for(vdir, tier)?,
        None => skeg_vector::open_heap_bound(vdir)?,
    };
    Ok(engine
        .saturating_add(skeg_vector::index_fixed_heap_bytes() as u64)
        .saturating_add(resident_entry_bytes(name)))
}

/// [`reopened_engine_bytes`] and the index's catalogue entry: what a reopen
/// of the shard is admitted for, per disk index found under it.
pub(crate) fn admitted_index_bytes(
    name: &str,
    vdir: &Path,
    recorded: Option<QuantKind>,
) -> std::io::Result<u64> {
    Ok(reopened_engine_bytes(name, vdir, recorded)?.saturating_add(catalogue_entry_bytes(name)))
}

/// The tier each index of the shard at `dir` records in its registry, by
/// name: the one its reopen takes. An index with none recorded, or one this
/// build cannot open, is absent.
///
/// # Errors
///
/// The registry does not read, as a reopen of the shard refuses it.
pub(crate) fn recorded_tiers(
    dir: &Path,
) -> std::io::Result<std::collections::BTreeMap<String, QuantKind>> {
    Ok(registry::read_registry(dir)?
        .into_iter()
        .filter_map(|e| Some((e.name, QuantKind::from_wire(e.kind?)?)))
        .collect())
}

/// Both of what one shard keeps for an index beside its engine.
#[cfg(test)]
pub(super) fn catalog_entry_bytes(name: &str) -> u64 {
    resident_entry_bytes(name) + catalogue_entry_bytes(name)
}

/// What a shard's create allocates for a while beside the index it makes:
/// its provenance copied to be published, and its registry read back,
/// rebuilt and written out - each a copy of every entry the shard names,
/// the new one included, with the paths it tests along the way.
pub(super) fn create_ledgers_bytes(dir: &Path, catalogue: &IdentityCatalogue, name: &str) -> u64 {
    // Per entry: the registry's line read and written, its parsed entry, its
    // slot in the rebuilt map and in the list written, and the provenance
    // entry copied; the name in each, and the directory tested for it.
    let entry = 2 * 64
        + 2 * size_of::<registry::RegistryEntry>()
        + TABLE_SLOTS * (size_of::<String>() + size_of::<(usize, u8, IndexGeneration)>())
        + 2 * size_of::<(&str, usize, u8, IndexGeneration)>()
        + TABLE_SLOTS * size_of::<provenance::Entry>();
    let path = dir.as_os_str().len() + 32;
    let per = |n: &str| (entry + 7 * named(n) + 2 * (path + named(n))) as u64;
    catalogue.keys().map(|n| per(n)).sum::<u64>() + per(name) + 4 * path as u64
}

/// What one shard reports about one resident index, read off the
/// [`IndexLock`]'s mirror without taking the lock.
#[derive(Debug, Clone)]
pub(crate) struct ShardIndexStats {
    name: String,
    resident_bytes: usize,
    bytes_ram: u64,
    bytes_mapped: u64,
    query_cache_bytes: u64,
    query_cache_budget: u64,
    last_access_ms: u64,
    vectors: usize,
    evictable: bool,
    /// A request held a reference or guard when the row was read. The mirror
    /// remains available without waiting, the RAM is held and counted, and
    /// the index is not evictable this tick.
    busy: bool,
}

/// Query-time search list size for a disk Vamana index.
pub(crate) const VAMANA_L_SEARCH: usize = 100;

/// A VINDEX is backed either by an in-RAM `FlatIndex` or by an on-disk
/// Vamana graph (`DiskVamanaIndex`) - f32 vectors on disk, graph + int8
/// tier in RAM. The choice is made at `VINDEX CREATE`.
// Both variants boxed: DiskVamanaIndex and FlatIndex are each hundreds of bytes,
// so an unboxed variant would size every VectorBackend to the larger one (clippy
// large_enum_variant). One heap indirection per vindex, off the hot path.
/// What a `Vset` decided under the write lock, before anything was staged.
///
/// Carried out of the lock rather than re-read afterwards: the values below
/// describe the write's own decisions, and re-reading them would be reading a
/// state a concurrent write could have moved - which is exactly the class of
/// bug the row stripe and the version exist to close.
struct Admitted {
    /// The version this write publishes the row at. Its blob key is built
    /// from it, so a copy at any other version has its own.
    version: u64,
    /// The version this shard held for the row before, when it held one at
    /// all. `None` for a row arriving here for the first time, which is also
    /// the answer to "is there a previous blob to carry forward or reclaim".
    previous: Option<u64>,
    /// Whether a quota slot was actually reserved, so a later failure gives
    /// back exactly what was taken and nothing else.
    charged: bool,
    /// The incarnation of the index, for the blob key.
    generation: IndexGeneration,
}

/// Write a payload blob to the key of the version it belongs to. `Ok(true)`
/// once the blob is there.
///
/// Split out because both the supplied-payload and the carry-forward paths
/// write to the same place under the same failpoint, and a second copy of that
/// is a second place for the key to be built differently.
///
/// `disk_limit` is the tenant's `max_disk_bytes`, the same limit a KV `SET`
/// enforces (`docs/adr-payload-transaction.md`, "Disk quota covers the
/// blob"). A blob key carries the same 16-byte tenant prefix a KV key does,
/// so it is charged against - and can be refused against - the identical
/// counter, by the identical check inside `VLog::set_scoped`. `None` (no
/// backend, or the caller is an internal relocation - see the call sites)
/// skips enforcement, matching every other admission check on this path.
/// Why staging a payload blob failed. The disk quota gets its own arm
/// because it is not a storage fault - it is an admission refusal, classified
/// the same way a KV `SET`'s is (see [`disk_quota_refused`]), and travelling
/// it as a plain string is the exact shape `admission.rs` exists to delete.
enum StagePayloadError {
    /// `needed` is the blob's own length - not the padded on-disk record its
    /// key and durability framing would add, which this call site does not
    /// have in hand, but the number a caller can already reason about.
    DiskQuota {
        needed: u64,
    },
    Other(skeg_core::Error),
}

/// Write a payload blob to the key of the version it belongs to. `Ok(true)`
/// once the blob is there.
///
/// Split out because both the supplied-payload and the carry-forward paths
/// write to the same place under the same failpoint, and a second copy of that
/// is a second place for the key to be built differently.
///
/// `disk_limit` is the tenant's `max_disk_bytes`, the same limit a KV `SET`
/// enforces (`docs/adr-payload-transaction.md`, "Disk quota covers the
/// blob"). A blob key carries the same 16-byte tenant prefix a KV key does,
/// so it is charged against - and can be refused against - the identical
/// counter, by the identical check inside `VLog::set_scoped`. `None` (no
/// backend, or the caller is an internal relocation - see the call sites)
/// skips enforcement, matching every other admission check on this path.
async fn stage_payload_blob(
    vlog: &VLog,
    scope: BlobScope<'_>,
    id: u64,
    version: u64,
    blob: &[u8],
    disk_limit: Option<u64>,
) -> Result<bool, StagePayloadError> {
    crate::fp_at!(
        crate::failpoint::WriteFailpoint::PayloadPrepare,
        scope.name,
        Err(StagePayloadError::Other(skeg_core::Error::Io(
            std::io::Error::other("failpoint: payload staging refused")
        )))
    );
    vlog.tenant(scope.tenant)
        .with_disk_limit(disk_limit)
        .set(&scope.key(id, version), blob, PAYLOAD_DURABILITY)
        .await
        .map(|()| {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::PayloadBlobsStaged);
            #[cfg(test)]
            maintenance::note(scope.name, "blob", Some((id, version)));
            true
        })
        .map_err(|e| match e {
            skeg_core::Error::DiskQuota => StagePayloadError::DiskQuota {
                needed: blob.len() as u64,
            },
            other => StagePayloadError::Other(other),
        })
}

/// The governor's refusal a store's write comes back with when its value log
/// was refused the memory of a new segment.
pub(crate) fn memory_refused(e: &skeg_core::Error) -> Option<crate::memory::MemoryRejected> {
    match e {
        skeg_core::Error::Io(io) if io.kind() == std::io::ErrorKind::OutOfMemory => io
            .get_ref()?
            .downcast_ref::<crate::memory::MemoryRejected>()
            .copied(),
        _ => None,
    }
}

/// One place a `skeg_core::Error::DiskQuota` becomes the typed refusal both
/// the KV `SET`/`APPEND` path and the payload blob path answer with
/// (one place, not a second classification duplicated at the
/// KV call site). `limit` is `None` only when the caller had no limit to
/// enforce, which cannot itself produce `DiskQuota` - the `unwrap_or(0)` is
/// defensive, not reachable in practice.
fn disk_quota_refused(tenant: u128, limit: Option<u64>, needed: u64) -> ShardResp {
    ShardResp::Refused(ShardError::Admission(
        crate::admission::AdmissionError::DiskQuota {
            tenant,
            limit: limit.unwrap_or(0),
            needed,
        },
    ))
}

enum VectorBackend {
    Flat(Box<FlatIndex>),
    Disk(Box<DiskVamanaIndex>),
}

/// A backend search's answer: the hits and, on disk, the engine's probes.
type BackendHits = std::io::Result<(Vec<(u64, f32)>, Option<skeg_vector::SearchStats>)>;

impl VectorBackend {
    fn dim(&self) -> usize {
        match self {
            Self::Flat(i) => i.dim(),
            Self::Disk(i) => i.dim(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Flat(i) => i.len(),
            Self::Disk(i) => i.len(),
        }
    }

    /// RAM footprint of this vindex in bytes. Used to refresh the
    /// `VindexSizeBytes` gauge from STATS. Cheap (arithmetic / a sum
    /// over resident structures), safe to poll.
    ///
    /// Flat indexes carry the full f32 row buffer in RAM. Disk indexes
    /// keep graph + quantized tier + delta resident; the full f32
    /// vectors live on disk and are paged in by the OS, so they are not
    /// counted here. The disk number is the index's own deterministic
    /// `resident_bytes()` (tier-accurate: int8 vs tq1/tq2/tq4), not a
    /// process RSS sample.
    fn approx_ram_bytes(&self) -> u64 {
        match self {
            // The index's OWN number, not live rows times dim. A flat index
            // never gives a row back: a deleted row keeps its f32, and the
            // versions of ids it was told to delete and never held are held
            // too. Multiplying the LIVE count by `dim` reported none of that,
            // so a workload of deletes grew the process while `SKEG.STATS`,
            // the tiering controller and memory admission all read a number
            // that was going down.
            Self::Flat(i) => i.resident_bytes() as u64,
            Self::Disk(i) => i.resident_bytes() as u64,
        }
    }

    /// [`approx_ram_bytes`](Self::approx_ram_bytes), split truthfully by
    /// where the bytes live instead of folded into one number. Unlike
    /// `approx_ram_bytes` - used for admission, unchanged by this task - this
    /// is for REPORTING: `VINDEX.INFO`, the tiering controller and metrics.
    fn memory_breakdown(&self) -> skeg_vector::IndexMemory {
        match self {
            Self::Flat(i) => i.memory_breakdown(),
            Self::Disk(i) => i.memory_breakdown(),
        }
    }

    /// Wire backend byte: 0 = flat, 1 = disk Vamana.
    fn backend_byte(&self) -> u8 {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(_) => 1,
        }
    }

    /// Insert a vector. A disk backend APPENDS it to the delta (cheap: buffer +
    /// WAL, no graph work) and rebuilds the graph on a GEOMETRIC schedule - once
    /// the un-built delta matches the built size (a doubling). That is O(log N)
    /// bulk builds over a load = O(N) total build work, and every build is a
    /// clean two-pass Vamana graph.
    ///
    /// We do NOT insert incrementally into the graph: that produced a graph that
    /// stays connected but is poorly NAVIGABLE by the greedy walk (back-edge
    /// re-pruning erodes the long-range edges), so plain recall@10 fell to ~0.31
    /// vs 1.00 for a bulk build at 100k. Bulk-building beats incremental on both
    /// recall and bulk-load speed; incremental insert is kept for an explicit
    /// streaming path only.
    ///
    /// `version` says WHICH copy of the row this is. A write older than the
    /// copy the backend already holds is dropped by the backend itself, which
    /// is what stops a relocation republishing a value a user write replaced.
    ///
    /// `payload_ref` says what this copy's payload blob is, and the record
    /// that carries it is the commit point of the pair. A FLAT index has no
    /// WAL and therefore nothing to record it in, which is the whole of what
    /// "flat is ephemeral by design" costs here: an in-RAM index recovers
    /// nothing, so there is no recovery to describe.
    fn insert(
        &mut self,
        id: u64,
        vector: &[f32],
        version: VectorVersion,
        payload_ref: PayloadRef,
    ) -> std::io::Result<()> {
        match self {
            Self::Flat(i) => {
                // `FlatIndex::insert` panics on a dim mismatch and its
                // signature is shared with callers that rely on that. Check
                // here so a bad dimension from one client cannot take down a
                // shard thread that is serving every other vindex.
                if i.dim() != vector.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("vector has {} dims, index has {}", vector.len(), i.dim()),
                    ));
                }
                let _ = payload_ref;
                i.insert_versioned(id, vector, version);
                Ok(())
            }
            Self::Disk(i) => {
                // Append only. The geometric fold (delta >= built size) runs
                // OFF-THREAD in the background maintenance loop (with the cheap
                // consolidate_begin), so ingest never blocks the shard on a fold.
                i.insert_with_payload(id, vector, version, payload_ref)
            }
        }
    }

    fn delete(&mut self, id: u64, version: VectorVersion) -> std::io::Result<bool> {
        match self {
            Self::Flat(i) => Ok(i.delete_versioned(id, version)),
            Self::Disk(i) => i.delete_versioned(id, version),
        }
    }

    /// The newest version this shard holds for `id`, live or tombstoned.
    fn version_of(&self, id: u64) -> VectorVersion {
        match self {
            Self::Flat(i) => i.version_of(id),
            Self::Disk(i) => i.version_of(id),
        }
    }

    /// Every live id with the version of the copy this shard holds. What an
    /// owner-map rebuild needs: the ids say which shards hold a row, the
    /// versions say which of them holds the one to serve.
    fn live_ids_with_versions(&self) -> Vec<(u64, VectorVersion)> {
        match self {
            Self::Flat(i) => i.live_ids_with_versions(),
            Self::Disk(i) => i.live_ids_with_versions(),
        }
    }

    /// A window of the live rows' walk; see [`skeg_vector::DiskVamanaIndex::live_window`].
    fn live_window(
        &self,
        from: usize,
        max: usize,
        out: &mut Vec<(usize, u64, VectorVersion)>,
    ) -> skeg_vector::LiveWindow {
        match self {
            Self::Flat(i) => i.live_window(from, max, out),
            Self::Disk(i) => i.live_window(from, max, out),
        }
    }

    /// Whether the maintenance ladder still owes this index work; a flat
    /// index has no ladder and nothing to fold.
    fn has_unfolded_state(&self) -> bool {
        match self {
            Self::Flat(_) => false,
            Self::Disk(i) => i.has_unfolded_state(),
        }
    }

    /// A bounded sample of live ids; see the disk index's method for the
    /// contract on what is visited.
    fn sample_live_ids_with_versions(&self, limit: usize) -> skeg_vector::LiveSample {
        match self {
            Self::Flat(i) => i.sample_live_ids_with_versions(limit),
            Self::Disk(i) => i.sample_live_ids_with_versions(limit),
        }
    }

    /// The highest version this shard has recorded for the index, tombstones
    /// included. Separate from the live ids because a DELETED row can be the
    /// high-water mark and is in no list of live ones.
    fn max_version(&self) -> VectorVersion {
        match self {
            Self::Flat(i) => i.max_version(),
            Self::Disk(i) => i.max_version(),
        }
    }

    /// True if `id` is currently stored (live). Cheap, in-memory; lets the
    /// quota tell a new insert from an overwrite.
    fn contains(&self, id: u64) -> bool {
        match self {
            Self::Flat(i) => i.contains(id),
            Self::Disk(i) => i.contains(id),
        }
    }

    fn get(&self, id: u64) -> std::io::Result<Option<Vec<f32>>> {
        match self {
            Self::Flat(i) => Ok(i.get(id)),
            Self::Disk(i) => i.get(id),
        }
    }

    /// The smallest `want` live ids greater than `after`, ascending.
    ///
    /// What a paged walk over the population needs, and bounded by what it
    /// asked for rather than by how many rows there are: a bounded heap keeps
    /// the candidates, so nothing sorts the whole set to return a page of it.
    ///
    /// The enumeration behind it is still linear - the backend hands back
    /// every live id - and only the RESULT is bounded. Making that streaming
    /// too is a change to the vector engine, recorded and not taken here.
    fn live_ids_after(&self, after: Option<u64>, want: usize) -> Vec<u64> {
        if want == 0 {
            return Vec::new();
        }
        // Do not reserve `want`: callers may use a saturating bound, while
        // the live population is the only number of ids this heap can ever
        // hold. In particular, `usize::MAX + 1` would defeat that saturation
        // before the first id was examined.
        let mut best: std::collections::BinaryHeap<u64> = std::collections::BinaryHeap::new();
        for id in self.live_ids() {
            if after.is_some_and(|a| id <= a) {
                continue;
            }
            if best.len() < want {
                best.push(id);
            } else if let Some(mut worst) = best.peek_mut()
                && id < *worst
            {
                *worst = id;
            }
        }
        let mut page = best.into_vec();
        page.sort_unstable();
        page
    }

    /// Every live vector id. Used to reclaim per-id payload blobs on
    /// `VINDEX.DROP`, where the blobs live in the KV vLog under a reserved key.
    fn live_ids(&self) -> Vec<u64> {
        match self {
            Self::Flat(i) => i.live_ids(),
            Self::Disk(i) => i.live_ids(),
        }
    }

    /// Fold a disk index's streaming delta into the graph (one full rebuild),
    /// leaving it in its fast fully-indexed state. Flat has no delta: no-op.
    /// Consolidated base-graph size (flat: its full length). Sizes the
    /// delete-patch trigger against the tombstone count.
    fn main_len(&self) -> usize {
        match self {
            Self::Flat(i) => i.len(),
            Self::Disk(i) => i.main_len(),
        }
    }

    /// LSM run count (0 for flat). Drives the runs-merge trigger.
    fn run_count(&self) -> usize {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.run_count(),
        }
    }

    /// Total rows in flushed runs (0 for flat). Drives the consolidate trigger.
    fn run_rows(&self) -> usize {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.run_rows(),
        }
    }

    /// Rows in the LARGEST single run, not their sum: a merge can cut both
    /// the count and the sum while leaving one enormous segment behind.
    fn max_run_rows(&self) -> usize {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.max_run_rows(),
        }
    }

    /// `(physical, live, garbage)` rows in the runs.
    fn run_contents(&self) -> (usize, usize, usize) {
        match self {
            Self::Flat(_) => (0, 0, 0),
            Self::Disk(i) => i.run_contents(),
        }
    }

    /// Run debt over live rows, from the engine that owns the definition.
    fn run_debt_ratio(&self) -> f32 {
        match self {
            Self::Flat(_) => 0.0,
            Self::Disk(i) => i.run_debt_ratio(),
        }
    }

    /// Flush (L0): snapshot the delta into a run off-thread. `None` if empty /
    /// already flushing / flat.
    #[cfg(test)]
    fn flush_begin(&mut self) -> std::io::Result<Option<FlushJob>> {
        match self {
            Self::Flat(_) => Ok(None),
            Self::Disk(i) => i.flush_begin(),
        }
    }

    /// [`Self::flush_begin`] of at most `limit` rows.
    fn flush_begin_at_most(&mut self, limit: usize) -> std::io::Result<Option<FlushJob>> {
        match self {
            Self::Flat(_) => Ok(None),
            Self::Disk(i) => i.flush_begin_at_most(limit),
        }
    }

    fn flush_finish(&mut self, built: FlushBuilt) -> skeg_vector::FinishResult {
        match self {
            Self::Flat(_) => Ok(skeg_vector::FinishOutcome::Committed),
            Self::Disk(i) => i.flush_finish(built),
        }
    }

    /// IVF rebuild, off-thread: dup the base fd. `None` if flat / empty.
    fn ivf_begin(&self) -> std::io::Result<Option<IvfJob>> {
        match self {
            Self::Flat(_) => Ok(None),
            Self::Disk(i) => i.ivf_begin(0, 8),
        }
    }

    fn ivf_finish(&mut self, built: IvfBuilt) -> skeg_vector::FinishResult {
        match self {
            Self::Flat(_) => Ok(skeg_vector::FinishOutcome::Committed),
            Self::Disk(i) => i.ivf_finish(built),
        }
    }

    /// Live tombstones (0 for flat). Cheap gate for the delete-patch trigger.
    fn tombstone_count(&self) -> usize {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.tombstone_count(),
        }
    }

    /// Dead base rows, rewritten or deleted (0 for flat).
    fn base_dead_count(&self) -> usize {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.base_dead_count(),
        }
    }

    // ── Off-thread maintenance: begin (short lock) → build (off-lock, on the
    // blocking pool) → finish (short lock). Flat has no maintenance, so `begin`
    // returns `None` and the caller skips straight past. ──────────────────────

    /// L1: snapshot for a full background consolidate (fold delta + runs into a
    /// fresh base). `None` if nothing to fold or flat.
    fn consolidate_begin(&mut self) -> std::io::Result<Option<ConsolidateJob>> {
        match self {
            Self::Flat(_) => Ok(None),
            Self::Disk(i) => i.consolidate_begin(),
        }
    }

    fn consolidate_finish(&mut self, built: ConsolidateBuilt) -> skeg_vector::FinishResult {
        match self {
            Self::Flat(_) => Ok(skeg_vector::FinishOutcome::Committed),
            Self::Disk(i) => i.consolidate_finish(built),
        }
    }

    /// L2: snapshot for a runs-only merge (fold the LSM runs into one, base
    /// untouched). `None` if fewer than two runs or flat.
    fn merge_runs_begin(&mut self) -> std::io::Result<Option<RunMergeJob>> {
        match self {
            Self::Flat(_) => Ok(None),
            Self::Disk(i) => i.merge_runs_begin(),
        }
    }

    fn merge_runs_finish(&mut self, built: RunMergeBuilt) -> skeg_vector::FinishResult {
        match self {
            Self::Flat(_) => Ok(skeg_vector::FinishOutcome::Committed),
            Self::Disk(i) => i.merge_runs_finish(built),
        }
    }

    /// L3: snapshot for a delete-patch (reclaim dead base rows in place, runs
    /// untouched). `None` if there is nothing to reclaim or flat.
    fn delete_patch_begin(&mut self) -> std::io::Result<Option<DeletePatchJob>> {
        match self {
            Self::Flat(_) => Ok(None),
            Self::Disk(i) => i.delete_patch_begin(),
        }
    }

    fn delete_patch_finish(&mut self, built: DeletePatchBuilt) -> skeg_vector::FinishResult {
        match self {
            Self::Flat(_) => Ok(skeg_vector::FinishOutcome::Committed),
            Self::Disk(i) => i.delete_patch_finish(built),
        }
    }

    /// True if the disk index would benefit from (and lacks) an IVF router.
    /// The background idle-consolidate builds it off the ingest path.
    fn wants_ivf(&self) -> bool {
        match self {
            Self::Flat(_) => false,
            Self::Disk(i) => i.wants_ivf(),
        }
    }

    /// See [`DiskVamanaIndex::edges_outdated`].
    fn edges_outdated(&self) -> bool {
        match self {
            Self::Flat(_) => false,
            Self::Disk(i) => i.edges_outdated(),
        }
    }

    /// Un-consolidated streaming inserts (the in-RAM delta that a bulk load
    /// leaves behind). 0 for flat. Drives the idle-consolidate trigger.
    fn delta_len(&self) -> usize {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.delta_len(),
        }
    }

    /// Recoverable mutation records since the last WAL rewrite. Unlike delta
    /// cardinality, this grows under repeated updates to a bounded id set.
    fn wal_records(&self) -> usize {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.wal_records(),
        }
    }

    /// The WAL rewritten to what a reopen needs; `None` while a job of this
    /// index holds records it may still need, or for flat (no WAL).
    fn compact_wal_when_idle(&mut self) -> Option<skeg_vector::FinishResult> {
        match self {
            Self::Flat(_) => None,
            Self::Disk(i) => i.compact_wal_when_idle(),
        }
    }

    /// When the index last changed logically; equal across two readings =
    /// no write in between on the same object. A flat index has no
    /// maintenance to be quiet for.
    fn write_stamp(&self) -> u64 {
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.write_stamp(),
        }
    }

    fn records_versions(&self) -> bool {
        match self {
            Self::Flat(_) => true,
            Self::Disk(i) => i.records_versions(),
        }
    }

    /// Heap this index holds: for the disk backend the delta plus any flush
    /// staging, which a flush gives back; for the flat backend everything,
    /// which nothing gives back.
    fn resident_bytes(&self) -> u64 {
        match self {
            // A flat index is ALL of it: it keeps every vector in RAM and
            // nothing flushes it, so it is the case admission most needs to
            // cover rather than the one it can skip. Reporting zero here
            // exempted the only backend that never gives anything back - and
            // did not even exempt it kindly, since a cost that never grows
            // rounds every insert up to one whole chunk.
            Self::Flat(i) => i.resident_bytes() as u64,
            Self::Disk(i) => i.resident_bytes() as u64,
        }
    }

    /// Heap job `label` reserves, its way to read rows chosen first: from
    /// their files where `keeps_cached` says that this heap leaves them room
    /// in the file cache, and from codes of them, counted then, where not.
    fn plan_maintenance(&mut self, label: &str, keeps_cached: impl Fn(u64, u64) -> bool) -> u64 {
        if let (Self::Disk(i), "consolidate") = (&mut *self, label) {
            i.set_rows_stay_cached(true);
            let files = i.consolidate_read_bytes();
            let heap = self.maintenance_working_set_bytes(label);
            if files == 0 || keeps_cached(heap, files) {
                return heap;
            }
            if let Self::Disk(i) = self {
                i.set_rows_stay_cached(false);
            }
        }
        self.maintenance_working_set_bytes(label)
    }

    /// Additional heap a maintenance operation can hold at its peak,
    /// including the snapshot allocated by its `begin` phase.
    fn maintenance_working_set_bytes(&self, label: &str) -> u64 {
        if label == "converted-flush" {
            return match self {
                Self::Flat(_) => 0,
                // A converted write waits while the conversion's flush works
                // on its index, and a row also while the delta holds a
                // flush's rows; at most `WRITES_IN_FLIGHT` are past those
                // checks. At the begin the delta holds at most a flush's rows
                // and those writes, with a dropped job's rows (at most a
                // flush's) given back; the begin takes a flush's. At the
                // finish: what it left and the writes past the check.
                Self::Disk(i) => i.flush_working_set_bytes(
                    CONVERSION_FLUSH_ROWS,
                    CONVERSION_FLUSH_ROWS + 2 * crate::convert::WRITES_IN_FLIGHT,
                    crate::convert::WRITES_IN_FLIGHT,
                ),
            };
        }
        if let Some((_, rows)) = PART_FLUSHES.iter().find(|(part, _)| *part == label) {
            return match self {
                Self::Flat(_) => 0,
                // The margin, 2 KiB a row, is for what is written while the
                // part is built.
                Self::Disk(i) => i
                    .flush_working_set_bytes(*rows, i.delta_len(), 0)
                    .saturating_add((*rows as u64) << 11),
            };
        }
        let kind = match label {
            "flush" => MaintenanceKind::Flush,
            "runs-merge" => MaintenanceKind::RunsMerge,
            "delete-patch" => MaintenanceKind::DeletePatch,
            "consolidate" => MaintenanceKind::Consolidate,
            "ivf" => MaintenanceKind::Ivf,
            other => panic!("maintenance label has no byte estimator: {other}"),
        };
        match self {
            Self::Flat(_) => 0,
            Self::Disk(i) => i.maintenance_working_set_bytes(kind),
        }
    }

    /// Synchronise the only mutable file owned by a persistent vector index.
    /// Immutable segment files are synced before their membership marker is
    /// published; flat indexes have no durable state.
    fn sync_wal(&self) -> std::io::Result<()> {
        match self {
            Self::Flat(_) => Ok(()),
            Self::Disk(i) => i.sync_wal(),
        }
    }

    /// Give the delta log's page cache back to the system: see
    /// [`DiskVamanaIndex::release_log_cache`].
    fn release_log_cache(&self) -> std::io::Result<()> {
        match self {
            Self::Flat(_) => Ok(()),
            Self::Disk(i) => i.release_log_cache(),
        }
    }

    /// Top-`k` for a payload filter whose matching id set is `s` (SORTED, from
    /// `Filter::evaluate`, already per-shard). Flat is brute-force. On disk, the
    /// hybrid planner ([`search_filtered_hybrid`]): a tiny filter is an exact
    /// quantized scan of `s`; a larger one is IVF-routed to the query-nearest
    /// matching cells (sub-linear, scales to 1M/10M), then f32-reranked. Both
    /// bound the disk reads to `k*8`, unlike a raw scan that goes O(|s|).
    fn filtered_search(&self, query: &[f32], k: usize, _l_search: u32, s: &[u64]) -> BackendHits {
        const RERANK: usize = 8;
        let k = k.min(MAX_VSEARCH_K);
        let rerank = (k * RERANK).max(64);
        match self {
            Self::Flat(i) => {
                if i.dim() != query.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("query has {} dims, index has {}", query.len(), i.dim()),
                    ));
                }
                Ok(i.score_ids_stats(query, s, k))
            }
            Self::Disk(i) => i.search_filtered_hybrid_stats(query, s, k, rerank),
        }
    }

    /// The `(k, l_search)` a search runs with: the wire fields clamped to
    /// what one request may ask for. `k` and `l_search` are
    /// attacker-controlled; on the Disk backend `l_search` becomes the beam
    /// width, sized straight into a `SmallVec::with_capacity`, so an
    /// unclamped `u32::MAX` requests tens of GiB and (panic=abort) takes
    /// down the whole server on one packet.
    fn clamp_search(k: usize, l_search: u32) -> (usize, u32) {
        (k.min(MAX_VSEARCH_K), l_search.min(MAX_VSEARCH_L_SEARCH))
    }

    fn search(
        &mut self,
        query: &[f32],
        k: usize,
        l_search: u32,
        exclude: Option<skeg_vector::Exclude<'_>>,
    ) -> BackendHits {
        let (k, l_search) = Self::clamp_search(k, l_search);
        match self {
            // Flat is brute-force: no search-list, l_search does not apply.
            Self::Flat(i) => {
                if i.dim() != query.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("query has {} dims, index has {}", query.len(), i.dim()),
                    ));
                }
                Ok(i.search_stats_excluding(query, k, exclude))
            }
            Self::Disk(i) => i.search_with_l_stats_excluding(query, k, l_search as usize, exclude),
        }
    }
}

/// Bounded inbox capacity per shard. A full inbox makes `send` await, which
/// propagates backpressure up to the connection handler (it stops reading new
/// frames) instead of letting queues grow without bound (OOM-safety, not
/// latency).
const SHARD_INBOX_CAPACITY: usize = 4096;

/// What one shard's inbox can hold for `in_flight` requests queued at once.
/// The channel keeps requests in blocks of 32 slots, and a block it has
/// filled stays allocated for reuse after its requests are gone, so this is
/// the shard's to hold for the run, not any one request's.
// 32 slots is tokio's block today, and its few words of header
// stay inside the two spare blocks up to the inbox's capacity; the inbox
// test at that capacity fails if the layout grows.
pub(crate) fn inbox_bytes(in_flight: usize) -> Option<u64> {
    const SLOTS: usize = 32;
    let block = SLOTS.checked_mul(std::mem::size_of::<ShardMsg>())?;
    let blocks = in_flight
        .min(SHARD_INBOX_CAPACITY)
        .div_ceil(SLOTS)
        .checked_add(2)?;
    u64::try_from(blocks.checked_mul(block)?).ok()
}

/// Maximum requests a shard processes concurrently. The inbox bounds the
/// *queue*; this bounds the *in-flight* request tasks. When both are full,
/// `send` blocks and backpressure reaches the client.
const MAX_INFLIGHT_PER_SHARD: usize = 1024;

/// Deletes kept in flight during a tenant erasure. High enough that the group
/// committer batches them into shared flushes instead of one flush per key; no
/// higher than the concurrency the write path already handles from ordinary
/// clients (`MAX_INFLIGHT_PER_SHARD`), so segment rotation stays inside a
/// regime it is already exercised at.
const ERASE_CONCURRENCY: usize = 256;

/// Payload blob reads in flight while rebuilding one vindex's payload index.
///
/// Modest on purpose: every shard rebuilds at once, so the device already sees
/// one stream per shard and this multiplies that. Past the point where the
/// queue is full, more requests only add latency to each.
const PAYLOAD_READ_CONCURRENCY: usize = 32;

/// Route a key to a shard index.
#[must_use]
pub fn shard_for(key: &[u8], n_shards: usize) -> usize {
    debug_assert!(n_shards >= 1);
    #[allow(clippy::cast_possible_truncation)]
    let idx = (xxh3_64(key) % n_shards as u64) as usize;
    idx
}

/// [`shard_for`] of the key `parts` make, the key never made.
#[must_use]
pub(crate) fn shard_for_parts<'a>(
    parts: impl IntoIterator<Item = &'a [u8]>,
    n_shards: usize,
) -> usize {
    debug_assert!(n_shards >= 1);
    let mut hash = xxhash_rust::xxh3::Xxh3::new();
    for p in parts {
        hash.update(p);
    }
    #[allow(clippy::cast_possible_truncation)]
    let idx = (hash.digest() % n_shards as u64) as usize;
    idx
}

/// Reject a vindex name that would escape the data dir. The name flows into
/// `dir.join(format!("vindex-{name}"))` for create / `File::create` /
/// `remove_dir_all`. The RESP3 layer already applies a strict charset, but the
/// native binary protocol does not - this is the choke point both protocols
/// cross, so it must hold on its own. Permits `:` for the `{tenant}::{name}`
/// scope prefix the RESP3 layer prepends; rejects anything that could traverse.
/// The length is the scoped name's: every file a name becomes must fit
/// [`MAX_VINDEX_NAME`].
pub(crate) fn validate_vindex_name(name: &str) -> Result<(), ShardError> {
    if vindex_name_held(name) {
        Ok(())
    } else {
        Err(ShardError::Storage(format!(
            "vindex name: 1-{MAX_VINDEX_NAME}{VINDEX_NAME_RULE}"
        )))
    }
}

/// [`validate_vindex_name`]'s rule, without allocating its error.
/// Whether the disk backend builds an index of wire kind `kind`: the
/// create's own rule ([`code_policy::select_create_kind`]).
pub(crate) fn disk_builds_kind(kind: u8) -> bool {
    skeg_vector::QuantKind::from_wire(kind)
        .is_some_and(|k| code_policy::select_create_kind(k, true).is_some())
}

pub(crate) fn vindex_name_held(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_VINDEX_NAME
        && name != "."
        && name != ".."
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

/// What [`vindex_name_held`] admits after `1-{MAX_VINDEX_NAME}`, as its
/// refusals say it.
pub(crate) const VINDEX_NAME_RULE: &str =
    " bytes with its tenant scope, [A-Za-z0-9._:-] only, no '..'";

/// The longest scoped vindex name. The longest file a name becomes is the
/// router's temporary sidecar, `router-<name>.bin.tmp` (15 bytes around the
/// name), and a file name is at most 255 bytes. Every other one is shorter:
/// `vindex-<name>` (7), `router-<name>.bin` (11); the files inside an index's
/// directory have fixed names.
pub(crate) const MAX_VINDEX_NAME: usize = 255 - "router-.bin.tmp".len();

/// The separator that carries the tenant scope inside a vindex map key: a key
/// is either a bare name (tenant 0) or `<32 hex>::<name>`. Written by
/// [`scope_key`], read back by [`unscope_key`].
pub(crate) const SCOPE_SEP: &str = "::";

/// Refuse the scope separator in a RAW, client-supplied vindex name.
///
/// A tenant is not something a client gets to spell. `unscope_key` derives the
/// owner of an index FROM its map key, and `EraseTenant`, the payload warm-up,
/// the blob sweeps and `IndexStat` all act on what it says. That is sound only
/// while the `<32 hex>::` prefix can only have been put there by the server -
/// and it could not be: `scope_key(0, name)` returns the raw name unchanged,
/// and the native protocol always calls with tenant 0 and the client's own
/// name. A client could therefore create `<32 hex of B>::x`, which every one
/// of those sites then attributed to tenant B.
///
/// So the separator is refused at the create door, on every entry path. That
/// is the whole guarantee: no key with a scope prefix exists unless the server
/// wrote the prefix itself, from an authenticated tenant id.
pub(crate) fn reject_scope_separator(name: &str) -> Result<(), ShardError> {
    if name.contains(SCOPE_SEP) {
        return Err(ShardError::Storage(format!(
            "vindex name must not contain '{SCOPE_SEP}' (reserved for tenant scoping)"
        )));
    }
    Ok(())
}

/// Error returned by `ShardSet` operations.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ShardError {
    #[error("shard unavailable")]
    Unavailable,
    #[error("vsearch queue is full")]
    Busy,
    /// A whole-row read (`VGET ... WITHPAYLOAD`) found the row changed after
    /// each of its attempts: retryable, like `Busy`, with its own reason.
    #[error("the row changed during each of {attempts} reads; retry")]
    RowKeptChanging { attempts: u32 },
    #[error("storage error: {0}")]
    Storage(String),
    /// A store a conversion writes had no memory for the flush its delta
    /// waits on: the write waiting for it is refused, nothing of it applied.
    #[error("the flush of a converted index was refused: {0}")]
    ConvertedFlush(crate::memory::MemoryRejected),
    /// The request was REFUSED before any of it happened, and the refusal
    /// carries its own classification.
    ///
    /// Typed rather than rendered. As a `Storage` string with a code word
    /// written into the front of it, the RESP3 handler would have to match
    /// on a prefix and the native handler would have nothing to match on at
    /// all.
    #[error("{0}")]
    Admission(#[from] crate::admission::AdmissionError),
    /// The request itself is wrong for this index - a vector of the wrong
    /// dimension - and no amount of room would change that.
    ///
    /// Not admission: nothing was refused for want of capacity. It has its
    /// own variant because it is the one refusal on this path that both wires
    /// must call permanent whatever the classification does, which is what
    /// makes it the control row of the parity table.
    #[error("{0}")]
    InvalidRequest(String),
    /// A create named an index that already exists. Typed, so the one
    /// caller that has something to do about it, `IFNOTEXISTS`, matches on
    /// the variant and not on the words of a message.
    #[error("vindex '{0}' already exists")]
    AlreadyExists(String),
    /// The index a request named does not exist for its tenant. Data only:
    /// `index` is the SCOPED name the shard works with, and each wire
    /// composes its own sentence, with the public name and the remedy that
    /// wire can run (the Display carried a
    /// RESP command the native wire does not have, and the scoped name).
    #[error("vindex '{index}' not found")]
    NotFound { index: String },
    /// A vector or query of the wrong dimension for its index: expected and
    /// received; the remedy is the wire's to add.
    #[error("vector dim mismatch: index '{index}' expects {expected}, got {got}")]
    DimMismatch {
        index: String,
        expected: usize,
        got: usize,
    },
    /// An index a shard's registry names whose files will not open: the
    /// server's fault, said as such, never "not found". Data only: the
    /// diagnosis (paths, I/O errors) is logged where it happened and does
    /// not travel to the client; `index` is the scoped name and each wire
    /// renders the public one .
    #[error("vindex '{index}' is registered but cannot be opened")]
    IndexUnreadable { index: String },
    /// Whether a shard has the index cannot be determined: its registry
    /// cannot be read. Not "registered", not "absent": unknown.
    #[error("whether vindex '{index}' exists cannot be determined")]
    IndexStateUnknown { index: String },
    /// Some shards hold the index and some do not: a partial index is the
    /// server's inconsistent state, not a client's mistake, and is never
    /// served as a whole one nor reported as missing: a healthy shard plus
    /// an absent one is this, not "not found".
    #[error("vindex '{index}' is held by {held} of {of} shards")]
    IndexIncomplete {
        index: String,
        held: usize,
        of: usize,
    },
    /// The shards that hold the index refused one request differently, or
    /// some served it and some refused it for the client's reasons: they
    /// disagree about the index, which is the server's state to explain,
    /// not the client's mistake to fix.
    #[error("the shards disagree about vindex '{index}'")]
    ShardsDisagree { index: String },
    /// The shards hold copies of different incarnations or configurations
    /// under one name: not one index, and never served as one.
    #[error("the shards hold different incarnations or configurations of vindex '{index}'")]
    IndexInconsistent { index: String },
    /// The index was recorded before generations existed and is held by
    /// more than one shard: its copies carry no incarnation to compare, so
    /// nothing certifies them as one index, and they are not merged as
    /// one - searching every copy would avoid an omission, not prove the
    /// copies belong together . The remedy is
    /// in the message because the native wire carries only this text.
    /// `convertible`: every copy is in the layout 0.7 wrote.
    #[error(
        "vindex '{index}' predates index generations: its copies cannot be certified as one index; {}",
        if *convertible { crate::shard::convert_remedy!() } else { crate::shard::legacy_remedy!() }
    )]
    IndexPredatesGenerations { index: String, convertible: bool },
    /// The copy was written by an older server: registered before index
    /// generations, or with a delta log that records no row versions. A
    /// write to it could be lost on replay, so it takes none, maintenance
    /// included. `form` says which, and so the remedy.
    #[error("vindex '{index}' {} and takes no writes; {}", form.what(), form.remedy())]
    IndexNeedsConversion { index: String, form: LegacyForm },
}

impl ShardError {
    /// The order in which a fan-out reports the errors it saw, whatever
    /// order the shards answered in: a server-side fault first, then a
    /// refusal the client may retry, then a mistake in the request. A
    /// reporting priority, not a promise: an `Admission` is retryable only
    /// when its own [`retryability`](crate::admission::AdmissionError::retryability)
    /// says so. The order is over the whole fan-out, not the first answer
    /// by shard: a shard that never had the index must not hide a shard
    /// whose copy is corrupt behind "not found".
    fn reporting_priority(&self) -> u8 {
        match self {
            Self::Unavailable
            | Self::Storage(_)
            | Self::IndexUnreadable { .. }
            | Self::IndexStateUnknown { .. }
            | Self::IndexIncomplete { .. }
            | Self::ShardsDisagree { .. }
            | Self::IndexInconsistent { .. }
            | Self::IndexPredatesGenerations { .. }
            | Self::IndexNeedsConversion { .. } => 2,
            Self::Busy | Self::RowKeptChanging { .. } | Self::ConvertedFlush(_) => 1,
            Self::Admission(a) => match a.retryability() {
                crate::admission::Retryability::Retryable => 1,
                crate::admission::Retryability::Permanent => 0,
            },
            Self::InvalidRequest(_)
            | Self::AlreadyExists(_)
            | Self::NotFound { .. }
            | Self::DimMismatch { .. } => 0,
        }
    }
}

/// What one shard's answer says about the index the request named. Every
/// index-scoped handler in the worker resolves the index before any other
/// check, so a reply carries presence: an absence is `NotFound`, a success
/// or any other refusal proves the index is there, and a server fault says
/// nothing either way. The one table is [`ShardError::outcome`].
#[derive(Debug)]
pub(crate) enum ShardOutcome {
    /// The shard does not have the index.
    Absent,
    /// The shard has it and served the request.
    Served,
    /// The shard has a copy of the same index (present, same incarnation,
    /// same configuration), known from the identity probe without running
    /// the request. Counts for presence, never for the request's own
    /// outcome: a shard that did not run the request cannot disagree with
    /// one that did .
    Serviceable,
    /// The shard has it and refused the request for the client's reasons,
    /// or asked for a retry.
    Refused(ShardError),
    /// The shard could not say: the server's fault.
    Fault(ShardError),
}

impl ShardError {
    /// What this per-shard error says about presence: see [`ShardOutcome`].
    pub(crate) fn outcome(self) -> ShardOutcome {
        match self {
            Self::NotFound { .. } => ShardOutcome::Absent,
            Self::Unavailable
            | Self::Storage(_)
            | Self::IndexUnreadable { .. }
            | Self::IndexStateUnknown { .. }
            | Self::IndexIncomplete { .. }
            | Self::ShardsDisagree { .. }
            | Self::IndexInconsistent { .. }
            | Self::IndexPredatesGenerations { .. }
            | Self::IndexNeedsConversion { .. } => ShardOutcome::Fault(self),
            Self::Busy
            | Self::RowKeptChanging { .. }
            | Self::Admission(_)
            | Self::ConvertedFlush(_)
            | Self::InvalidRequest(_)
            | Self::AlreadyExists(_)
            | Self::DimMismatch { .. } => ShardOutcome::Refused(self),
        }
    }

    /// A refusal the client may retry as it is.
    fn is_retryable_refusal(&self) -> bool {
        match self {
            Self::Busy | Self::RowKeptChanging { .. } => true,
            Self::Admission(a) => {
                matches!(a.retryability(), crate::admission::Retryability::Retryable)
            }
            _ => false,
        }
    }
}

/// The shards' outcomes for one request, added up once every shard has
/// answered, whatever order they answered in. Two verdicts, because "done"
/// does not mean the same thing to every operation: see
/// [`verdict_index_op`](Self::verdict_index_op) and
/// [`verdict_drop`](Self::verdict_drop).
pub(crate) struct FanOut {
    index: String,
    outcomes: Vec<ShardOutcome>,
    /// The identities the shards answered with, and whether each was
    /// taken on trust (a copy not searched, known only by its identity)
    /// rather than read off the copy that served.
    identities: Vec<(IndexIdentity, bool)>,
}

impl FanOut {
    pub(crate) fn new(index: &str) -> Self {
        Self {
            index: index.to_owned(),
            outcomes: Vec::new(),
            identities: Vec::new(),
        }
    }

    /// A shard ran the request and answered nothing about which copy did.
    pub(crate) fn served(&mut self) {
        self.outcomes.push(ShardOutcome::Served);
    }

    /// A shard ran the request on the copy with this identity.
    pub(crate) fn served_as(&mut self, identity: IndexIdentity) {
        self.outcomes.push(ShardOutcome::Served);
        self.identities.push((identity, false));
    }

    /// A shard refused the request from the copy with this identity.
    pub(crate) fn refused_as(&mut self, e: ShardError, identity: IndexIdentity) {
        self.outcomes.push(e.outcome());
        self.identities.push((identity, false));
    }

    /// A shard did not run the request; it holds a copy with this
    /// identity, taken on trust.
    pub(crate) fn serviceable(&mut self, identity: IndexIdentity) {
        self.outcomes.push(ShardOutcome::Serviceable);
        self.identities.push((identity, true));
    }

    pub(crate) fn failed(&mut self, e: ShardError) {
        self.outcomes.push(e.outcome());
    }

    /// What the identities the shards answered with establish: whether any
    /// two differ (two indexes under one name), and whether two or more
    /// copies agree only as far as they can because none names its
    /// incarnation (nothing certifies them as one index). One copy alone
    /// has nothing to be compared with and is neither.
    fn identities_agreement(&self) -> IdentitiesAgreement {
        let mut out = IdentitiesAgreement::default();
        let Some((first, _)) = self.identities.first() else {
            return out;
        };
        out.convertible = self
            .identities
            .iter()
            .all(|(identity, _)| identity.incarnation.convertible());
        for (identity, _) in &self.identities[1..] {
            match first.agreement(identity) {
                Agreement::Same => {}
                Agreement::Different => {
                    tracing::error!(
                        index = %self.index,
                        identities = ?self.identities,
                        "the shards hold different incarnations or configurations of one vindex"
                    );
                    out.different = true;
                }
                Agreement::Unknown => out.unknown = true,
            }
        }
        out
    }

    /// Split the outcomes into what the verdicts count: the worst fault,
    /// the absences, the shards that served, the shards known serviceable
    /// without serving, the refusals. Presence is served + serviceable +
    /// refused; the request's own outcome is served + refused only.
    fn tally(self) -> Tally {
        let mut tally = Tally {
            index: self.index,
            total: self.outcomes.len(),
            worst_fault: None,
            absent: 0,
            served: 0,
            serviceable: 0,
            refusals: Vec::new(),
        };
        for outcome in self.outcomes {
            match outcome {
                ShardOutcome::Absent => tally.absent += 1,
                ShardOutcome::Served => tally.served += 1,
                ShardOutcome::Serviceable => tally.serviceable += 1,
                ShardOutcome::Refused(e) => tally.refusals.push(e),
                ShardOutcome::Fault(e) => match &tally.worst_fault {
                    Some(w) if w.reporting_priority() >= e.reporting_priority() => {}
                    _ => tally.worst_fault = Some(e),
                },
            }
        }
        tally
    }

    /// The verdict for an operation that reads or maintains the index
    /// (VSEARCH, VINDEX.INFO, consolidate and the other maintenance
    /// broadcasts): a server fault on any shard wins; an index some shards
    /// have and some do not is incomplete, a server fault; all absent is
    /// "not found"; copies that are not one index (see
    /// [`IndexIdentity::agreement`]) are inconsistent, a server fault, and
    /// two or more copies with no incarnation to certify them as one are
    /// a server fault too; a retryable refusal is returned for the client to retry
    /// the whole operation; a permanent refusal only when no shard that ran
    /// the request served it and every refusing shard gave the same one
    /// (compared as values, not as text), otherwise the shards that ran it
    /// disagree, a server fault; else success. A shard known serviceable
    /// without running the request counts for presence only.
    pub(crate) fn verdict_index_op(self) -> Result<(), ShardError> {
        let agreement = self.identities_agreement();
        let t = self.tally();
        if let Some(e) = t.worst_fault {
            return Err(e);
        }
        let present = t.total - t.absent;
        if t.absent > 0 && present > 0 {
            return Err(ShardError::IndexIncomplete {
                index: t.index,
                held: present,
                of: t.total,
            });
        }
        if t.absent > 0 {
            return Err(ShardError::NotFound { index: t.index });
        }
        // Every shard has a copy; are they copies of one index? Two
        // verdicts, both server faults ranked after the faults the shards
        // themselves reported and before the request's own refusals: the
        // copies differ, or nothing can tell.
        // the unknown case was let through when every copy was searched,
        // which merged two legacy incarnations as one index).
        if agreement.different {
            return Err(ShardError::IndexInconsistent { index: t.index });
        }
        if agreement.unknown {
            return Err(ShardError::IndexPredatesGenerations {
                index: t.index,
                convertible: agreement.convertible,
            });
        }
        let mut refusals = t.refusals;
        if let Some(pos) = refusals.iter().position(ShardError::is_retryable_refusal) {
            return Err(refusals.swap_remove(pos));
        }
        if refusals.is_empty() {
            return Ok(());
        }
        let first = refusals.remove(0);
        let same = refusals.iter().all(|e| *e == first);
        if t.served == 0 && same {
            Err(first)
        } else {
            Err(ShardError::ShardsDisagree { index: t.index })
        }
    }

    /// The verdict for DROP: `Done` means "it was there and is gone", so a
    /// shard that never had it is not a failure once any shard dropped it
    /// (an index that is partial has to be droppable); all absent is "not
    /// found"; a server fault on any shard wins; a refusal is returned.
    pub(crate) fn verdict_drop(self) -> Result<(), ShardError> {
        let t = self.tally();
        if let Some(e) = t.worst_fault {
            return Err(e);
        }
        if t.absent == t.total {
            return Err(ShardError::NotFound { index: t.index });
        }
        let mut refusals = t.refusals;
        if !refusals.is_empty() {
            return Err(refusals.remove(0));
        }
        if t.absent > 0 {
            tracing::warn!(
                index = %t.index,
                absent = t.absent,
                of = t.total,
                "dropped a partial vindex: some shards never had it"
            );
        }
        Ok(())
    }
}

/// What [`FanOut::identities_agreement`] found.
#[derive(Default)]
struct IdentitiesAgreement {
    different: bool,
    unknown: bool,
    /// Every copy recorded before generations in the layout 0.7 wrote.
    convertible: bool,
}

/// [`FanOut`]'s outcomes, counted.
struct Tally {
    index: String,
    total: usize,
    worst_fault: Option<ShardError>,
    absent: usize,
    served: usize,
    serviceable: usize,
    refusals: Vec<ShardError>,
}

/// The identity of one copy of an index: what every search answers for
/// the copy that produced its hits, and what a routed search compares
/// against the copies it did not search. Two copies whose identities
/// differ are two different indexes under one name, whatever the files
/// hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexIdentity {
    pub dim: u32,
    /// Effective wire kind.
    pub kind: u8,
    /// The SEARCH backend: a disk/Vamana graph, or a flat scan. What the
    /// query walks - not, on its own, whether the index is written down.
    pub disk: bool,
    /// Whether the index survives a restart. Separate from `disk` on
    /// purpose: they were one flag for as long as flat could only mean "in
    /// RAM" and disk could only mean "written down", and that conflation is
    /// what made a flat index silently non-durable. The registry keys on
    /// THIS - an index is recorded because it is durable, not because of
    /// the algorithm its searches use.
    pub persistence: Persistence,
    pub l_search: u32,
    /// What the registry records for a disk index; `None` for a flat one.
    pub contract: Option<skeg_vector::contract::IndexContract>,
    pub incarnation: Incarnation,
}

/// Whether an index is expected to be there after a restart.
///
/// `Ephemeral` is a promise about what is NOT kept: nothing is written to
/// the registry, so the next open does not know the name, and a client that
/// asked for it said so explicitly (`PERSISTENCE ephemeral`). `Durable`
/// means the registry records it and recovery brings it back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Persistence {
    Ephemeral,
    Durable,
}

impl Persistence {
    /// The name the wire uses, both ways.
    #[must_use]
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::Ephemeral => "ephemeral",
            Self::Durable => "durable",
        }
    }

    /// The byte the native protocol carries. Values other than these are
    /// refused rather than defaulted - see `resolve_persistence`.
    #[must_use]
    pub fn from_wire(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Ephemeral),
            1 => Some(Self::Durable),
            _ => None,
        }
    }

    /// The inverse of [`Self::from_wire`].
    #[must_use]
    pub fn to_wire(self) -> u8 {
        match self {
            Self::Ephemeral => 0,
            Self::Durable => 1,
        }
    }
}

/// Which incarnation of a name a copy belongs to. An index recorded before
/// generations existed has none: its registry says `LEGACY`, which is the
/// value its payload keys are written under, not an identity. Two such
/// copies cannot be told apart, and are not pretended to be one
/// (`LEGACY == LEGACY` compared as equal).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Incarnation {
    Known(IndexGeneration),
    /// The layout the copy opened in, which decides its remedy; it is not
    /// part of what two copies are compared on.
    LegacyUnknown(LegacyForm),
}

impl Incarnation {
    /// The generation this incarnation is recorded under: the value an
    /// index from before generations reads as, for the one that names none.
    /// It is what the registry persists and what the payload blob keys of
    /// that index are written under.
    fn generation(self) -> IndexGeneration {
        match self {
            Self::Known(g) => g,
            Self::LegacyUnknown(_) => IndexGeneration::LEGACY,
        }
    }
}

impl Incarnation {
    /// The incarnation of a copy recorded under `g`, `form` being its layout
    /// were `g` the legacy value.
    fn of(g: IndexGeneration, form: LegacyForm) -> Self {
        if g.is_legacy() {
            Self::LegacyUnknown(form)
        } else {
            Self::Known(g)
        }
    }

    /// A copy recorded before generations, in a layout `skeg convert` reads.
    fn convertible(self) -> bool {
        self == Self::LegacyUnknown(LegacyForm::Of07)
    }
}

/// What comparing two copies' identities can establish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agreement {
    /// Same incarnation, same configuration: one index.
    Same,
    /// Something known differs: two indexes under one name.
    Different,
    /// Same configuration, and neither copy names its incarnation.
    Unknown,
}

impl IndexIdentity {
    /// Whether `self` and `other` are copies of one index. A known
    /// incarnation against an unknown one is a difference: one of the two
    /// shards was re-created since generations existed and the other was
    /// not.
    #[must_use]
    pub fn agreement(&self, other: &Self) -> Agreement {
        let same_configuration = self.dim == other.dim
            && self.kind == other.kind
            && self.disk == other.disk
            && self.l_search == other.l_search
            && self.contract == other.contract;
        if !same_configuration {
            return Agreement::Different;
        }
        match (self.incarnation, other.incarnation) {
            (Incarnation::Known(a), Incarnation::Known(b)) if a == b => Agreement::Same,
            (Incarnation::LegacyUnknown(_), Incarnation::LegacyUnknown(_)) => Agreement::Unknown,
            _ => Agreement::Different,
        }
    }
}

/// What a shard answers to `VindexIdentity`: read from RAM alone (the
/// open index, or the identity kept from the eviction), never from a
/// file (the previous probe read the registry
/// and the graph header on the shard's single-threaded runtime).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityAnswer {
    Absent,
    Present(IndexIdentity),
}

/// Why a shard could not hand back an index it may have. The detail is for
/// the log at the source; only the kind travels to the client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReopenFailure {
    /// The registry names it and its files will not open.
    Unreadable(String),
    /// The registry itself cannot be read: presence unknown.
    StateUnknown(String),
}

impl ReopenFailure {
    /// The files will not open. Logged here, once, with the detail; the
    /// detail does not travel.
    pub(crate) fn unreadable(index: &str, detail: String) -> Self {
        tracing::error!(index, %detail, "a registered vindex cannot be opened");
        Self::Unreadable(detail)
    }

    /// The registry cannot be read. Logged here, once, with the detail.
    pub(crate) fn state_unknown(index: &str, detail: String) -> Self {
        tracing::error!(index, %detail, "whether a vindex exists cannot be determined");
        Self::StateUnknown(detail)
    }

    /// The typed error for `index`. Nothing is logged here: the constructor
    /// did, at the source.
    pub(crate) fn into_error(self, index: &str) -> ShardError {
        match self {
            Self::Unreadable(_) => ShardError::IndexUnreadable {
                index: index.to_owned(),
            },
            Self::StateUnknown(_) => ShardError::IndexStateUnknown {
                index: index.to_owned(),
            },
        }
    }
}

// ── Channel protocol ──────────────────────────────────────────────────────────

enum ShardReq {
    /// A record the converter carries from its source, the reserved
    /// namespace included; only a store opened for conversion sends it.
    SetConverted(Bytes, Bytes),
    /// A converted write and the run's credit for the buffers it holds. The
    /// credit goes with the request, so it is released when the worker is
    /// done with the write - or when the request is dropped unserved - and
    /// never by a caller's future that may be gone first.
    Held {
        req: Box<Self>,
        credit: crate::memory::MemoryReservation,
    },
    /// Everything the shard holds, for a test of the converter's verification.
    #[cfg(test)]
    Contents,
    /// One window of the shard's enumeration for the converter's
    /// verification: at most `records` records holding at most `bytes`, and
    /// the credit for them. The credit goes with the request into its
    /// answer, so whoever holds the window last lets both go.
    ContentsWindow {
        cursor: conversion::Cursor,
        records: usize,
        bytes: usize,
        credit: crate::memory::MemoryReservation,
    },
    /// A read whose answer goes with `credit`: whoever holds the answer last
    /// lets both go, the answer first.
    Answered {
        req: Box<Self>,
        credit: crate::memory::MemoryReservation,
    },
    /// Observe readiness without loading anything or using process-global telemetry.
    /// Run one maintenance tick for the index with a flush threshold of one
    /// row: a test's deterministic flush, off the idle timer. Answers
    /// `Count(1)` when a flush ran, `Count(0)` otherwise.
    #[cfg(test)]
    FlushNow {
        name: String,
    },
    #[cfg(test)]
    PayloadLoaded {
        name: String,
    },
    /// Test-only: each structure of one index with its length and
    /// capacity, and the credit the index holds for it.
    #[cfg(test)]
    Census {
        name: String,
    },
    /// `(key, tenant)`: tenant `0` is the unscoped default.
    Get(Bytes, u128),
    /// `(key, value, durability, tenant, disk_limit)`.
    Set(Bytes, Bytes, Durability, u128, Option<u64>),
    /// Atomic multi-key write for the keys of one MSET that route to this
    /// shard. Keys are already tenant-scoped; the batch is all-or-nothing on
    /// this shard. `(pairs, durability, tenant, disk_limit)`: `tenant`/
    /// `disk_limit` decide only whether the WHOLE batch is refused (its net
    /// delta to `tenant`'s charge, not per pair) - every pair's bytes are
    /// still credited to its own key-derived tenant unconditionally, same as
    /// `Set`.
    SetMany(Vec<(Bytes, Bytes)>, Durability, u128, Option<u64>),
    /// `(key, value, durability, tenant, disk_limit)`: append to a scoped key,
    /// reply with the new value length.
    Append(Bytes, Bytes, Durability, u128, Option<u64>),
    /// `(key, delta, durability, tenant, disk_limit)`: add `delta` to the
    /// counter at a scoped key - read, sum and write in one request on the
    /// shard, under the key's authority - and reply with the new value.
    IncrBy(Bytes, i64, Durability, u128, Option<u64>),
    Del(Bytes, Durability),
    /// Erase everything owned by `tenant` on this shard: its vindexes (with
    /// their payload blobs and vector quota) and every KV key carrying its
    /// 16-byte prefix. Refused for tenant `0`, whose keys are unscoped.
    EraseTenant {
        tenant: u128,
        durability: Durability,
    },
    /// Erase a subject within a tenant: every KV key under `tenant`'s prefix
    /// followed by `subject`. No vindex drop. Refused for tenant `0`.
    ErasePrefix {
        tenant: u128,
        subject: Vec<u8>,
        durability: Durability,
    },
    /// Physically reclaim every dead byte on this shard's store (compact all
    /// sealed segments with dead records). The durable other half of an erase.
    Reclaim,
    /// Count this shard's live KV keys carrying `tenant`'s 16-byte prefix.
    CountTenantKeys(u128),
    /// `(original_index, key)` pairs for a multi-get fragment, plus the tenant.
    MgetBatch(Vec<(usize, Bytes)>, u128),
    /// `(original_index, key)` pairs whose on-disk RECORD SIZE is wanted, plus
    /// the tenant. Answered from the index: no segment is read, nothing is
    /// allocated for a value. This is the preflight half of a KV read - the
    /// caller sums these, reserves the sum, and only then asks for the values.
    ValueSizes(Vec<(usize, Bytes)>, u128),
    /// `(original_index, key, max_record_bytes)` triples for a multi-get
    /// fragment, plus the tenant. Each key's record must still fit the bound
    /// the caller reserved for it; one that has since outgrown it comes back
    /// as `BoundedGet::Oversize` and is not read.
    MgetBounded(Vec<(usize, Bytes, u32)>, u128),
    /// Bytes of hot-key cache charged to a tenant on this shard.
    TenantCacheBytes(u128),
    Stats,
    VindexCreate {
        name: String,
        dim: usize,
        kind: QuantKind,
        disk: bool,
        /// Whether the index is meant to survive a restart. Carried beside
        /// `disk` rather than derived from it: that derivation is what made
        /// a flat index silently non-durable.
        persistence: Persistence,
        /// The search list length written into the index's header; the
        /// default unless the create said `L`.
        l_search: usize,
        /// Which incarnation of this name is being created. Minted ONCE, by
        /// the coordinator, so every shard records the same one: a
        /// per-shard mint would give the same logical index a different
        /// blob namespace on each shard.
        generation: IndexGeneration,
        /// The disk index's contract, when the create named one; `None`
        /// derives it from `kind` and `l_search`.
        contract: Option<skeg_vector::contract::IndexContract>,
    },
    /// Build the codes `contract` needs into `codes`; the index keeps
    /// serving the contract it has.
    VindexRecode {
        name: String,
        contract: skeg_vector::contract::IndexContract,
        codes: worker::vindex::CodesSlot,
    },
    /// Give the index another contract over the vectors it has. A contract
    /// that needs other codes takes those in `codes`, or builds them, and
    /// leaves there the ones it replaced.
    VindexAlter {
        name: String,
        contract: skeg_vector::contract::IndexContract,
        codes: worker::vindex::CodesSlot,
    },
    VindexDrop {
        name: String,
        /// Owning tenant, so its vector quota is credited for the dropped
        /// fragment. `0` for the unscoped default.
        tenant: u128,
        /// Who gives the tenant its slots back. Decided by the coordinator,
        /// which is the only place that knows whether the index is routed.
        credit: DropCredit,
        /// Whether a shard that does not have this index is an error.
        ///
        /// True for a client's DROP: it asked for a named thing and deserves to
        /// hear that it was not there. False when the drop is CONVERGENCE - the
        /// rollback of a create that reached only some shards - where the
        /// shards that never got it are the normal case and reporting them as
        /// failures would hide whether the shards that DID get it were cleaned.
        require_present: bool,
    },
    /// Enumerate VINDEXes known to this shard. Replicated across all
    /// shards so callers can ask any one shard.
    VindexList,
    /// What this shard holds under `name`, as an identity, without opening
    /// anything: the probe a routed search runs on every shard so that the
    /// copies it did not search are known to be the same index (present,
    /// same incarnation, same configuration) and not merely registered.
    /// Resident: read off the open index. Evicted: the registry entry plus
    /// the live base graph's 64-byte header. Never a reopen.
    VindexIdentity {
        name: String,
    },
    /// Whether this shard holds the index, resident or in its registry,
    /// without opening it: the probe a create runs before it fans out.
    VindexExists {
        name: String,
    },
    /// The effective configuration of one index on this shard, with this
    /// shard's share of the payload sample budget (rows and bytes), so the
    /// whole INFO stays within one budget however many shards there are.
    VindexInfo {
        name: String,
        sample_rows: usize,
        sample_bytes: usize,
    },
    /// Integrity report for one vindex (the operator's fsck).
    VindexCheck {
        name: String,
    },
    /// Does this vindex still want an IVF router? Contract probe: the only
    /// caller is the test that pins "an explicit consolidate leaves the
    /// index in the same state the maintenance ladder would".
    #[cfg_attr(not(test), allow(dead_code))]
    WantsIvf {
        name: String,
    },
    /// Fold a disk vindex's streaming delta into its graph on this shard.
    /// Write the vlog snapshot and a payload index per vindex, both stamped
    /// with the same log position. Normally the background task's job; exposed
    /// so a caller (and the tests that check the cache cannot go stale) can
    /// force one at a known point.
    SnapshotAndPayloadIndexes,
    VindexConsolidate {
        name: String,
        /// Held until the shard is done, also when the caller has gone.
        turn: Arc<tokio::sync::OwnedSemaphorePermit>,
    },
    /// Non-destructive evict: drop the in-RAM entry for `name` without touching
    /// its files, so the next access reopens it lazily. `name` is the scoped
    /// map key. Allowed in read-only (serve) mode: it frees RAM, not data.
    Evict {
        name: String,
    },
    /// Per-index RAM / access stats for this shard's open vindexes. Used by the
    /// tiering controller to decide what to evict.
    IndexStats,
    Vset {
        name: String,
        id: u64,
        vector: Vec<f32>,
        /// Owning tenant for vector-quota accounting (`0` = unscoped).
        tenant: u128,
        /// Tenant's max vectors, if any. `None` skips quota enforcement.
        limit: Option<u64>,
        /// Tenant's `max_disk_bytes`, if any, applied to the payload blob
        /// staged below - the same limit and the same physical counter a KV
        /// `SET` is charged against (`docs/adr-payload-transaction.md`).
        /// `None` for every internal relocation (reshard, boundary replica,
        /// the far side of an overwrite): those move a row's bytes, they do
        /// not grow the tenant's total, and refusing them would strand a
        /// vector mid-move against a limit their own client write never
        /// crossed. Set from the pluggable backend at the two entry points
        /// that mint a NEW write - [`ShardSet::vset`] and the per-item calls
        /// inside [`ShardSet::vmset`] - exactly where `limit` above is.
        disk_limit: Option<u64>,
        /// What this write means for the tenant's logical cardinality. The
        /// quota counts distinct rows and a shard can only see its own, so
        /// the coordinator - which knows whether the row is arriving, being
        /// overwritten, moved or replicated - says which it is and
        /// [`QuotaEffect`](crate::quota::QuotaEffect) decides what it costs.
        effect: crate::quota::QuotaEffect,
        /// Which copy of the row this is.
        ///
        /// `Some` when the coordinator knows: a user write ALLOCATES one under
        /// the id's stripe, and a write that only relocates a row - a reshard
        /// move, a boundary replica - CARRIES the version it read, so it
        /// cannot land on top of the user write that replaced the row while it
        /// was in flight.
        ///
        /// `None` on the hash-placed path, where a row never moves between
        /// shards and the answering shard's own counter is the whole truth: it
        /// allocates one past whatever it already holds for the id.
        version: Option<u64>,
        /// Optional opaque payload blob stored alongside the vector. `None`
        /// leaves the write path byte-identical to a payload-less VSET.
        payload: Option<Bytes>,
    },
    Vget {
        name: String,
        id: u64,
    },
    /// The row's vector, payload, version and the index's generation, from
    /// one observation (`SKEG.VGET ... WITHPAYLOAD`); answered with
    /// `RowRead`.
    VgetWithPayload {
        name: String,
        id: u64,
    },
    /// A row of a store opened for conversion read back for its
    /// verification, live or not ([`conversion::RowRead`]).
    RowRead {
        name: String,
        id: u64,
    },
    /// Uniform sample of up to `count` live f32 vectors from `name` on this
    /// shard (router training input).
    SampleVectors {
        name: String,
        count: usize,
    },
    /// One reshard batch: live ids after `after` whose semantic owner (by the
    /// carried centroids) is NOT `own` - returned with vector and payload so
    /// the set can move them. `limit` bounds the batch.
    CollectMoves {
        name: String,
        centroids: Arc<crate::router::Router>,
        own: u8,
        /// Resume after this id; `None` starts at the beginning. An id is a
        /// number a client chose, and zero is one of them: a cursor that
        /// starts AT zero and advances past it never looks at that row.
        after: Option<u64>,
        limit: usize,
        tenant: u128,
    },
    /// Every live id of `name` on this shard (owner-map rebuild at open).
    LiveIds {
        name: String,
    },
    /// Payload blobs this shard still holds for `name`, across every
    /// generation of the name and including the pre-generation key.
    ///
    /// The blobs are KV keys under a reserved marker: nothing on the vector
    /// side can see them, so without this the reclamation paths have no
    /// observable behaviour to test.
    PayloadBlobs {
        tenant: u128,
        name: String,
    },
    /// Is `id` still the exact row a relocation read - live here, and at
    /// `version`? The one question the owner map cannot answer: a successful
    /// delete REMOVES the map entry, and an absent entry is also the normal
    /// state of a row that has never moved. The tombstone is here.
    StillCurrent {
        name: String,
        id: u64,
        version: u64,
    },
    /// Boundary rows for the targeted overlap: live rows whose margin
    /// between the two nearest centroids is below `tau` - returned with
    /// vector, payload and the SECOND-nearest shard they replicate to.
    CollectBoundary {
        name: String,
        centroids: Arc<crate::router::Router>,
        /// Resume after this id; `None` starts at the beginning.
        after: Option<u64>,
        limit: usize,
        tau: f32,
        tenant: u128,
    },
    /// Sample of the shard's base graph for visual exploration.
    GraphSample {
        name: String,
        count: usize,
    },
    Vdel {
        name: String,
        id: u64,
        /// Owning tenant, so its vector quota is credited on a real delete.
        tenant: u128,
        /// What this delete means for the tenant's logical cardinality. Only
        /// [`Delete`](crate::quota::QuotaEffect::Delete) credits: the far
        /// side of a move and a replica whose primary was already credited
        /// remove a copy of a row the tenant still has.
        effect: crate::quota::QuotaEffect,
        /// Which copy of the row this removes. Same rule as `Vset`: allocated
        /// for a user delete, carried for the far side of a move or a replica,
        /// `None` on the hash-placed path.
        version: Option<u64>,
    },
    Vsearch {
        name: String,
        query: Vec<f32>,
        k: usize,
        l_search: u32,
        /// Owning tenant, needed to locate each hit's payload blob.
        tenant: u128,
        /// When true, attach each hit's stored payload to the response.
        want_payload: bool,
        /// Optional payload filter. When set, the search is the exact
        /// brute-force over the matching id set instead of the ANN walk.
        filter: Option<Filter>,
        /// Report what the search did, for `EXPLAIN`. The probes are
        /// taken either way; this only asks for them back.
        explain: bool,
        /// A routed index's owner map and this shard's number: the copies
        /// the map does not call authoritative answer nothing. `None` for an
        /// index placed by hash, which holds one copy of a row.
        authority: Option<Authority>,
        /// Which search and shard this is, for `diag-timing`.
        #[cfg(feature = "diag-timing")]
        diag: crate::diag_timing::Tag,
    },
}

/// What one shard's fragment of a search did, for `EXPLAIN`. Read off the
/// same [`skeg_vector::SearchStats`] the telemetry counters are published
/// from, plus the three phases the worker owns: the payload-index load a
/// filter may have to pay first, the filter's evaluation, and the payload
/// attach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShardSearchStats {
    /// The index's effective tier (wire code, see `QuantKind::from_wire`).
    pub kind: u8,
    pub backend: SearchBackend,
    /// The index's own `L` (disk only).
    pub l_index: u32,
    /// The `L` the walk ran with: the request's after the request-side
    /// clamp, or the index's own when the request passed `0`. `None` when
    /// no walk ran: a filtered scan or route, a flat index, an empty one.
    pub l_used: Option<u32>,
    /// The `k` the shard searched with after the request-side clamp.
    pub k_used: usize,
    /// Rows the shard holds for this index.
    pub rows: u64,
    /// The engine's probes: the walk or the hybrid plan on disk, the
    /// timed scan on flat. `None` when nothing ran: no rows, a `k` of
    /// zero, a filter whose matches the index does not hold.
    pub engine: Option<skeg_vector::SearchStats>,
    /// Loading or rebuilding the payload index this search's filter had to
    /// read before it could run. `Some` only when THIS search paid it,
    /// which happens once after a reopen; `None` otherwise - an index whose
    /// payload index is already there pays nothing and reports nothing.
    pub payload_index_ns: Option<u64>,
    pub filter: Option<FilterStats>,
    /// Attaching the hits' payload blobs; `None` without `WITHPAYLOAD` or
    /// without a hit, when no blob is read.
    pub payload_ns: Option<u64>,
}

/// Which backend answered a search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchBackend {
    #[default]
    Flat,
    Disk,
}

/// The filter phase of a search on one shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterStats {
    /// Ids the filter matched: the match set the search then scored, held
    /// in RAM as a sorted `Vec<u64>` (`matched * 8` bytes).
    pub matched: u64,
    /// Evaluating the filter over the payload index.
    pub eval_ns: u64,
}

/// Who gives a tenant its vector-quota slots back when an index is dropped.
///
/// The quota counts LOGICAL rows and a shard holds PHYSICAL ones, and for a
/// routed index those are not the same number: an overlap keeps a second copy
/// of every boundary row, and a crash between a move's write and its source
/// delete leaves another. Letting each shard credit what it held therefore
/// gave back more slots than the tenant had ever spent - the subtraction
/// saturated at zero and the tenant could write a whole `max_vectors` on top
/// of what it already held, until the next restart repaired the count.
///
/// So the decision is made where the logical cardinality is known, and this
/// enum is how the coordinator tells the shard which of them is crediting.
/// Exhaustive at the one site that acts on it: a third kind of drop has to
/// say what it costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DropCredit {
    /// The shard credits what it physically holds. Correct, and cheapest,
    /// for a hash-placed index: an id maps to exactly one shard for ever, so
    /// its fragment IS its logical share.
    Fragment,
    /// The shard credits nothing; the coordinator does it once, from the
    /// owner map. For a routed index, and for an erasure - which ends with
    /// the tenant holding nothing, so the only number that can be right
    /// afterwards is zero.
    Coordinator,
}

impl VindexInfoRow {
    /// The space results are scored in; the default where no contract says
    /// otherwise.
    #[must_use]
    pub fn metric(&self) -> skeg_vector::Space {
        self.contract
            .map_or_else(skeg_vector::Space::default, |c| c.space)
    }

    /// The graph and the space it is built in; `None` for a flat index.
    #[must_use]
    pub fn graph(&self) -> Option<(skeg_vector::contract::GraphKind, skeg_vector::Space)> {
        self.contract
            .filter(|_| self.backend == 1)
            .map(|c| (c.graph.kind, c.graph.space))
    }

    /// How a search ends on the disk rows; `None` for a flat index.
    #[must_use]
    pub fn rerank(&self) -> Option<skeg_vector::contract::RerankSpec> {
        self.contract
            .filter(|_| self.backend == 1)
            .map(|c| c.rerank)
    }

    /// The size of a disk index's own row cache, in MiB; `None` for one that
    /// shares the server's.
    #[must_use]
    pub fn cache_mib(&self) -> Option<u32> {
        self.contract
            .filter(|_| self.backend == 1)
            .and_then(|c| c.cache_mib)
    }
}

/// The parts of an index's `bytes_ram`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RamParts {
    /// The f32 rows a flat index keeps; zero on disk.
    pub vectors: u64,
    pub graph: u64,
    /// The codes and the tables that decode them.
    pub codes: u64,
    /// Ids, versions, tombstones and the maps from id to row.
    pub ids: u64,
    /// Rows written and not yet flushed to disk.
    pub writes: u64,
    /// What sends a search to a part of the index: cells and shards.
    pub router: u64,
    /// The payload index's directory and its unflushed postings.
    pub payload: u64,
}

impl RamParts {
    /// Name in `INFO` and bytes, in the order reported.
    pub(crate) fn named(&self) -> [(&'static str, u64); 7] {
        [
            ("bytes_ram_vectors", self.vectors),
            ("bytes_ram_graph", self.graph),
            ("bytes_ram_codes", self.codes),
            ("bytes_ram_ids", self.ids),
            ("bytes_ram_writes", self.writes),
            ("bytes_ram_router", self.router),
            ("bytes_ram_payload", self.payload),
        ]
    }

    pub(crate) fn add(&mut self, other: &Self) {
        self.vectors = self.vectors.saturating_add(other.vectors);
        self.graph = self.graph.saturating_add(other.graph);
        self.codes = self.codes.saturating_add(other.codes);
        self.ids = self.ids.saturating_add(other.ids);
        self.writes = self.writes.saturating_add(other.writes);
        self.router = self.router.saturating_add(other.router);
        self.payload = self.payload.saturating_add(other.payload);
    }
}

/// One shard's reading of `SKEG.VINDEX.INFO`; the coordinator sums the
/// counts and sizes across shards, checks that the configuration agrees,
/// and unions the payload samples.
#[derive(Debug, Clone, PartialEq)]
pub struct VindexInfoRow {
    pub dim: u32,
    pub kind: u8,
    pub backend: u8,
    /// Whether the index survives a restart, reported beside the backend
    /// and not folded into it: the two are separate properties and INFO
    /// says both, so a client never has to infer one from the other.
    pub persistence: Persistence,
    /// Graph max out-degree and search list length; 0 for a flat index.
    pub r: u32,
    pub l: u32,
    /// The generation this shard holds the index under; every shard must
    /// hold the same one.
    pub generation: u128,
    /// The index's contract; `None` for a flat index.
    pub contract: Option<skeg_vector::contract::IndexContract>,
    pub count: u64,
    pub delta: u64,
    pub runs: u64,
    pub tombs: u64,
    pub base: u64,
    /// The engine's own answer to "is there anything left to fold": delta,
    /// a flush in flight, runs, tombstones. Not derived from the counts
    /// above, which cannot see a flush between its begin and its finish.
    pub dirty: bool,
    /// Bytes of the index's files on this shard; `None` when the walk could
    /// not read every entry, so that a partial figure is never a figure.
    pub bytes_disk: Option<u64>,
    /// Heap this fragment holds and cannot give back on its own:
    /// `IndexMemory::estimated_heap_bytes()` plus this fragment's share of
    /// the payload index's directory and mutable maps. NOT `resident_bytes`
    /// where the two differ: a graph or tier opened `--*-mmap` would
    /// otherwise count its full logical size here as if it were owned heap.
    /// What the kernel can reclaim is `bytes_mapped`, not this.
    pub bytes_ram: u64,
    /// What `bytes_ram` is made of: its parts add up to it.
    pub ram: RamParts,
    /// Mapped file bytes this fragment's graph and quantised tier occupy:
    /// not owned RAM, reclaimable by the kernel under pressure. Zero unless
    /// `--graph-mmap`/`--tier-mmap` promoted the backing.
    pub bytes_mapped: u64,
    /// The graph's and the codes' bytes on this fragment, by where they
    /// live: what each component's backing is read from. The codes are the
    /// code buffers alone, not the tables beside them that stay on the heap.
    pub graph_heap: u64,
    pub graph_mapped: u64,
    pub codes_heap: u64,
    pub codes_mapped: u64,
    /// Heap the re-rank row cache and the semantic entry cache hold on this
    /// fragment: the row cache's table and the rows in it, as charged to the
    /// process budget, and the entry cache's fixed size. Not part of `bytes_ram`: query caches are admitted and
    /// released through their own budget, and summing them here would
    /// double-count against it.
    pub query_cache_heap: u64,
    /// The process budget every query cache draws from
    /// (`memory.query_cache_bytes`) - the SAME value on every shard,
    /// carried through unsummed rather than added per fragment, which would
    /// multiply a single process setting by the shard count.
    pub query_cache_budget: u64,
    /// Unix milliseconds the index's generation was minted; 0 for a legacy
    /// generation recorded before generations existed.
    pub created_ms: u64,
    /// Unix milliseconds of the live base graph's last write, a filesystem
    /// timestamp; 0 while there is no base with rows in it.
    pub base_written_ms: u64,
    /// Live rows the sample looked at, and how many of those had a payload
    /// blob read. A row with no payload counts in the first and not the
    /// second; a read the store refused sets `sample_incomplete` instead.
    pub rows_considered: u64,
    pub payload_rows: u64,
    /// A payload read failed, or the byte budget stopped the sample early:
    /// the figures below describe less than `rows_considered` says.
    pub sample_incomplete: bool,
    /// Payload fields observed in the sample: (field, the distinct values
    /// seen, capped at `INFO_MAX_VALUES_PER_FIELD`, whether the cap was hit).
    pub fields: Vec<(String, Vec<String>, bool)>,
    /// More fields were observed than `INFO_MAX_FIELDS` and are not listed.
    pub fields_truncated: bool,
}

/// Whether a shard holds an index, from its resident map and its registry
/// and nothing else: no open, no reopen. `Unreadable` is a registry that
/// will not parse, which is not "absent".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VindexPresence {
    Absent,
    Present,
    Unreadable(ReopenFailure),
}

/// What a shard answers to `SKEG.VINDEX.INFO`. Three answers, because two
/// of them look alike from outside and must not: an index this shard was
/// never told about, and one it was told about and cannot open.
#[derive(Debug, Clone, PartialEq)]
pub enum VindexInfoAnswer {
    Absent,
    Present(Box<VindexInfoRow>),
    Unreadable(ReopenFailure),
}

/// One VINDEX row as the shards report it: identity plus the LSM debt the
/// maintenance ladder acts on. `n_vectors`/`delta`/`run_rows`/`tombs`/`base`
/// sum across shards; `runs` sums too (total run segments held).
#[derive(Debug, Clone)]
pub struct VindexRow {
    pub name: String,
    /// Shards on which this index is OPEN, out of the shards in the STORE.
    ///
    /// Every other number in this row is summed over the resident shards only,
    /// so `shards_resident < shards_total` means the row is a partial reading
    /// and must be reported as one.
    ///
    /// `shards_total` is deliberately the store's shard count and not the
    /// number of shards that answered with this index. Counting answers made an
    /// index committed on three shards of four - a create that failed partway
    /// and rolled nothing back - read as `3/3`, complete: the same "partial
    /// answer that looks complete" the field exists to prevent, one level up.
    /// The per-shard value is a placeholder; the coordinator fills it in.
    pub shards_resident: u32,
    pub shards_total: u32,
    pub dim: u32,
    pub kind: u8,
    pub backend: u8,
    pub n_vectors: u64,
    pub delta: u64,
    pub runs: u64,
    pub run_rows: u64,
    /// Rows in the LARGEST single run. Distinct from `run_rows`, which is
    /// their sum: a merge can cut the count and the sum while leaving one
    /// enormous segment behind, and only this number shows it.
    pub max_run_rows: u64,
    /// Run rows over live rows, computed ONCE by the engine that owns the
    /// definition, so readers never keep a second copy of the rule that could
    /// drift from it.
    ///
    /// AMPLIFICATION, not garbage: a run holding exactly the live set scores
    /// 1.0, and so does one of the same size holding nothing but corpses.
    /// Use `run_live`/`run_dead` to tell those apart.
    pub run_debt_ratio: f32,
    /// Run rows that are still the newest live copy of their id.
    pub run_live: u64,
    /// Run rows a vacuum could reclaim: dead, tombstoned or superseded.
    pub run_dead: u64,
    pub tombs: u64,
    pub base: u64,
}

/// Default probe width for routed searches: `SKEG_PROBE` (0 = full
/// fan-out). Ships at 0 until the probe gate clears on the live corpus.
fn probe_default() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("SKEG_PROBE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// What every shard registry says each index is: `Some((dim, generation))`
/// where they agree, `None` where they do not.
///
/// Read from every shard, not one: a create or drop that did not reach all of
/// them leaves a name in some registries and not others, and a dimension
/// missing from the shard that happened to be asked would silently turn the
/// router's check off for exactly the index most worth checking.
///
/// Disagreement is recorded, not raised. A store whose shards describe one
/// index two ways OPENS: that state is what `HEALTH` and `CHECK` exist to
/// report, and refusing here would replace a diagnosis with a door that will
/// not open. What it does mean is that there is no fact to check a router
/// sidecar against, which is `load_routers`'s problem and not the store's.
fn registered_dims(
    root: &Path,
    n_shards: usize,
) -> std::io::Result<HashMap<String, Option<(usize, IndexGeneration)>>> {
    let mut seen: HashMap<String, Option<(usize, IndexGeneration)>> = HashMap::new();
    for shard in 0..n_shards {
        let dir = root.join(format!("shard-{shard}"));
        if !dir.is_dir() {
            continue;
        }
        for entry in read_registry(&dir)? {
            // Either half disagreeing is the same fault: the catalogue does
            // not describe one index, and a check made against it would pass
            // or fail by which shard happened to be read last.
            let agreed = match seen.get(&entry.name) {
                Some(Some((dim, generation))) => {
                    *dim == entry.dim && *generation == entry.generation
                }
                // Once they disagree, nothing later makes them agree again.
                Some(None) => false,
                None => true,
            };
            seen.insert(entry.name, agreed.then_some((entry.dim, entry.generation)));
        }
    }
    Ok(seen)
}

/// How many of the shards' registries name `name`.
fn shards_listing(base_dir: &Path, n_shards: usize, name: &str) -> std::io::Result<usize> {
    let mut listed = 0;
    for id in 0..n_shards {
        let registry = read_registry(&base_dir.join(format!("shard-{id}")))?;
        listed += usize::from(registry.iter().any(|e| e.name == name));
    }
    Ok(listed)
}

/// Whether every shard that lists `name` records the same contract for it.
fn contracts_agree(base_dir: &Path, n_shards: usize, name: &str) -> std::io::Result<bool> {
    let mut first = None;
    for id in 0..n_shards {
        for e in read_registry(&base_dir.join(format!("shard-{id}")))? {
            if e.name == name && *first.get_or_insert(e.contract) != e.contract {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn load_routers(
    root: &Path,
    n_shards: usize,
) -> std::io::Result<HashMap<String, Arc<crate::router::Router>>> {
    let dims = registered_dims(root, n_shards)?;
    let mut out = HashMap::new();
    // The root is created by the layout manifest before this runs, so a
    // directory that will not list is itself a store this open cannot
    // describe - and "no sidecars" is exactly the wrong thing to conclude
    // from it.
    let entries = std::fs::read_dir(root).map_err(|e| {
        std::io::Error::other(format!(
            "vindex router sidecars in {} cannot be listed: {e}",
            root.display()
        ))
    })?;
    for entry in entries {
        // Fail-closed means fail-closed: an entry this open cannot even read
        // the name of may be the sidecar of a routed index, and treating the
        // error as "no sidecar here" is the one conclusion that silently
        // opens that index unrouted.
        let entry = entry.map_err(|e| {
            std::io::Error::other(format!(
                "a directory entry in {} cannot be read ({e}); refusing to \
                 decide which vindexes have router sidecars from a partial listing",
                root.display()
            ))
        })?;
        let file = entry.file_name().to_string_lossy().into_owned();
        if let Some(name) = file
            .strip_prefix("router-")
            .and_then(|s| s.strip_suffix(".bin"))
        {
            // A sidecar no registry names describes an index that does not
            // exist: a drop that crashed before its file was unlinked, or a
            // file from somewhere else. It is not a router of unknown
            // dimension - there is nothing for it to route - and adopting it
            // would let the FILE choose how many bytes this open allocates.
            // Left where it is, like every other orphan: reclaimable by hand,
            // and never a reason to hold a healthy store shut.
            // A name the registries describe two ways has no identity to
            // check a sidecar against. Refused like a file that will not
            // read, and for the same reason: this index IS routed, and
            // opening it unrouted would place its point ops by hash over
            // rows a reshard moved. A store with no sidecar for it still
            // opens, and HEALTH still reports the disagreement.
            if let Some(None) = dims.get(name) {
                return Err(std::io::Error::other(format!(
                    "vindex '{name}' is described differently by different shard \
                     registries, so its router sidecar {file} cannot be checked \
                     against the index it claims to partition; refusing to open \
                     '{name}' as an unrouted index. Run CHECK, repair the \
                     catalogue, then reshard"
                )));
            }
            let Some(&Some((dim, generation))) = dims.get(name) else {
                tracing::warn!(
                    file,
                    "a router sidecar names no registered vindex; ignoring it. \
                     It belongs to an index that no longer exists and must be \
                     reclaimed by hand"
                );
                continue;
            };
            let expect = crate::router::Expected {
                shards: n_shards,
                dim,
                generation,
            };
            match crate::router::Router::load(&entry.path(), expect) {
                Ok(r) => {
                    out.insert(name.to_owned(), Arc::new(r));
                }
                Err(e) => {
                    return Err(std::io::Error::other(format!(
                        "vindex router sidecar {file} will not read ({e}); refusing to \
                         open '{name}' as an unrouted index, which would place its point \
                         ops by hash over rows the reshard moved and count its rows twice. \
                         Restore the file from a backup, or remove it and reshard again."
                    )));
                }
            }
        }
    }
    Ok(out)
}

// Not boxed: an answer moves once, through a oneshot, and boxing would add an
// allocation per answer.
#[allow(clippy::large_enum_variant)]
enum ShardResp {
    Value(Option<Bytes>),
    #[cfg(test)]
    Contents(Box<ShardContents>),
    Window(Box<conversion::Window>),
    Answered(Box<conversion::Answered>),
    Done,
    Existed(bool),
    /// What an `EraseTenant` removed on the answering shard.
    Erased {
        vindexes: u64,
        keys: u64,
    },
    /// Live key count for a tenant on the answering shard.
    Count(u64),
    /// Integrity problems found; empty = healthy.
    Problems(Vec<String>),
    /// New value length after an APPEND.
    Len(u64),
    /// A counter update: the new value, or why the counter was left as it was.
    Counted(Result<i64, skeg_core::counter::Refused>),
    /// Dead bytes physically reclaimed on the answering shard.
    Reclaimed(u64),
    /// Bytes of hot-key cache charged to a tenant on the answering shard.
    CacheBytes(usize),
    MgetBatch(Vec<(usize, Option<Bytes>)>),
    /// `(original_index, padded_record_bytes)` for every key that exists on
    /// the answering shard. Absent keys are omitted: nothing to reserve for.
    ValueSizes(Vec<(usize, u32)>),
    /// `(original_index, outcome)` for a bounded multi-get fragment.
    MgetBounded(Vec<(usize, skeg_core::BoundedGet)>),
    /// `(cache_bytes, cache_evictions, n_keys, cache_budget)`.
    Stats(u64, u64, u64, u64),
    /// `(name, dim, kind_wire_byte, backend_wire_byte, n_vectors)` per VINDEX.
    VindexList(Vec<VindexRow>),
    VindexInfo(VindexInfoAnswer),
    VindexExists(VindexPresence),
    /// Flattened row-major sample rows plus their dim.
    Sample(Vec<f32>, u32),
    /// A reshard batch: (id, vector, payload, owner, version) plus the resume
    /// cursor (`None` when the shard is exhausted). The version travels with
    /// the row: it is what the mover writes at the destination, and what tells
    /// it the row has moved on since the batch was collected.
    Moves(Vec<MoveRow>, Option<u64>),
    /// Answer to `LiveIds`. See [`LiveIdsAnswer`]: "this shard does not have
    /// the index" and "this shard cannot read the index" are separate states.
    LiveIds(LiveIdsAnswer),
    /// Graph sample: (id, degree) nodes and (from, to) edges.
    Graph(Vec<(u64, u32)>, Vec<(u64, u64)>),
    /// VGET result: the stored f32 vector, or `None` if absent.
    Vector(Option<Vec<f32>>),
    /// The answer to `RowRead`: `None` when the shard declares no such index.
    RowRead(Option<Box<conversion::RowRead>>),
    /// The answer to `VindexIdentity`.
    VindexIdentity(IdentityAnswer),
    /// The answer to `Census`: `(structure, length, capacity)`, then the
    /// index's promises as `("memory", bytes, bytes)`, `("payload_memory",
    /// ..)` and its `("resident_bytes", ..)`.
    #[cfg(test)]
    Census(Vec<(&'static str, u64, u64)>),
    /// VSEARCH result for this shard's fragment: `(vec_id, cosine, payload,
    /// version)` hits. `payload` is `Some` only when the request set
    /// `want_payload`; otherwise always `None`, so the non-payload path
    /// encodes identically. The stats are `Some` only when the request asked
    /// for `explain`.
    /// The hits, the stats when asked, and the identity of the copy that
    /// produced the hits, read under the same guard as their versions. Last,
    /// with payloads, the credit of the containers the hits came in: each
    /// payload carries its own.
    Vsearch(
        Vec<VsearchHit>,
        Option<ShardSearchStats>,
        IndexIdentity,
        Option<crate::memory::MemoryReservation>,
    ),
    /// A search refused by the copy it resolved (the query's dimension is
    /// not the copy's): the refusal, and the identity of the copy that
    /// refused, so the verdict can tell "this copy refused" from "the
    /// copies are not one index".
    VsearchRefused(ShardError, IndexIdentity),
    /// Evict result: `true` if an entry was present and removed, `false` if it
    /// was already absent (evicted or never open) on this shard.
    Evicted(bool),
    /// Per-index stats for this shard: `(scoped_name, resident_bytes,
    /// last_access_ms, n_vectors, evictable)`.
    IndexStats(Vec<ShardIndexStats>),
    /// A failure, as prose.
    ///
    /// NOT the place for a refusal. A refusal written here reaches the client
    /// as `ERR <text>` on RESP3 and `ErrCode::Internal` on the native wire,
    /// whatever it was about, and walks past the classification in
    /// [`crate::admission`] without anything saying so. Anything the server
    /// DECIDES to decline goes in
    /// [`ShardResp::Refused`]; this carries what went wrong while it tried.
    Err(String),
    /// A refusal decided before any of the work happened, carried TYPED so
    /// the handler that answers the client can classify it rather than parse
    /// it.
    ///
    /// Produced ONLY by the admission block of the `Vset` worker arm - the
    /// dimension check, the quota and the memory governor - so the sites that
    /// must handle it are exactly the ones that send a `Vset` or a `Vdel`:
    /// `vset`, `vmset`, `vdel`, and the internal relocation paths (reshard,
    /// overlap, the overwrite cleanup). Each of those names this variant
    /// explicitly; anywhere else its `_` arm would turn a quota refusal into
    /// "shard unavailable", which is why it is not folded into `Err`.
    Refused(ShardError),
}

struct ShardMsg {
    req: ShardReq,
    reply: oneshot::Sender<ShardResp>,
    /// The caller's [`WorkHold`] when the request was sent inside
    /// [`holding`]: kept by the request while it is queued and run, and
    /// dropped by the shard after its reply is handed over or dropped.
    hold: Option<WorkHold>,
}

impl ShardMsg {
    fn new(req: ShardReq, reply: oneshot::Sender<ShardResp>) -> Self {
        Self {
            req,
            reply,
            hold: HOLD.try_with(Arc::clone).ok(),
        }
    }
}

/// What a caller lends the work it starts so that the work keeps it alive:
/// the credit the work was admitted against. Freed with its last clone,
/// wherever that is - the caller, a shard request, a result.
pub(crate) type WorkHold = Arc<dyn std::any::Any + Send + Sync>;

tokio::task_local! {
    static HOLD: WorkHold;
}

/// The hold the calling task's shard requests carry now, if any.
pub(crate) fn current_hold() -> Option<WorkHold> {
    HOLD.try_with(Arc::clone).ok()
}

/// `work`, every shard request it sends carrying `hold` beside the hold
/// already in force: an inner scope adds to what the work holds, it never
/// lets an outer one - a command's admission - go.
pub(crate) async fn holding<F: std::future::Future>(hold: WorkHold, work: F) -> F::Output {
    let hold: WorkHold = match current_hold() {
        Some(outer) => Arc::new((hold, outer)),
        None => hold,
    };
    HOLD.scope(hold, work).await
}

/// `work` made to run as a task of its own, carrying the hold in force
/// where it is made: a spawned task does not inherit the caller's.
pub(crate) fn inheriting<F: std::future::Future>(
    work: F,
) -> impl std::future::Future<Output = F::Output> {
    let hold = current_hold();
    async move {
        match hold {
            Some(hold) => HOLD.scope(hold, work).await,
            None => work.await,
        }
    }
}

/// A value and the hold of the credit it was admitted against. Fields drop
/// in order: the value first, then the hold.
pub(crate) struct Held<T> {
    pub(crate) value: T,
    pub(crate) hold: WorkHold,
}

type VsearchResult = Result<Walked, String>;
type VsearchTask = Box<dyn FnOnce() -> VsearchResult + Send>;

struct VsearchJob {
    task: VsearchTask,
    reply: oneshot::Sender<VsearchResult>,
}

struct VsearchPool {
    sender: Option<std_mpsc::SyncSender<VsearchJob>>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl VsearchPool {
    fn new(workers: usize) -> std::io::Result<Arc<Self>> {
        assert!(workers > 0, "vsearch workers must be positive");
        let (sender, receiver) = std_mpsc::sync_channel::<VsearchJob>(workers);
        let receiver = Arc::new(Mutex::new(receiver));
        let mut handles = Vec::with_capacity(workers);
        for id in 0..workers {
            let receiver = receiver.clone();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("skeg-vsearch-{id}"))
                    .spawn(move || {
                        loop {
                            let job = { receiver.lock().recv() };
                            match job {
                                Ok(job) => {
                                    let _ = job.reply.send((job.task)());
                                }
                                Err(_) => return,
                            }
                        }
                    })?,
            );
        }
        Ok(Arc::new(Self {
            sender: Some(sender),
            handles: Mutex::new(handles),
        }))
    }

    fn submit<F>(&self, task: F) -> Result<oneshot::Receiver<VsearchResult>, &'static str>
    where
        F: FnOnce() -> VsearchResult + Send + 'static,
    {
        let (reply, receive) = oneshot::channel();
        let job = VsearchJob {
            task: Box::new(task),
            reply,
        };
        match self
            .sender
            .as_ref()
            .ok_or("vsearch pool unavailable")?
            .try_send(job)
        {
            Ok(()) => Ok(receive),
            Err(std_mpsc::TrySendError::Full(_)) => Err("vsearch queue is full"),
            Err(std_mpsc::TrySendError::Disconnected(_)) => Err("vsearch pool unavailable"),
        }
    }
}

impl Drop for VsearchPool {
    fn drop(&mut self) {
        self.sender.take();
        for handle in self.handles.get_mut().drain(..) {
            let _ = handle.join();
        }
    }
}

// ── Vector payload sidecar ────────────────────────────────────────────────────
//
// An optional opaque payload blob per vector id, stored in the shard's KV vLog
// (not the index, so the quantized walk stays dense) for free crash-safety and
// recovery. The key is `tenant(16B LE) ++ marker(3B) ++ name ++ id(8B)`: the
// tenant prefix scopes the blob (A's is unreadable by B), the marker keeps it
// clear of user KV keys, and id-last makes the layout injective per (name, id).
/// Pre-generation marker. Read only: a store written before generations
/// existed keeps its blobs here, and the legacy generation is what makes them
/// findable.
const PAYLOAD_MARKER: &[u8; 3] = b"\x00vp";
/// Marker of a blob keyed by incarnation and row version.
const PAYLOAD_MARKER_V2: &[u8; 3] = b"\x00vq";

/// Whether `key` lies in the namespace payload blobs are kept in: bytes
/// 16..19 one of the payload markers, whatever tenant precedes them and
/// whatever follows. No user KV operation creates, overwrites or deletes such
/// a key.
pub(crate) fn is_reserved_key(key: &[u8]) -> bool {
    key.get(16..19)
        .is_some_and(|m| m == PAYLOAD_MARKER || m == PAYLOAD_MARKER_V2)
}

/// The refusal of a user KV write to a reserved key.
pub(crate) fn reserved_key_refused() -> ShardError {
    ShardError::InvalidRequest(
        "ERR the key lies in the reserved payload namespace (bytes 16..19 are a payload \
         marker): no KV command writes or deletes it"
            .to_owned(),
    )
}
/// Payload durability is matched to the VECTOR it annotates. The vector lands in
/// the in-RAM delta + a raw (un-fsync'd) WAL append - i.e. `Relaxed` (survives a
/// process crash via the OS buffer; the durable checkpoint is `consolidate`). So
/// the payload uses `Relaxed` too: `Kernel` here would fsync per blob (a
/// device-wide barrier on macOS, ~7 ms) making the payload STRONGER than its own
/// vector and turning a 100k bulk load into ~13 min (31 s without it). Group
/// commit can't amortise it because VSETs serialise on the per-vindex lock.
///
/// # What that buys, exactly
///
/// A vector and its payload are ONE write, and the WAL record is its commit
/// point. The blob is staged first, at the key of the version the write is
/// about to take, which no live row carries - so it is unreachable until the
/// record lands, and reachable the instant it does.
///
/// **Process death** - a kill, a panic, an OOM - is therefore atomic on the
/// pair WITH NO FSYNC. Both halves are in the kernel; the record either
/// reached the file or it did not, and the blob cannot be read until it does.
/// A restart sees the old row with the old payload, or the new row with the
/// new payload, and never a mixture.
///
/// **Power loss** before a checkpoint can leave either half without the
/// other: the blob and the record are two files, unsynced. A blob alone is
/// unreachable and collected at open. A record alone is a vector whose
/// payload did not survive, and it reads back with no payload. Since keys are
/// versioned, a vector never wears the payload of the value it replaced. A
/// maintenance job runs the value log's barrier before it publishes, so the
/// rows it captured at its begin have their blobs on stable storage first.
/// A row written after the barrier is not covered, even when the
/// publication's WAL rewrite makes its record durable: it keeps the
/// pre-checkpoint contract until the next job.
///
/// See `docs/adr-payload-transaction.md`.
const PAYLOAD_DURABILITY: Durability = Durability::Relaxed;

/// Which INCARNATION of a vindex name a payload blob belongs to.
///
/// A vindex name is reusable: dropping `notes` and creating `notes` again is a
/// perfectly ordinary thing to do, and the blob keys of the two are otherwise
/// identical - same tenant, same name, same ids. The drop sweeps the old
/// blobs, but the sweep is best-effort and runs AFTER the catalogue has
/// already stopped naming the index, so a crash (or a failure) in between
/// leaves blobs that the next incarnation then serves as its own.
///
/// This is the fact that makes the two incarnations different things: minted
/// once by the coordinator at `VINDEX.CREATE`, broadcast to every shard,
/// persisted in the registry, and carried in every blob key.
///
/// [`LEGACY`](IndexGeneration::LEGACY) - zero - is what an index recorded by
/// the older `SVI2` registry reads as. Those keep the pre-generation blob key,
/// so a store written before this existed opens and answers exactly as it did.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct IndexGeneration(u128);

impl IndexGeneration {
    /// An index recorded before generations existed.
    pub const LEGACY: Self = Self(0);

    /// A generation from its raw value.
    #[must_use]
    pub const fn new(v: u128) -> Self {
        Self(v)
    }

    /// The raw value, for encoding.
    #[must_use]
    pub const fn get(self) -> u128 {
        self.0
    }

    /// True for an index that predates generations.
    #[must_use]
    pub const fn is_legacy(self) -> bool {
        self.0 == 0
    }
}

impl std::fmt::Display for IndexGeneration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "g{:032x}", self.0)
    }
}

/// What an index this build takes no writes into is, which decides what an
/// operator can do about it: `skeg convert` reads only the layout 0.7 wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyForm {
    /// Recorded before generations, a flat base and a delta log older than
    /// V3: the layout 0.7 wrote. `skeg convert` converts it.
    Of07,
    /// Recorded before generations, and not in that layout: a generation
    /// slot, a V3 log (a 0.8 build wrote into it) or no log. `skeg convert`
    /// leaves it out.
    Rewritten,
    /// Recorded with a generation, its delta log missing or older than V3:
    /// no row versions. `skeg convert` leaves it out.
    Unversioned,
}

impl LegacyForm {
    /// The form of a copy recorded before generations, from its files' layout:
    /// whether `CURRENT` names a slot, whether its delta log is V3, whether it
    /// has one.
    pub(crate) fn of_legacy(slotted: bool, v3_log: bool, log: bool) -> Self {
        if slotted || v3_log || !log {
            Self::Rewritten
        } else {
            Self::Of07
        }
    }

    /// What the index is, after its name.
    pub(crate) fn what(self) -> &'static str {
        match self {
            Self::Of07 => "was written by an older skeg",
            Self::Rewritten => "predates index generations in a layout 0.7 did not write",
            Self::Unversioned => "has a delta log that records no row versions",
        }
    }

    /// What the operator can do.
    pub(crate) fn remedy(self) -> &'static str {
        match self {
            Self::Of07 => "convert the store offline into a new one with `skeg convert`",
            Self::Rewritten | Self::Unversioned => {
                "`skeg convert` does not read it: load its rows from their source into a new store"
            }
        }
    }
}

/// What an operator can do about copies recorded before generations, every
/// one in the layout 0.7 wrote: `skeg convert` reads them.
macro_rules! convert_remedy {
    () => {
        "a store holding it opens only read-only: convert the store offline into a new one with `skeg convert`"
    };
}
pub(crate) use convert_remedy;

/// What an operator can do about an index recorded before generations. One
/// text for every report that names one: this build opens a store holding
/// such an index only read-only, so no remedy recreates it in that store.
macro_rules! legacy_remedy {
    () => {
        "a store holding it opens only read-only: load its rows from their source into a new store"
    };
}
pub(crate) use legacy_remedy;

/// A generation no earlier incarnation of any name can have used.
///
/// It has one job: differ from the generation of the index this name held
/// before, on this store. The wall clock in nanoseconds does that on its own
/// unless two creates land in the same nanosecond, and the hasher below covers
/// that - `RandomState` is seeded per process and stepped per instance, so two
/// creates in one nanosecond, in one process or in two, do not collide.
///
/// Not a UUID crate and not a counter. A counter would have to be persisted to
/// survive a restart, and a persisted counter that gets rolled back by a crash
/// hands the next incarnation the previous one's namespace - which is the
/// whole failure this exists to prevent.
/// No version is left above the id's: a write cannot be ordered after it.
pub(super) fn last_version_reached(name: &str, id: u64) -> ShardError {
    ShardError::InvalidRequest(format!(
        "ERR row {id} of '{name}' is at the last version there is: no later write can be ordered after it"
    ))
}

fn mint_generation() -> IndexGeneration {
    use std::hash::{BuildHasher, Hasher};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(SEQ.fetch_add(1, Ordering::Relaxed));
    h.write_u128(nanos);
    let v = u128::from(nanos as u64) << 64 | u128::from(h.finish());
    // Zero is the legacy generation and means "recorded before generations
    // existed". A minted one must never be mistaken for it.
    IndexGeneration::new(if v == 0 { 1 } else { v })
}

/// The vLog key holding the payload blob of one COPY of one row:
/// `tenant(16) | marker(3) | generation(16) | name | id(8) | version(8)`.
///
/// Everything but the name is fixed-width, and the name sits between two
/// fixed-width runs, so the layout is injective - no pair of (generation,
/// name, id, version) can spell another pair's key.
///
/// Two facts are in here that the pre-generation key did not carry, and each
/// closes a hole:
///
/// - the GENERATION, so a recreated name does not inherit the blobs of the
///   index it replaced when the drop's sweep did not finish;
/// - the row VERSION, so staging a blob for a write that has not committed
///   yet cannot overwrite the blob of the value it is replacing. That is what
///   makes prepare-before-commit possible at all: the staged blob sits at a
///   key no live row names, and becomes the row's payload at the instant the
///   WAL record for that version lands.
///
/// A legacy-generation index writes here too. What it also does is READ the
/// pre-generation key when this one misses, which is how a store written
/// before any of this keeps answering (see [`read_payload_blob`]).
/// The bytes of a blob key that are not the index name.
pub(crate) const BLOB_KEY_FIXED: usize = 16 + PAYLOAD_MARKER_V2.len() + 16 + 8 + 8;

pub(crate) fn payload_blob_key(
    tenant: u128,
    generation: IndexGeneration,
    name: &str,
    id: u64,
    version: u64,
) -> Vec<u8> {
    let mut k = Vec::with_capacity(BLOB_KEY_FIXED + name.len());
    k.extend_from_slice(&tenant.to_le_bytes());
    k.extend_from_slice(PAYLOAD_MARKER_V2);
    k.extend_from_slice(&generation.get().to_le_bytes());
    k.extend_from_slice(name.as_bytes());
    k.extend_from_slice(&id.to_le_bytes());
    k.extend_from_slice(&version.to_le_bytes());
    k
}

/// Everything the blob key of one vindex is made of except the row.
///
/// Passed around rather than three loose arguments because getting one of them
/// wrong produces a key that reads back empty rather than an error, and an
/// empty payload is exactly the failure these commits exist to remove.
#[derive(Clone, Copy)]
struct BlobScope<'a> {
    tenant: u128,
    generation: IndexGeneration,
    name: &'a str,
}

impl BlobScope<'_> {
    fn key(self, id: u64, version: u64) -> Vec<u8> {
        payload_blob_key(self.tenant, self.generation, self.name, id, version)
    }

    /// The pre-generation key, for an index that predates generations. `None`
    /// for every index created since, which therefore never pays the second
    /// lookup.
    fn legacy_key(self, id: u64) -> Option<Vec<u8>> {
        self.generation
            .is_legacy()
            .then(|| payload_key(self.tenant, self.name, id))
    }
}

/// Read the payload blob of one copy of one row.
///
/// The fallback is the whole compatibility story: an index recorded by the
/// older registry reads as the legacy generation, and its blobs are wherever
/// the previous version left them. An index created since never takes the
/// second lookup, so the common path is one read.
async fn read_payload_blob(
    vlog: &VLog,
    scope: BlobScope<'_>,
    id: u64,
    version: u64,
) -> Result<Option<Bytes>, skeg_core::Error> {
    // A test parks one row's read here to make the others finish first: reads
    // that always complete in the order they started prove nothing about an
    // answer that has to be ordered, nor about what a search holds while one
    // of them is outstanding.
    crate::search_gate_at!(
        crate::failpoint::SearchFailpoint::PayloadReadHolds,
        &id.to_string()
    );
    let store = vlog.tenant(scope.tenant);
    if let Some(blob) = store.get(&scope.key(id, version)).await? {
        return Ok(Some(blob));
    }
    match scope.legacy_key(id) {
        Some(key) => store.get(&key).await,
        None => Ok(None),
    }
}

pub(crate) fn payload_key(tenant: u128, name: &str, id: u64) -> Vec<u8> {
    let mut k = Vec::with_capacity(16 + 3 + name.len() + 8);
    k.extend_from_slice(&tenant.to_le_bytes());
    k.extend_from_slice(PAYLOAD_MARKER);
    k.extend_from_slice(name.as_bytes());
    k.extend_from_slice(&id.to_le_bytes());
    k
}

/// Rebuild a recovered vindex's payload index from its stored blobs, once, the
/// first time a filtered search needs it. Idempotent and tenant-scoped: the
/// query's tenant locates the blobs (a real vindex is single-tenant). Runs the
/// blob reads outside the lock, then populates under it.
async fn ensure_payload_loaded(
    vlog: &VLog,
    vdir: &Path,
    arc: &VectorEntry,
    tenant: u128,
    name: &str,
    allow_cache: bool,
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> Result<bool, String> {
    let (scope_generation, payload_epoch, mut rows) = {
        let g = arc.read_async().await;
        if g.payload_loaded {
            return Ok(false);
        }
        let Some(payload_epoch) = g.payload.epoch() else {
            return Err(format!(
                "payload index rebuild for '{name}' is unavailable after epoch saturation"
            ));
        };
        let rows = live_ids_admitted(&g.backend, memory)
            .map_err(|e| format!("payload index rebuild for '{name}' ran out of memory: {e}"))?;
        (g.generation, payload_epoch, rows)
    };
    let scope = BlobScope {
        tenant,
        generation: scope_generation,
        name,
    };

    // The fast path: the index itself, read back from `payload.idx`. Only the
    // ids the log tail touched since the file was stamped are re-read, because
    // only those can have changed; everything else is answered straight from
    // the file, which is why this does not put the corpus back on the heap.
    if allow_cache && let Some(rec) = vlog.recovered_from() {
        let file_generation = scope.generation.get();
        // Admitted against BEFORE the directory is built, not after: see
        // `peek_directory_heap_bytes`. A cache too large for the budget is
        // refused without a single byte of it landing on the heap -
        // opening and parsing the file FIRST and only then measuring what
        // it built would make a refusal here arrive after the allocation
        // it is meant to prevent.
        if let Some(estimate) = crate::payload_disk::DiskPostings::peek_directory_heap_bytes(
            vdir,
            rec.stamp,
            file_generation,
        ) {
            let mut credit = match memory.try_reserve(Vindex::chunked_memory(estimate)) {
                Ok(r) => Some(r),
                Err(e) => {
                    return Err(format!(
                        "payload index cache for '{name}' ran out of memory: {e}"
                    ));
                }
            };
            // `open` re-validates the header and checks what the peek does
            // not: the body's CRC and the directory's own well-formedness.
            // A refusal here is a file problem - a race with a writer, or
            // damage - not a memory one, so it falls through to the slow
            // rebuild below exactly as an absent or corrupt file always
            // has; the provisional credit is released with it.
            if let Some(disk) =
                crate::payload_disk::DiskPostings::open(vdir, rec.stamp, file_generation)
            {
                let covered = disk.len();
                let mut payload = PayloadIndex::from_disk(disk);
                // Settle the provisional reservation (sized to the raw
                // serialized directory) to the real parsed cost, through
                // the SAME `payload_heap_bytes` every other admission site
                // uses (`try_fold_payload` included), never a second
                // formula - a `BTreeMap`'s own node overhead is not in
                // `dir_len`, so this can still refuse.
                let settle = Vindex::chunked_memory(payload.payload_heap_bytes());
                if let Err(e) = credit
                    .as_mut()
                    .expect("just reserved above, before `open`")
                    .resize(settle)
                {
                    return Err(format!(
                        "payload index cache for '{name}' ran out of memory: {e}"
                    ));
                }
                let mut refreshed = 0usize;
                for &(id, version) in &rows.ids {
                    // The keys the row could be under: its own, and - for an index
                    // that predates generations - the pre-generation one. A tail that
                    // touched EITHER is a tail that changed this row.
                    let keys: Vec<Vec<u8>> = std::iter::once(scope.key(id, version))
                        .chain(scope.legacy_key(id))
                        .collect();
                    if !keys.iter().any(|k| rec.tail_keys.contains(k)) {
                        continue;
                    }
                    refreshed += 1;
                    // The read promised before it is issued, as the slow
                    // rebuild's are, and held until its blob is parsed.
                    let mut found = None;
                    for key in &keys {
                        if let (Some(blob), credit) = read_admitted(vlog, key, memory, name).await?
                        {
                            found = Some((blob, credit));
                            break;
                        }
                    }
                    match found {
                        Some((blob, _read)) => {
                            // One upsert's upper bound at a time, the same admission
                            // shape as the slow rebuild below - a tail refresh this
                            // large is refused before it grows the cache, not after.
                            if let Err(e) =
                                parsed_upsert(&mut payload, &mut credit, memory, id, &blob)
                            {
                                return Err(format!(
                                    "payload index cache refresh for '{name}' ran out of memory: {e}"
                                ));
                            }
                            // The blob, then the credit that covered it.
                            drop(blob);
                            drop(_read);
                        }
                        // Written and then deleted after the stamp: the file may still
                        // list it, so say so explicitly rather than leaving it there.
                        None => {
                            let want = payload
                                .payload_heap_bytes()
                                .saturating_add(PayloadIndex::estimate_shadow_bytes(1));
                            claim_payload(&mut credit, memory, want).map_err(|e| {
                                format!("payload index cache refresh for '{name}' ran out of memory: {e}")
                            })?;
                            payload.remove(id);
                        }
                    }
                }
                // A row deleted after the stamp is no longer live: the loop above,
                // which walks the live rows, never meets it, and the file still
                // lists it. Every id the file lists that the index no longer holds
                // is withdrawn, whatever the log still says about it.
                let t_withdraw = std::time::Instant::now();
                // The live rows sorted in place and searched: no second
                // collection of them beside the admitted one.
                rows.ids.sort_unstable();
                let ids = &rows.ids;
                let live = |id| ids.binary_search_by_key(&id, |&(i, _)| i).is_ok();
                // Counted first, so the list of them and the shadow entries
                // they become are promised before either exists.
                let gone = payload.disk_ids_not_in(live);
                let want = payload
                    .payload_heap_bytes()
                    .saturating_add(gone as u64 * 8)
                    .saturating_add(PayloadIndex::estimate_shadow_bytes(gone as u64));
                claim_payload(&mut credit, memory, want).map_err(|e| {
                    format!("payload index cache for '{name}' ran out of memory: {e}")
                })?;
                let withdrawn = payload.withdraw_disk_ids_not_in(live, gone);
                // What the check costs at open: every cached id visited once.
                let withdraw_us = t_withdraw.elapsed().as_micros();
                drop(rows);
                // Settle before publication, the same way the slow rebuild does: a
                // tail refresh only ever shrinks or holds the directory-sized floor,
                // so this is expected to succeed.
                let want = Vindex::chunked_memory(payload.payload_heap_bytes());
                match &mut credit {
                    Some(reservation) => reservation.resize(want).map_err(|e| {
                        format!("payload index cache for '{name}' ran out of memory: {e}")
                    })?,
                    None if want == 0 => {}
                    None => {
                        credit = Some(memory.try_reserve(want).map_err(|e| {
                            format!("payload index cache for '{name}' ran out of memory: {e}")
                        })?);
                    }
                }
                let mut g = arc.write_async().await;
                if g.payload_loaded {
                    return Ok(false);
                }
                if g.generation != scope_generation || g.payload.epoch() != Some(payload_epoch) {
                    return Err(format!(
                        "payload index rebuild for '{name}' raced a mutation; retry the filtered search"
                    ));
                }
                {
                    g.payload = payload;
                    g.payload_loaded = true;
                    // Move the exact same RAII promise into the vindex, as the fold
                    // and the slow rebuild both do: releasing and reacquiring under
                    // the write lock would leave a window in which another index
                    // takes the budget and this published heap becomes unaccounted.
                    g.payload_memory = credit;
                    skeg_telemetry::add_counter(
                        skeg_telemetry::Counter::PayloadIndexFromDisk,
                        (covered.saturating_sub(refreshed)) as u64,
                    );
                    skeg_telemetry::add_counter(
                        skeg_telemetry::Counter::PayloadIndexRefreshed,
                        refreshed as u64,
                    );
                    tracing::info!(
                        "payload index for '{name}' read from disk: {covered} ids, {refreshed} re-read from the log, \
                         {withdrawn} deleted since ({covered} cached ids checked against the live rows in {withdraw_us} us)"
                    );
                }
                return Ok(false);
            }
        }
    }

    // The persisted cache, when the store recovered from the snapshot it was
    // stamped with. `cached` holds only ids the replayed tail did not touch:
    // anything the tail wrote changed after the stamp, so its cached blob is a
    // dead value and has to come from the vlog. Both conditions must hold; a
    // filtered search served from a stale payload index drops results with no
    // error anywhere, which is far worse than a slow open.
    // Refusing the file is always safe, so this is not an error, but reading
    // the whole log back while a payload.idx sits there unused is the kind of
    // thing that goes unnoticed for months. Absent is normal and says nothing.
    if allow_cache && vdir.join(crate::payload_disk::FILE).exists() {
        tracing::warn!(
            "payload index for '{name}' refused (stale stamp, or damaged); \
             rebuilding from the log"
        );
    }

    // Timed as a maintenance job is, for a reader of the first open.
    let mut rebuild = crate::diag_timing::JobTrace::start("payload-rebuild");
    // Reads in flight, because this path is latency-bound whenever the store is
    // cold.
    //
    // An earlier version read them one at a time, on a measurement that said
    // serial was faster. That measurement was taken in the wrong regime: with
    // the payloads already in page cache a read costs ~1 us, the device is
    // never waited on, and concurrency only adds scheduling. On a cold store
    // the same read costs ~280 us, 212 times more, and a serial loop leaves the
    // disk idle between every one of them. The reads are independent either
    // way, so serialising them buys nothing but that idle time.
    //
    // `get_uncached`: this reads every blob exactly once and keeps the parsed
    // fields in the payload index, so caching the blobs would store a second
    // copy of data we already hold, and past the cache's byte budget it would
    // evict whatever was genuinely hot to do it.
    //
    // Each read is promised before it is issued (see `read_admitted`), and
    // the reader's share travels with the blob it read until the blob has
    // been parsed and let go.
    //
    // The list moves into the stream; `rows`, declared first, keeps its
    // credit until the stream is gone, whether the rebuild ends, fails or is
    // dropped half-way.
    let ids = std::mem::take(&mut rows.ids);
    let mut stream = futures_util::stream::iter(ids.into_iter().map(|(id, version)| {
        let key = scope.key(id, version);
        let legacy = scope.legacy_key(id);
        async move {
            let (read, credit) = match read_admitted(vlog, &key, memory, name).await? {
                (None, _) => match &legacy {
                    Some(k) => read_admitted(vlog, k, memory, name).await?,
                    None => (None, None),
                },
                found => found,
            };
            // One value from here on, the blob first: dropped half-way, as
            // a cancelled rebuild drops it, it is freed before its credit.
            let held = read.map(|blob| (blob, credit));
            #[cfg(test)]
            read_hold::read().await;
            Ok((id, held))
        }
    }))
    .buffer_unordered(PAYLOAD_READ_CONCURRENCY);
    // Built privately, off to the side, rather than into a `Vec<_>` sized to
    // the whole corpus: a store with millions of rows once put every one of
    // their parsed fields on the heap at once here, unbounded and unadmitted,
    // on nothing more than a stale or missing `payload.idx`. Credit is taken
    // from the SAME governor a VSET does, one upsert's upper bound at a time,
    // so a rebuild that would out-grow the budget is refused before it does -
    // never after, and never by evicting something else to make room.
    let mut private = PrivatePayload::default();
    while let Some(next) = futures_util::StreamExt::next(&mut stream).await {
        match next {
            Ok((id, Some(held))) => {
                parsed_upsert(&mut private.index, &mut private.credit, memory, id, &held.0)
                    .map_err(|e| {
                        format!("payload index rebuild for '{name}' ran out of memory: {e}")
                    })?;
                // The blob, then the credit that covered it.
                drop(held);
            }
            Ok((_, None)) => {}
            Err(e) => return Err(e),
        }
    }

    // The row list went with the stream; its credit goes after it.
    drop(stream);
    drop(rows);

    // Settle the private reservation before publication. It starts at a
    // conservative upper bound, so this normally only shrinks; if a future
    // estimator is ever wrong, refusing here leaves the old unloaded index
    // intact instead of publishing bytes the governor did not admit.
    let want = Vindex::chunked_memory(private.index.payload_heap_bytes());
    match &mut private.credit {
        Some(reservation) => reservation
            .resize(want)
            .map_err(|e| format!("payload index rebuild for '{name}' ran out of memory: {e}"))?,
        None if want == 0 => {}
        None => {
            private.credit = Some(memory.try_reserve(want).map_err(|e| {
                format!("payload index rebuild for '{name}' ran out of memory: {e}")
            })?);
        }
    }

    crate::search_gate_at!(
        crate::failpoint::SearchFailpoint::PayloadRebuildBeforePublish,
        name
    );
    let mut g = arc.write_async().await;
    // Re-check under the write lock. `payload_loaded` alone is insufficient:
    // VSET/VDEL update the still-unloaded delta, and replacing it with this
    // private rebuild would lose that committed mutation.
    if g.payload_loaded {
        return Ok(false);
    }
    if g.generation != scope_generation || g.payload.epoch() != Some(payload_epoch) {
        return Err(format!(
            "payload index rebuild for '{name}' raced a mutation; retry the filtered search"
        ));
    }
    // The index first: the one it replaces is freed while that one's
    // promise is still held, and only then is the promise replaced.
    g.payload = private.index;
    g.payload_loaded = true;
    // Move the exact same RAII promise into the vindex. Releasing it and
    // reacquiring under the write lock leaves a window in which another index
    // can take the budget and this published heap becomes unaccounted.
    g.payload_memory = private.credit;
    debug_assert_eq!(
        Vindex::reservation_bytes(&g.payload_memory),
        want,
        "the transferred payload reservation must cover the published delta"
    );
    skeg_telemetry::tick_counter(skeg_telemetry::Counter::PayloadIndexRebuilds);
    rebuild.finished();
    rebuild.end("ran");
    Ok(true)
}

/// A test seam on the payload rebuild's reads: each one, its blob in hand,
/// waits until `n` of them are, so the reads in flight hold their blobs at
/// once whatever the backend's latency. Set only by a test running alone in a
/// child process; zero, the default, holds nothing.
#[cfg(test)]
pub(super) mod read_hold {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    static UNTIL: AtomicUsize = AtomicUsize::new(0);
    static READ: AtomicUsize = AtomicUsize::new(0);

    pub(in crate::shard) fn hold_until(n: usize) {
        READ.store(0, SeqCst);
        UNTIL.store(n, SeqCst);
    }

    pub(in crate::shard) async fn read() {
        if UNTIL.load(SeqCst) == 0 {
            return;
        }
        READ.fetch_add(1, SeqCst);
        while READ.load(SeqCst) < UNTIL.load(SeqCst) {
            tokio::task::yield_now().await;
        }
    }
}

/// `key`'s blob from the log, each share of the read promised before it is
/// issued: the job's buffer (the record as stored) on credit that travels
/// with the job, which runs to its end even when nobody awaits it; the
/// reader's copy of the record and of the value taken out of it on credit
/// returned beside the blob, to be let go after it. An absent key reads and
/// promises nothing.
async fn read_admitted(
    vlog: &VLog,
    key: &[u8],
    memory: &Arc<crate::memory::MemoryGovernor>,
    name: &str,
) -> Result<
    (
        Option<bytes::Bytes>,
        Option<crate::memory::MemoryReservation>,
    ),
    String,
> {
    let Some(record) = vlog.record_bytes(key) else {
        return Ok((None, None));
    };
    let refused = |e| format!("payload index rebuild for '{name}' ran out of memory: {e}");
    let reader = memory.try_reserve(2 * record).map_err(refused)?;
    let job = memory.try_reserve(record).map_err(refused)?;
    let blob = vlog
        .get_uncached_holding(key, Box::new(job))
        .await
        .map_err(|e| format!("payload index rebuild failed: {e}"))?;
    Ok((blob, Some(reader)))
}

/// What `parse_fields` allocates for a blob of `len` bytes, at most: one
/// field per two bytes (`k=` is the shortest token), the collected list at
/// up to three times its entries while it grows, and every name and keyword
/// copied out of the blob.
fn parsed_bytes_bound(len: usize) -> u64 {
    (3 * (len / 2 + 1) * std::mem::size_of::<(String, crate::payload::Value)>() + len) as u64
}

/// Bring `credit` to `want`, chunked: grown, shrunk or taken.
fn claim_payload(
    credit: &mut Option<crate::memory::MemoryReservation>,
    memory: &Arc<crate::memory::MemoryGovernor>,
    want: u64,
) -> Result<(), crate::memory::MemoryRejected> {
    let need = Vindex::chunked_memory(want);
    match credit {
        Some(r) if r.bytes() == need => Ok(()),
        Some(r) => r.resize(need),
        None => {
            *credit = Some(memory.try_reserve(need)?);
            Ok(())
        }
    }
}

/// `blob`'s fields into `payload` as `id`'s, each step promised before it
/// allocates: the parse's output (bounded by the blob), then the upsert's
/// growth (bounded by what the parse returned), the output still held.
fn parsed_upsert(
    payload: &mut PayloadIndex,
    credit: &mut Option<crate::memory::MemoryReservation>,
    memory: &Arc<crate::memory::MemoryGovernor>,
    id: u64,
    blob: &[u8],
) -> Result<(), crate::memory::MemoryRejected> {
    let parsed = parsed_bytes_bound(blob.len());
    claim_payload(
        credit,
        memory,
        payload.payload_heap_bytes().saturating_add(parsed),
    )?;
    let fields = parse_fields(blob);
    let grows = PayloadIndex::estimate_upsert_bytes(&fields);
    claim_payload(
        credit,
        memory,
        payload
            .payload_heap_bytes()
            .saturating_add(parsed)
            .saturating_add(grows),
    )?;
    payload.upsert(id, fields);
    Ok(())
}

/// A payload index built off to the side and the credit that covers it: one
/// value, the index declared first, so on any way out before publication -
/// refused, raced, failed or dropped half-way - its heap is freed before its
/// credit goes back.
#[derive(Default)]
struct PrivatePayload {
    index: PayloadIndex,
    credit: Option<crate::memory::MemoryReservation>,
}

/// The live rows a payload load walks, and the credit they were listed on:
/// one value, so the list cannot outlive its promise or the promise its list,
/// on any way out. The list is declared first, so it is freed first.
struct AdmittedRows {
    ids: Vec<(u64, u64)>,
    _credit: crate::memory::MemoryReservation,
}

/// The rows a payload load walks: every live id with its version, listed on
/// credit taken before the list exists. The walk's length bounds the live
/// count, so the list is sized once and never grows; the window it is read
/// through is fixed.
fn live_ids_admitted(
    backend: &VectorBackend,
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> Result<AdmittedRows, crate::memory::MemoryRejected> {
    const WINDOW: usize = 4096;
    let mut window = Vec::new();
    let len = backend.live_window(0, 0, &mut window).len;
    let bytes = len * std::mem::size_of::<(u64, u64)>()
        + WINDOW * std::mem::size_of::<(usize, u64, VectorVersion)>();
    let credit = memory.try_reserve(bytes as u64)?;
    let mut ids = Vec::with_capacity(len);
    window.reserve_exact(WINDOW);
    let mut from = 0;
    loop {
        window.clear();
        let w = backend.live_window(from, WINDOW, &mut window);
        ids.extend(window.iter().map(|&(_, id, v)| (id, v.get())));
        if w.next >= w.len || w.next == from {
            break;
        }
        from = w.next;
    }
    Ok(AdmittedRows {
        ids,
        _credit: credit,
    })
}

/// Snapshot the vindex map as owned handles.
///
/// Both callers below await while working on each vindex, and the map lives
/// behind a lock that must not be held across an await. The clone is a name
/// and an `Arc` per vindex, taken once.
/// The names of the resident indexes, for a sweep that resolves each entry
/// as it gets to it and lets the clone go before the next. A sweep that
/// cloned every entry up front held them all for its whole duration, and an
/// eviction - which succeeds only when no clone is held - answered Busy for
/// every index on the shard while any one of them was being worked on.
fn vindex_names(vindexes: &RwLock<VindexSet>) -> Vec<String> {
    vindexes.read().keys().cloned().collect()
}

/// One resident entry by name, or `None` if it went away since the sweep
/// listed it.
fn vindex_entry(vindexes: &RwLock<VindexSet>, scoped: &str) -> Option<VectorEntry> {
    vindexes.read().get(scoped).cloned()
}

/// Write the vlog snapshot, then a payload index per vindex stamped with the
/// position that snapshot covers.
///
/// The two must carry the same stamp, which is why they are written together
/// here rather than on their own schedules: the stamp is the only thing that
/// tells the next open whether the cached payloads still describe the log it
/// recovered from.
///
/// Writing the cache is best effort. It is an optimisation for the next open,
/// so a failure is logged and the store carries on; the worst outcome is a slow
/// warm, and the snapshot itself has already succeeded by then.
/// What a periodic pass already did for one vindex's `payload.idx`: the log
/// stamp it was written at, the incarnation and epoch it DESCRIBES, and
/// whether the fold that adopts it has happened.
///
/// The last field is why this is a struct and not just a stamp.
/// Writing the file and adopting it are two steps that can fail
/// independently - the adoption needs credit the writing does not - and a
/// memo that records only the write makes a refused fold indistinguishable
/// from a finished one, so it is never retried. The two kept apart, a pass
/// that finds room again adopts the file already on disk without rewriting
/// it, and the epoch recorded here is what that retry is held to.
#[derive(Clone, Copy)]
struct PayloadMemo {
    /// The stamp of the file written, `None` while none is: a fold refused
    /// before its first write is remembered for its streak alone.
    stamp: Option<(u64, u64)>,
    /// The incarnation all of this is about: another one starts afresh.
    generation: u128,
    epoch: u64,
    adopted: bool,
    /// Consecutive passes that refused this incarnation's fold.
    refusals: u32,
    /// Why the last of them refused it.
    last_refusal: Option<FoldRefusal>,
}

/// Why an owed payload fold did not happen on a pass. Three are governor
/// credit (not disk space), one a race, one a file that does not read back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FoldRefusal {
    /// No credit for writing the file.
    WriteRoom,
    /// No credit for the candidate, admitted on its estimate.
    CandidateCredit,
    /// No credit for the parsed candidate's growth past its estimate.
    CandidateGrowth,
    /// The index moved since the file was written.
    Stale,
    /// The written file has no readable header or does not open.
    Unreadable,
}

impl FoldRefusal {
    fn counter(self) -> skeg_telemetry::Counter {
        use skeg_telemetry::Counter;
        match self {
            Self::WriteRoom => Counter::PayloadFoldRefusedWriteRoom,
            Self::CandidateCredit => Counter::PayloadFoldRefusedCandidateCredit,
            Self::CandidateGrowth => Counter::PayloadFoldRefusedCandidateGrowth,
            Self::Stale => Counter::PayloadFoldRefusedStale,
            Self::Unreadable => Counter::PayloadFoldRefusedUnreadable,
        }
    }
}

/// Consecutive refusals of one incarnation's fold after which it says so,
/// once. It is still tried every pass.
const FOLD_REFUSALS_BEFORE_WARN: u32 = 8;

/// Count a pass that refused `scoped`'s fold for `why`: its reason's counter,
/// and the streak of the incarnation `generation`, said once at the limit.
fn refuse_fold(
    written: &mut HashMap<String, PayloadMemo>,
    shard_id: usize,
    scoped: &str,
    generation: u128,
    why: FoldRefusal,
) {
    skeg_telemetry::tick_counter(why.counter());
    let fresh = PayloadMemo {
        stamp: None,
        generation,
        epoch: 0,
        adopted: false,
        refusals: 0,
        last_refusal: None,
    };
    let memo = written.entry(scoped.to_owned()).or_insert(fresh);
    if memo.generation != generation {
        *memo = fresh;
    }
    memo.refusals = memo.refusals.saturating_add(1);
    memo.last_refusal = Some(why);
    if memo.refusals == FOLD_REFUSALS_BEFORE_WARN {
        tracing::warn!(
            "shard {shard_id}: payload fold for '{scoped}' refused {} passes in a row, last: {why:?}; still tried every pass",
            memo.refusals
        );
    }
}

/// The snapshot owed after a segment was retired: wait out `delay`, then write,
/// trying again while it does not take. Returns the passes made, `0` if the
/// shard stopped first.
///
/// A pass counts as taken when the snapshot is current or a newer one was
/// written, since writes that arrive during the pass make the file stale again
/// without the pass having failed.
async fn snapshot_after_retirement(
    vlog: &VLog,
    vindexes: &RwLock<VindexSet>,
    dir: &Path,
    shard_id: usize,
    written: &mut HashMap<String, PayloadMemo>,
    delay: Duration,
    stop: &mut tokio::sync::watch::Receiver<bool>,
) -> u32 {
    for attempt in 1..=RETIRED_SNAPSHOT_ATTEMPTS {
        tokio::select! {
            () = tokio::time::sleep(delay) => {}
            _ = stop.changed() => return 0,
        }
        let before = vlog.last_snapshot_stamp();
        snapshot_and_payload_indexes(vlog, vindexes, dir, shard_id, written, false).await;
        if vlog.snapshot_is_current() || vlog.last_snapshot_stamp() != before {
            return attempt;
        }
    }
    RETIRED_SNAPSHOT_ATTEMPTS
}

async fn snapshot_and_payload_indexes(
    vlog: &VLog,
    vindexes: &RwLock<VindexSet>,
    dir: &Path,
    shard_id: usize,
    written: &mut HashMap<String, PayloadMemo>,
    force: bool,
) {
    // `force` is about the log. An explicit request always writes it; the
    // periodic pass asks first, because
    // a store being read and not written would otherwise rewrite the same file
    // every interval and on a large index that file is not cheap.
    //
    // "The log is already saved" is not "the work is done": a payload index
    // that failed last time, or one loaded since, is still owed a write, and
    // the stamp it belongs to is the one the saved snapshot covers. Returning
    // here left those pending for as long as nobody wrote a key.
    let written_now = if force {
        vlog.write_snapshot().await.map(Some)
    } else {
        vlog.write_snapshot_if_changed().await
    };
    let stamp = match written_now {
        Ok(Some(s)) => s,
        Ok(None) => match vlog.last_snapshot_stamp() {
            Some(s) => s,
            // Nothing has ever been snapshotted, so there is no position to
            // stamp a payload index with.
            None => return,
        },
        Err(e) => {
            error!("shard {shard_id}: snapshot failed: {e}");
            return;
        }
    };
    for scoped in vindex_names(vindexes) {
        let Some(arc) = vindex_entry(vindexes, &scoped) else {
            continue;
        };
        // Built from the in-memory index, not by reading the blobs back. A
        // rebuild-from-log here would repeat the whole open-time read storm on
        // a server that is serving traffic, every snapshot interval, which is
        // a worse problem than the one this file solves. The index already
        // holds everything, and `field_blob` returns it in the form the parser
        // accepts.
        //
        // An index that was never loaded has nothing to persist, and writing
        // an empty file for it would look like "this vindex has no payloads"
        // at the next open. Skip it instead.
        // Nothing was appended since the last write, so the stamp is the same
        // and the file would come out byte for byte identical. On a store that
        // is only being read, snapshots keep firing and rewriting hundreds of
        // megabytes for no reason; the stamp is exactly the signal that says
        // so, because it only moves when the log does.
        // Already on disk at this exact position AND already adopted, so the
        // file would come out byte for byte identical and there is no fold
        // left owed. What makes a forced request rewrite it is that it brings
        // no memo: `force` decides whether the LOG is written, and the memo
        // decides which payload indexes are.
        //
        // Persisting and adopting are two facts, and the memo keeps them
        // apart: a fold refused for want of credit leaves a perfectly good
        // file on disk with the delta still resident, and this pass must be
        // able to retry the ADOPTION without rewriting a byte. Keyed on the
        // stamp alone, a refusal stayed refused until something moved the
        // log - which on a store under memory pressure is exactly when the
        // release the fold exists for matters most.
        let memo = written
            .get(&scoped)
            .copied()
            .filter(|m| m.stamp == Some(stamp));
        let (vdir, persisted, generation, epoch_before) = {
            let g = arc.read_async().await;
            if !g.payload_loaded {
                continue;
            }
            // An ephemeral index writes to scratch: the file is a memory
            // optimisation for the run it is warm in, and there is no next
            // open that could read it.
            let vdir = payload_dir(dir, &scoped, g.persistence);
            let generation = g.generation.get();
            let Some(epoch_before) = g.payload.epoch() else {
                tracing::warn!(
                    "shard {shard_id}: payload fold for '{scoped}' is disabled after epoch saturation"
                );
                continue;
            };
            // Done only for the file of THIS incarnation at THIS epoch: an
            // index created again, or written to, under a stamp the log has
            // not moved past still owes its fold.
            let current = |m: &PayloadMemo| m.generation == generation && m.epoch == epoch_before;
            if memo.is_some_and(|m| m.adopted && current(&m)) {
                continue;
            }
            // A retry adopts the file already written, so it must be held to
            // the incarnation and epoch that file DESCRIBES - the ones
            // recorded when it was written, never today's, which would make
            // the staleness check vacuous and adopt a file that a write in
            // between has already overtaken. When they no longer match, the
            // content moved: rewrite it here rather than retry an obsolete
            // candidate, which is one write on a real change, not a rewrite
            // of identical bytes every tick.
            match memo {
                Some(m) if current(&m) => (vdir, None, generation, epoch_before),
                _ => {
                    // What the write allocates, promised before any of it
                    // exists and held until it returns. Refused, the write
                    // waits for a later tick: no file, the live promise
                    // untouched, the refusal counted.
                    let bound = g.payload.persist_bytes_bound();
                    let Ok(writing) = g.governor.try_reserve(bound) else {
                        tracing::debug!(
                            "shard {shard_id}: payload fold for '{scoped}' deferred: its write needs {bound} bytes"
                        );
                        refuse_fold(
                            written,
                            shard_id,
                            &scoped,
                            generation,
                            FoldRefusal::WriteRoom,
                        );
                        continue;
                    };
                    let persisted = g.payload.persist(&vdir, stamp, generation);
                    drop(writing);
                    (vdir, Some(persisted), generation, epoch_before)
                }
            }
        };
        match persisted.unwrap_or(Ok(())) {
            Ok(()) => {
                // A new file does not end the streak: only an adoption does.
                let (refusals, last_refusal) = written
                    .get(&scoped)
                    .filter(|m| m.generation == generation)
                    .map_or((0, None), |m| (m.refusals, m.last_refusal));
                written.insert(
                    scoped.clone(),
                    PayloadMemo {
                        stamp: Some(stamp),
                        generation,
                        epoch: epoch_before,
                        adopted: false,
                        refusals,
                        last_refusal,
                    },
                );
                // Fold: free the mutable heap the delta was holding by
                // swapping it for the file just written, mapped rather
                // than parsed. Gated on nothing having mutated the index
                // since the read lock above was released - a write that
                // already committed must never vanish from postings a
                // filtered search relies on, so a swap that cannot prove
                // that is skipped, not risked. The file stays on disk
                // either way: a skipped swap still leaves it as a warm-start
                // candidate for the next open or the next successful fold.
                // Admitted against a safe upper bound on the parsed
                // directory's heap cost, see
                // `DiskPostings::peek_directory_heap_bytes` - BEFORE the
                // file is opened: `try_fold_payload` still settles to the
                // exact real size once it has actually parsed the
                // candidate, but this is what stops one too large for the
                // budget from ever being built in the first place, the
                // same fix `ensure_payload_loaded`'s fast path needed for
                // the same reason.
                let Some(estimate) = crate::payload_disk::DiskPostings::peek_directory_heap_bytes(
                    &vdir, stamp, generation,
                ) else {
                    refuse_fold(
                        written,
                        shard_id,
                        &scoped,
                        generation,
                        FoldRefusal::Unreadable,
                    );
                    continue;
                };
                {
                    crate::search_gate_at!(
                        crate::failpoint::SearchFailpoint::PayloadFoldBeforeSwap,
                        &scoped
                    );
                    // The candidate's own credit, taken before `open`
                    // parses anything and separate from the live index's:
                    // the live promise is never reduced to make room for a
                    // candidate, so a refusal below releases only the
                    // candidate's own and the live index is never left
                    // needing to re-buy room another index may have taken
                    // in the meantime.
                    //
                    // Refused outright rather than waited on. Holding this
                    // index's memory while blocking for room another holder
                    // must release first is how a fold would deadlock
                    // against a peer doing the same; a skipped fold costs
                    // one interval and leaves the file on disk as a
                    // warm-start candidate - and, with the memo above
                    // recording it as unadopted, a pass that finds room
                    // again retries the adoption on that same file.
                    let governor = arc.read_async().await.governor.clone();
                    let Ok(candidate_credit) =
                        governor.try_reserve(Vindex::chunked_memory(estimate))
                    else {
                        refuse_fold(
                            written,
                            shard_id,
                            &scoped,
                            generation,
                            FoldRefusal::CandidateCredit,
                        );
                        continue;
                    };
                    let Some(disk) =
                        crate::payload_disk::DiskPostings::open(&vdir, stamp, generation)
                    else {
                        refuse_fold(
                            written,
                            shard_id,
                            &scoped,
                            generation,
                            FoldRefusal::Unreadable,
                        );
                        continue;
                    };
                    // The adopted index's epoch, read under the swap's own
                    // lock: the swapped-in payload counts its epoch afresh,
                    // so the memo's pre-fold epoch would match a later write.
                    let (folded, adopted_epoch) = {
                        let mut g = arc.write_async().await;
                        let folded =
                            g.try_fold_payload(generation, epoch_before, disk, candidate_credit);
                        (folded, g.payload.epoch())
                    };
                    match folded {
                        Ok(()) => {
                            if let Some(memo) = written.get_mut(&scoped) {
                                memo.adopted = true;
                                memo.epoch = adopted_epoch.unwrap_or(u64::MAX);
                                memo.refusals = 0;
                                memo.last_refusal = None;
                            }
                        }
                        Err(why) => refuse_fold(written, shard_id, &scoped, generation, why),
                    }
                }
            }
            Err(e) => {
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::PayloadIndexWriteFailures);
                tracing::warn!(
                    "shard {shard_id}: writing payload index for '{scoped}' failed: {e}"
                );
            }
        }
    }
}

/// Load every recovered vindex's payload index before the shard reports ready.
///
/// The rebuild reads each live id's payload blob, and deferring it to the first
/// filtered search put the whole cost on one user's query: measured 5.2s
/// against 6ms for every search after it, on 223k vectors. The readiness
/// barrier already waits for recovery, so this belongs there.
///
/// Best effort by design: a vindex that cannot be warmed is logged and left
/// alone, and it still loads lazily on its first filtered search. Readiness
/// must not hinge on an optimisation.
/// Returns whether any vindex had to be rebuilt from the log rather than read
/// from its file, which is what makes persisting it straight afterwards worth
/// the write.
async fn warm_payload_indexes(
    vlog: &VLog,
    vindexes: &RwLock<VindexSet>,
    dir: &Path,
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> bool {
    let mut rebuilt_any = false;
    for scoped in vindex_names(vindexes) {
        let Some(arc) = vindex_entry(vindexes, &scoped) else {
            continue;
        };
        // The scoped name, not the bare index name: the query path builds its
        // payload keys from what `get_or_reopen` was given, which is scoped.
        // Warming with the bare name would build different keys, find nothing,
        // and still mark the index loaded, leaving every filtered search for
        // that tenant silently empty. Only tenant 0 makes the two the same,
        // which is exactly why this hid.
        let (tenant, _) = unscope_key(&scoped);
        let n = arc.with_read(|idx| idx.backend.live_ids().len()).await;
        let t0 = std::time::Instant::now();
        // Durable by construction: an ephemeral index does not survive the
        // restart this warm-up is part of, so nothing here is ever asked to
        // warm one, and its scratch is gone before this runs.
        let vdir = payload_dir(dir, &scoped, Persistence::Durable);
        // `true` only here. This runs inside the readiness barrier, before the
        // shard has served anything, so the store is still exactly where
        // recovery left it and `tail_keys` describes every change since the
        // stamp. A vindex reopened later, after an eviction, is a different
        // situation: hours of writes may have landed that no tail records, so
        // it rebuilds from the log and the cache is not consulted.
        match ensure_payload_loaded(vlog, &vdir, &arc, tenant, &scoped, true, memory).await {
            Ok(rebuilt) => rebuilt_any |= rebuilt,
            Err(e) => {
                tracing::warn!("warming payload index for vindex '{scoped}' failed: {e}");
                continue;
            }
        }
        // Logged because this is now a visible share of open time, and an
        // operator staring at a slow start should not have to guess which
        // part of it is this.
        tracing::info!(
            "warmed payload index for vindex '{scoped}': {n} vectors in {:?}",
            t0.elapsed()
        );
    }
    rebuilt_any
}

/// Run a VSEARCH against one vindex: exact brute-force over a filter's matching
/// ids, or the ANN walk when there is no filter. Shared by the inline and
/// worker-pool paths; the caller holds the vindex write lock.
/// One shard's search of `idx`: its hits `(id, score, version)`, each with
/// the version of the row the score was taken from, and the identity of the
/// copy that answered, all read under the guard the walk scored under.
type Walked = (
    Vec<(u64, f32, u64)>,
    ShardSearchStats,
    IndexGeneration,
    IndexIdentity,
);

fn search_vindex(
    idx: &mut Vindex,
    name: &str,
    query: &[f32],
    k: usize,
    l_search: u32,
    filter: &Option<Filter>,
    authority: Option<&Authority>,
) -> Result<Walked, String> {
    let _cpu = fold_pace::SearchCpu::start();
    if idx.backend.dim() != query.len() {
        return Err(ShardError::DimMismatch {
            index: name.to_owned(),
            expected: idx.backend.dim(),
            got: query.len(),
        }
        .to_string());
    }
    let (k_used, l_clamped) = VectorBackend::clamp_search(k, l_search);
    let (backend, l_index) = match &idx.backend {
        VectorBackend::Flat(_) => (SearchBackend::Flat, 0),
        VectorBackend::Disk(i) => (SearchBackend::Disk, i.l_search() as u32),
    };
    let mut stats = ShardSearchStats {
        kind: idx.kind,
        backend,
        l_index,
        l_used: None,
        k_used,
        rows: idx.backend.len() as u64,
        engine: None,
        payload_index_ns: None,
        filter: None,
        payload_ns: None,
    };
    if k_used == 0 {
        // Nothing to return: no match set is built and no backend is
        // asked, and the stats say nothing ran.
        return Ok((Vec::new(), stats, idx.generation, idx.identity()));
    }
    let (hits, engine) = if let Some(f) = filter {
        let t0 = std::time::Instant::now();
        let mut s = f.evaluate(&idx.payload);
        // A copy that may not answer is not a candidate, even when it is
        // the only row the filter matches.
        if let Some(a) = authority {
            let backend = &idx.backend;
            s.retain(|&id| a.admits(name, id, backend.version_of(id)));
        }
        stats.filter = Some(FilterStats {
            matched: s.len() as u64,
            eval_ns: t0.elapsed().as_nanos() as u64,
        });
        idx.backend
            .filtered_search(query, k, l_search, &s)
            .map_err(|e| format!("vsearch failed: {e}"))?
    } else {
        let exclude = |id: u64, version: skeg_vector::VectorVersion| {
            authority.is_some_and(|a| !a.admits(name, id, version))
        };
        idx.backend
            .search(
                query,
                k,
                l_search,
                authority.map(|_| &exclude as skeg_vector::Exclude<'_>),
            )
            .map_err(|e| format!("vsearch failed: {e}"))?
    };
    // Only a walk uses an L; the engine says which one it resolved to,
    // and the request-side clamp is visible from `l_clamped`. A scan, a
    // route or a flat index claims none.
    stats.l_used = engine
        .filter(|e| e.plan == skeg_vector::SearchPlan::Walk)
        .map(|e| e.l_effective as u32);
    debug_assert!(
        stats
            .l_used
            .is_none_or(|l| l == if l_clamped == 0 { l_index } else { l_clamped }),
        "the engine's L is the request's after the clamp"
    );
    stats.engine = engine;
    let hits = hits
        .into_iter()
        .map(|(id, score)| (id, score, idx.backend.version_of(id).get()))
        .collect();
    Ok((hits, stats, idx.generation, idx.identity()))
}

/// The owner of a payload's `Bytes` in an answer: the blob and the credit of
/// its bytes. Fields drop in order, the bytes first and the credit second, so
/// wherever the last reference to the payload ends - placed in an answer, cut
/// by the merge, written, failed, cancelled - the credit outlives the bytes
/// and never them.
struct Charged {
    bytes: Bytes,
    _credit: Arc<crate::memory::MemoryReservation>,
}

impl AsRef<[u8]> for Charged {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

/// Test probe: for every payload freed, its governor, its length and what
/// that governor held at that moment, its own credit still included.
#[cfg(test)]
pub(crate) static CHARGED_DROPS: parking_lot::Mutex<Vec<(usize, usize, u64)>> =
    parking_lot::Mutex::new(Vec::new());

#[cfg(test)]
impl Drop for Charged {
    fn drop(&mut self) {
        let governor = self._credit.governor();
        CHARGED_DROPS.lock().push((
            Arc::as_ptr(governor) as usize,
            self.bytes.len(),
            governor.reserved_bytes(),
        ));
    }
}

/// `blob` owning `credit`: the same bytes, no copy, whose last reference
/// frees the bytes first and the credit second, wherever it ends.
pub(crate) fn charged(blob: Bytes, credit: crate::memory::MemoryReservation) -> Bytes {
    charged_shared(blob, Arc::new(credit))
}

/// [`charged`] with a credit the read that produced `blob` shares until it
/// ends.
fn charged_shared(blob: Bytes, credit: Arc<crate::memory::MemoryReservation>) -> Bytes {
    Bytes::from_owner(Charged {
        bytes: blob,
        _credit: credit,
    })
}

/// What a payload search allocates per hit past the payload's own bytes:
/// its entry in the attach and in the shard's reply, and the payload's
/// owner with its shared credit. A read's job is on a credit of its own
/// (`payload_budget::READ_JOB`), held by the job.
const HIT_OVERHEAD: u64 = (std::mem::size_of::<(u64, f32, u64, Option<Bytes>)>()
    + std::mem::size_of::<VsearchHit>()
    + std::mem::size_of::<Charged>()
    + 64
    + 32) as u64;

/// The reorder map's room per entry of the window.
const REORDER_SLOT: u64 = 128;

/// A task of the overlapped reads, past the read future it holds.
const TASK_OVERHEAD: u64 = 64;

/// What happened to a payload read, for the tests that watch the moment a
/// read starts: its credit refused, the value-log read begun, or ended.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadEvent {
    Refused,
    Started,
    Ended,
}

/// Test probe: every payload read's events, by row id, in the order they
/// happened.
#[cfg(test)]
pub(crate) static READ_EVENTS: parking_lot::Mutex<Vec<(u64, ReadEvent)>> =
    parking_lot::Mutex::new(Vec::new());

#[cfg(test)]
fn read_event(id: u64, event: ReadEvent) {
    READ_EVENTS.lock().push((id, event));
}

/// A refusal of the credit a payload read or its containers need: the
/// whole search is refused with it.
fn refused_for_memory(e: crate::memory::MemoryRejected) -> ShardError {
    ShardError::Admission(crate::admission::AdmissionError::MemoryAtRead(e))
}

/// Attach each hit's stored payload when `want_payload`, else leave it `None`.
/// Shared by the inline and worker-pool VSEARCH paths. Payloads ride as `Bytes`
/// (refcounted vLog reads) so no blob is copied on the way to the response.
///
/// Every payload carries its own credit on `governor` (see [`Charged`]), and
/// the containers the attach allocates are on the returned overhead credit,
/// reserved before they exist. A credit the governor refuses refuses the
/// whole search: no partial answer.
///
/// The reads overlap, within the read slots of [`payload_budget`]: waiting
/// for each blob before asking for the next would be `k` round trips to the
/// value log for `k` independent reads. They may complete in any order; the
/// answer is in the order of the hits either way.
///
/// The keys are built from the same `scope` - the tenant and the generation
/// captured under the guard that produced the hits - and each hit's own
/// version. An index that changes underneath answers with nothing for that id,
/// never with another incarnation's blob.
///
/// Each hit's version comes back WITH its blob rather than being zipped back
/// on by position afterwards. The two are the same list in the same order, so
/// a zip would be correct, but correct by a coincidence of ordering that
/// nothing checks, in the one function whose job is to let the reads finish
/// in any order they like.
#[allow(clippy::type_complexity)]
async fn attach_payloads(
    vlog: &VLog,
    scope: BlobScope<'_>,
    hits: Vec<(u64, f32, u64)>,
    want_payload: bool,
    wanted: Option<&tokio::sync::oneshot::Sender<ShardResp>>,
    governor: &Arc<crate::memory::MemoryGovernor>,
) -> Result<
    (
        Vec<(u64, f32, u64, Option<Bytes>)>,
        Option<crate::memory::MemoryReservation>,
    ),
    ShardError,
> {
    if !want_payload {
        return Ok((
            hits.into_iter()
                .map(|(id, score, version)| (id, score, version, None))
                .collect(),
            None,
        ));
    }
    let containers = (hits.len() as u64)
        .checked_mul(HIT_OVERHEAD)
        .and_then(|h| h.checked_add(LOOKAHEAD as u64 * REORDER_SLOT))
        .ok_or_else(|| {
            refused_for_memory(crate::memory::MemoryRejected::ArithmeticOverflow {
                requested: u64::MAX,
            })
        })?;
    let mut overhead = governor
        .try_reserve(containers)
        .map_err(refused_for_memory)?;
    let mut out: Vec<(u64, f32, u64, Option<Bytes>)> = Vec::with_capacity(hits.len());
    // Reads that the page cache answers cost less than the machinery to
    // overlap them - about 0,15 us against 0,6 for admission, a place in the
    // pipeline and its accounting - so the first of them are read plainly,
    // and the overlap starts at the first pair of reads slow enough to hide
    // another behind them. They are admitted the same way either way.
    let mut read_at = 0;
    let mut slow = 0;
    while read_at < hits.len() {
        abandoned(wanted)?;
        let (id, score, version) = hits[read_at];
        let started = std::time::Instant::now();
        let blob = read_payload_admitted(vlog, scope, id, version, governor).await?;
        let took = started.elapsed();
        out.push((id, score, version, blob));
        read_at += 1;
        // Two in a row, because one is not evidence: the first read of a
        // search pays for whatever the search itself left cold, and turning
        // the pipeline on for that one sample costs every cached read after
        // it - 50 us became 74 on a search whose blobs were all in memory.
        slow = if took > CHEAP_READ { slow + 1 } else { 0 };
        if slow == 2 {
            break;
        }
    }
    if read_at < hits.len() {
        attach_overlapped(
            vlog,
            scope,
            &hits[read_at..],
            &mut out,
            wanted,
            governor,
            &mut overhead,
        )
        .await?;
    }
    Ok((out, Some(overhead)))
}

/// Whether the answer still has somewhere to go.
///
/// A search whose caller hit its deadline, or whose task was dropped, has let
/// go of the channel this reply travels on. The reads already in flight run to
/// their end - a queued read is not cancellable and its admission says so -
/// but no further read is STARTED for an answer nobody is waiting for.
fn abandoned(wanted: Option<&tokio::sync::oneshot::Sender<ShardResp>>) -> Result<(), ShardError> {
    match wanted {
        Some(reply) if reply.is_closed() => Err(ShardError::Storage(
            "vsearch abandoned by its caller".to_owned(),
        )),
        _ => Ok(()),
    }
}

/// A read this fast came from memory, and nothing can be hidden behind it.
const CHEAP_READ: std::time::Duration = std::time::Duration::from_micros(2);

/// How far ahead of the answer the overlapped path may work.
///
/// The reads in flight are limited by the slots, but a hit whose payload is
/// absent needs no read and finishes at once - so without this, a search
/// whose first blob is slow walks the whole rest of its hits, holding a
/// reorder entry for each, and does work a cancellation would throw away. The
/// window is what may be outstanding, read or not.
pub(crate) const LOOKAHEAD: usize = 32;

/// The rest of the hits, read together within the read slots of
/// [`payload_budget`], appended to `out` in the order they appear in `hits`
/// whatever order their reads finish in. The read tasks' room is added to
/// `overhead` before the first of them exists.
async fn attach_overlapped(
    vlog: &VLog,
    scope: BlobScope<'_>,
    hits: &[(u64, f32, u64)],
    out: &mut Vec<(u64, f32, u64, Option<Bytes>)>,
    wanted: Option<&tokio::sync::oneshot::Sender<ShardResp>>,
    governor: &Arc<crate::memory::MemoryGovernor>,
    overhead: &mut crate::memory::MemoryReservation,
) -> Result<(), ShardError> {
    let mut reading = futures_util::stream::FuturesUnordered::new();
    // Blobs that arrived before their turn, each owning its credit.
    let mut arrived: BTreeMap<usize, Option<Bytes>> = BTreeMap::new();
    let mut tasks_admitted = false;
    let mut next_start = 0usize;
    let mut placed = 0usize;
    loop {
        while let Some(blob) = arrived.remove(&placed) {
            let (id, score, version) = hits[placed];
            out.push((id, score, version, blob));
            placed += 1;
        }
        if placed == hits.len() {
            return Ok(());
        }
        // Nothing new is started for an abandoned search; what is already in
        // flight is awaited, because it cannot be stopped anyway.
        let may_start =
            next_start < hits.len() && next_start - placed < LOOKAHEAD && abandoned(wanted).is_ok();
        if !may_start && reading.is_empty() {
            abandoned(wanted)?;
        }
        let done: Option<PayloadRead> = if may_start && reading.is_empty() {
            // Nothing to race the admission against: an empty stream answers
            // at once, and racing against that answer is a spin.
            let (id, _, version) = hits[next_start];
            let prepared = prepare_payload_read(vlog, scope, id, version, governor).await?;
            let read =
                read_payload_admitted_at(vlog, scope, id, version, next_start, prepared, governor);
            admit_tasks(&mut tasks_admitted, overhead, &read)?;
            reading.push(read);
            next_start += 1;
            None
        } else if may_start {
            // Starting a read and finishing one are raced against each other:
            // a slot can only be freed by a read that is allowed to run, so
            // waiting for one without polling the reads already in flight is
            // a wait nothing can end.
            let (id, _, version) = hits[next_start];
            tokio::select! {
                biased;
                prepared = prepare_payload_read(vlog, scope, id, version, governor) => {
                    let read = read_payload_admitted_at(vlog, scope, id, version, next_start, prepared?, governor);
                    admit_tasks(&mut tasks_admitted, overhead, &read)?;
                    reading.push(read);
                    next_start += 1;
                    None
                }
                done = futures_util::StreamExt::next(&mut reading) => done,
            }
        } else {
            // Everything unplaced is either here or in `arrived`, and
            // `arrived` was drained above, so this stream is not empty.
            futures_util::StreamExt::next(&mut reading).await
        };
        if let Some((at, read)) = done {
            arrived.insert(at, read?);
        }
    }
}

/// The room of the window's read tasks, added to `overhead` once, before the
/// first task exists: each holds a future the size of `read`.
fn admit_tasks<F>(
    admitted: &mut bool,
    overhead: &mut crate::memory::MemoryReservation,
    read: &F,
) -> Result<(), ShardError> {
    if !*admitted {
        let tasks = LOOKAHEAD as u64 * (std::mem::size_of_val(read) as u64 + TASK_OVERHEAD);
        let grown = overhead.bytes().checked_add(tasks).ok_or_else(|| {
            refused_for_memory(crate::memory::MemoryRejected::ArithmeticOverflow {
                requested: u64::MAX,
            })
        })?;
        overhead.resize(grown).map_err(refused_for_memory)?;
        *admitted = true;
    }
    Ok(())
}

/// One finished payload read: which hit it belongs to, and what came back.
type PayloadRead = (usize, Result<Option<Bytes>, ShardError>);

/// What a payload read needs before it can happen.
enum Prepared {
    /// The hot-key cache already holds it: no read, the blob charged anew
    /// for this answer (the cache still holds it too).
    Ready(Bytes),
    /// The row has no blob under either key.
    Absent,
    /// A read of this size is admitted; its credit lives until both the
    /// read and the answer are done with it.
    Admitted(payload_budget::Admitted),
}

/// Decide what one hit's payload costs, before anything is allocated for it.
///
/// The size comes from the index, which is what the read would allocate from,
/// so the credit is taken before any buffer exists rather than after. An
/// absent payload allocates nothing; a cached one is charged for what the
/// answer holds of it.
async fn prepare_payload_read(
    vlog: &VLog,
    scope: BlobScope<'_>,
    id: u64,
    version: u64,
    governor: &Arc<crate::memory::MemoryGovernor>,
) -> Result<Prepared, ShardError> {
    let store = vlog.tenant(scope.tenant);
    let key = scope.key(id, version);
    let legacy = scope.legacy_key(id);
    let cached = store
        .get_cached(&key)
        .or_else(|| legacy.as_ref().and_then(|k| store.get_cached(k)));
    if let Some(blob) = cached {
        let credit = governor.try_reserve(blob.len() as u64).map_err(|e| {
            #[cfg(test)]
            read_event(id, ReadEvent::Refused);
            refused_for_memory(e)
        })?;
        return Ok(Prepared::Ready(charged(blob, credit)));
    }
    let Some(size) = store
        .record_size(&key)
        .or_else(|| legacy.and_then(|k| store.record_size(&k)))
    else {
        return Ok(Prepared::Absent);
    };
    payload_budget::admit(governor, u64::from(size))
        .await
        .map(Prepared::Admitted)
        .map_err(|e| {
            #[cfg(test)]
            read_event(id, ReadEvent::Refused);
            refused_for_memory(e)
        })
}

/// One payload read, admitted for the size the index reports and bound to it.
///
/// A writer can replace the value between the size probe and the read; the
/// bound is checked against the entry the read itself allocates from, so what
/// comes back of a value that grew is a refusal, not a buffer nobody admitted.
/// The answer is then the same read, prepared again for the size it turned
/// out to be.
async fn read_payload_admitted(
    vlog: &VLog,
    scope: BlobScope<'_>,
    id: u64,
    version: u64,
    governor: &Arc<crate::memory::MemoryGovernor>,
) -> Result<Option<Bytes>, ShardError> {
    let prepared = prepare_payload_read(vlog, scope, id, version, governor).await?;
    read_payload_admitted_at(vlog, scope, id, version, 0, prepared, governor)
        .await
        .1
}

/// [`read_payload_admitted`] for the overlapped path, which places the blob
/// by the position `at` it carries back.
async fn read_payload_admitted_at(
    vlog: &VLog,
    scope: BlobScope<'_>,
    id: u64,
    version: u64,
    at: usize,
    prepared: Prepared,
    governor: &Arc<crate::memory::MemoryGovernor>,
) -> PayloadRead {
    let mut prepared = prepared;
    loop {
        let admitted = match prepared {
            Prepared::Ready(blob) => return (at, Ok(Some(blob))),
            Prepared::Absent => return (at, Ok(None)),
            Prepared::Admitted(admitted) => admitted,
        };
        match read_within(vlog, scope, id, version, &admitted).await {
            Ok(Some(blob)) => return (at, Ok(blob)),
            // It grew: the admission it was given is not the one it needs.
            Ok(None) => {
                drop(admitted);
                prepared = match prepare_payload_read(vlog, scope, id, version, governor).await {
                    Ok(p) => p,
                    Err(e) => return (at, Err(e)),
                };
            }
            Err(e) => {
                return (
                    at,
                    Err(ShardError::Storage(format!("vsearch payload failed: {e}"))),
                );
            }
        }
    }
}

/// The read itself, refused if the record outgrew what was admitted for it:
/// `Ok(None)` means exactly that, and `Ok(Some(None))` means the row has no
/// blob under either key. A blob found owns the read's credit.
async fn read_within(
    vlog: &VLog,
    scope: BlobScope<'_>,
    id: u64,
    version: u64,
    admitted: &payload_budget::Admitted,
) -> Result<Option<Option<Bytes>>, skeg_core::Error> {
    // A test parks one row's read here to make the others finish first: reads
    // that always complete in the order they started prove nothing about an
    // answer that has to be ordered, nor about what a search holds while one
    // of them is outstanding.
    crate::search_gate_at!(
        crate::failpoint::SearchFailpoint::PayloadReadHolds,
        &id.to_string()
    );
    #[cfg(test)]
    read_event(id, ReadEvent::Started);
    let read = read_bounded(vlog, scope, id, version, admitted).await;
    #[cfg(test)]
    read_event(id, ReadEvent::Ended);
    read
}

/// [`read_within`] past its gate: the value-log read itself.
async fn read_bounded(
    vlog: &VLog,
    scope: BlobScope<'_>,
    id: u64,
    version: u64,
    admitted: &payload_budget::Admitted,
) -> Result<Option<Option<Bytes>>, skeg_core::Error> {
    let store = vlog.tenant(scope.tenant);
    let bound = u32::try_from(admitted.bound()).unwrap_or(u32::MAX);
    // The record's credit, the job's and the slot go WITH the read, not just
    // with this future: a queued read allocates its buffer, and keeps its
    // job, whether or not anyone is still waiting for it, and the governor
    // has to know they exist until they do not. The slot and the job's
    // credit come back when the read ends; the record's stays with the blob.
    // The decode's is this future's: the decode runs only when it is polled.
    let hold = || -> Box<dyn Send> {
        Box::new((
            Arc::clone(&admitted.credit),
            Arc::clone(&admitted.job),
            Arc::clone(&admitted.slot),
        ))
    };
    match store
        .get_bounded_holding(&scope.key(id, version), bound, hold())
        .await?
    {
        skeg_core::BoundedGet::Found(blob) => {
            return Ok(Some(Some(charged_shared(
                blob,
                Arc::clone(&admitted.credit),
            ))));
        }
        skeg_core::BoundedGet::Oversize { .. } => return Ok(None),
        skeg_core::BoundedGet::Missing => {}
    }
    let Some(legacy) = scope.legacy_key(id) else {
        return Ok(Some(None));
    };
    match store.get_bounded_holding(&legacy, bound, hold()).await? {
        skeg_core::BoundedGet::Found(blob) => Ok(Some(Some(charged_shared(
            blob,
            Arc::clone(&admitted.credit),
        )))),
        skeg_core::BoundedGet::Oversize { .. } => Ok(None),
        skeg_core::BoundedGet::Missing => Ok(Some(None)),
    }
}

/// Build the scoped map key for `index` under `tenant`, mirroring the RESP3
/// handler's `scoped_vindex_name`: tenant `0` (single-tenant / anonymous) uses
/// the raw name; otherwise the key is `<32 hex>::<index>`, the hex being the
/// tenant id's bytes in `to_le_bytes` order (matching `tenant_u128`).
fn scope_key(tenant: u128, index: &str) -> String {
    if tenant == 0 {
        return index.to_owned();
    }
    use std::fmt::Write;
    let mut s = String::with_capacity(32 + 2 + index.len());
    for b in tenant.to_le_bytes() {
        let _ = write!(s, "{b:02x}");
    }
    s.push_str("::");
    s.push_str(index);
    s
}

/// Whose vector quota the rows of the index at this REGISTRY KEY count
/// against.
///
/// A tenant is never taken from a string a client chose, and this is not one:
/// the scoped key is written by the server. `scope_key` builds it from a
/// tenant id the server authenticated; `vindex_create` - the door every
/// binary protocol and every library caller reaches - refuses `::` in a raw
/// name; `vindex_create_scoped` is the single pre-scoped entry and its one
/// in-tree caller is the RESP3 layer, which refuses the separator before
/// prepending its own prefix; and `read_registry` fails the open outright on
/// a key that does not round-trip through `scope_key(unscope_key(k))`. By the
/// time this runs, the key is a value this server wrote, and reading the
/// owner back out of it is a lookup rather than a guess.
///
/// It is also the SAME direction the write path travels: a request from
/// tenant `T` reaches an index by `scope_key(T, raw)`, so the tenant a write
/// is charged to is by construction the one this returns. Getting the answer
/// any other way needs the tenant stored beside the index, which the registry
/// does not carry - the structural fix, recorded and deliberately not taken
/// here.
///
/// Two states it cannot see. Both are recorded rather than guessed at:
///
/// - a `<32 lowercase hex>::name` key an OLDER build let a tenant-0 client
///   create round-trips through `scope_key`, so it is attributed to the
///   tenant its name spells. The CHANGELOG already says such a key exists
///   only in a store written before the door was closed and has to be found
///   by hand.
/// - an EMBEDDER calling `ShardSet::vset` with a tenant unrelated to the name
///   it passes. Both are parameters, and nothing pairs them; the RESP3 and
///   native handlers always scope the name with the tenant they charge.
fn tenant_of_scoped_index(key: &str) -> u128 {
    unscope_key(key).0
}

/// Inverse of [`scope_key`]: split a scoped map key into `(tenant, index)`. A
/// key with no `::` prefix (or a malformed one) is the tenant-`0` namespace.
fn unscope_key(key: &str) -> (u128, String) {
    if let Some((hex, index)) = key.split_once("::")
        && hex.len() == 32
    {
        let mut bytes = [0u8; 16];
        if (0..16).all(|i| {
            u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
                .map(|b| bytes[i] = b)
                .is_ok()
        }) {
            return (u128::from_le_bytes(bytes), index.to_owned());
        }
    }
    (0, key.to_owned())
}

// ── Worker ────────────────────────────────────────────────────────────────────

// The worker is a thread entry point: it must own `dir` and `rx` for the
// thread's `'static` lifetime, so by-value arguments are required here.
//
/// What a shard hands the coordinator when it becomes queryable, so the
/// vector quota can be put back before the first write is admitted.
///
/// The counter is per TENANT and the rows are per SHARD, so neither side can
/// finish the sum alone: a shard knows what it holds and not who else holds a
/// copy of it, and the coordinator knows the routing and not the rows. This
/// carries the halves across the readiness barrier.
///
/// Two shapes, because a logical row is not always one physical row:
///
/// - an index with no semantic router is HASH-PLACED. An id maps to exactly
///   one shard, for ever, so the per-shard counts simply add up and only the
///   count has to travel.
/// - a ROUTED index can hold the same logical row twice - a boundary replica,
///   or a crash between a move's write and its source delete - so a count
///   would double it. Its ids travel instead, and the coordinator applies the
///   owner map's rule: one entry per logical id, however many copies exist.
#[derive(Debug, Default)]
struct ShardReady {
    /// Which shard sent it. The coordinator collects the receipts in the
    /// order they arrive, which is scheduling order, so nothing downstream
    /// can name a shard without this.
    shard: usize,
    /// `(scoped name, live rows here)` for the hash-placed indexes.
    counts: Vec<(String, u64)>,
    /// `(scoped name, live ids here)` for the routed ones. Ids rather than a
    /// count, because only the union across shards is the answer.
    routed_ids: Vec<(String, Vec<u64>)>,
    /// Every index this shard holds, with the identity it holds it under.
    /// Reported whatever the mode: what the coordinator decides from it -
    /// which names are the same index on every shard - is as true of a
    /// store opened read-only as of one opened to write.
    indexes: Vec<(String, IndexIdentity)>,
}

/// What the copies of one name, taken together, are.
///
/// The same reading the search path makes (see
/// [`IndexIdentity::agreement`]), in one place, so what an operator is
/// told at the open and by the reports cannot drift from what a search
/// does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CopiesVerdict {
    /// One index: the copies agree, or there is only one.
    OneIndex,
    /// Two or more copies that name no incarnation. Nothing can tell them
    /// apart, so no search is served: not a routed one, and not a full
    /// fan-out either, which would merge two indexes into one answer.
    /// `convertible`: every copy is in the layout 0.7 wrote.
    Uncertified { copies: usize, convertible: bool },
    /// Copies that differ in incarnation or configuration: two indexes
    /// under one name. `copies` is how many were found, which is not the
    /// shard count when the index is missing on some shard.
    NotOneIndex { copies: usize },
}

/// Read [`CopiesVerdict`] off the identities of one name's copies.
pub(crate) fn verdict_over_copies(copies: &[IndexIdentity]) -> CopiesVerdict {
    let Some(first) = copies.first() else {
        return CopiesVerdict::OneIndex;
    };
    let mut uncertified = false;
    for other in &copies[1..] {
        match first.agreement(other) {
            Agreement::Same => {}
            Agreement::Different => {
                return CopiesVerdict::NotOneIndex {
                    copies: copies.len(),
                };
            }
            Agreement::Unknown => uncertified = true,
        }
    }
    if uncertified {
        CopiesVerdict::Uncertified {
            copies: copies.len(),
            convertible: copies.iter().all(|c| c.incarnation.convertible()),
        }
    } else {
        CopiesVerdict::OneIndex
    }
}

/// Every copy of one index, as `shard N: dim/kind/L/backend/incarnation`,
/// in shard order: which copies disagree, and where each one lives.
fn describe_copies(copies: &[(usize, IndexIdentity)]) -> String {
    copies
        .iter()
        .map(|(shard, i)| {
            let incarnation = match i.incarnation {
                Incarnation::Known(g) => g.to_string(),
                Incarnation::LegacyUnknown(LegacyForm::Of07) => "legacy (0.7 layout)".to_owned(),
                Incarnation::LegacyUnknown(_) => "legacy (rewritten by 0.8)".to_owned(),
            };
            let backend = if i.disk { "disk" } else { "flat" };
            format!(
                "shard {shard}: dim {} kind {} L {} {backend} incarnation \
                 {incarnation}",
                i.dim, i.kind, i.l_search
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Name, at startup, every index whose copies are not one index: copies
/// that name no incarnation, and copies that differ from one another.
///
/// Either way no search of the index is served, so an operator who learns
/// of it here can plan the recreate instead of meeting it in production.
/// An index on one shard has nothing to compare and is not named.
fn report_copies_that_are_not_one_index(reports: &[ShardReady], n_shards: usize) {
    let mut held: HashMap<&str, Vec<(usize, IndexIdentity)>> = HashMap::new();
    for report in reports {
        for (name, identity) in &report.indexes {
            held.entry(name.as_str())
                .or_default()
                .push((report.shard, *identity));
        }
    }
    for (scoped, mut copies) in held {
        // By shard, not by whichever receipt arrived first.
        copies.sort_unstable_by_key(|(shard, _)| *shard);
        let (tenant, name) = unscope_key(scoped);
        let first = copies[0].1;
        let identities: Vec<IndexIdentity> = copies.iter().map(|(_, i)| *i).collect();
        match verdict_over_copies(&identities) {
            CopiesVerdict::OneIndex => {}
            CopiesVerdict::Uncertified {
                copies: held_by,
                convertible,
            } => tracing::warn!(
                state = "LEGACY_MULTI_SHARD_UNADOPTED",
                index = %name,
                tenant,
                shards = held_by,
                of = n_shards,
                dim = first.dim,
                kind = first.kind,
                // Which shards hold it, as for copies that differ: a count
                // does not say which shard to look at or recreate.
                copies = %describe_copies(&copies),
                "this index predates index generations and is held by more than \
                 one shard: nothing tells its copies apart, so every search of \
                 it is refused; {}",
                if convertible { crate::shard::convert_remedy!() } else { crate::shard::legacy_remedy!() }
            ),
            CopiesVerdict::NotOneIndex { copies: held_by } => tracing::warn!(
                state = "INDEX_INCONSISTENT",
                index = %name,
                tenant,
                shards = held_by,
                of = n_shards,
                // Every copy, not the first: a warning that says the
                // configurations differ and prints one of them names
                // neither what differs nor which copy to look at.
                copies = %describe_copies(&copies),
                concat!(
                    "the shards hold copies of different incarnations or \
                     configurations under this name: every search of it is \
                     refused. Recreate it; if a copy predates generations, ",
                    crate::shard::legacy_remedy!()
                )
            ),
        }
    }
}

/// Drop one vindex by its scoped map key, reclaiming its vector quota and its
/// payload blobs. `Ok(false)` means it was not there to begin with; the caller
/// decides whether that is an error (an explicit DROP) or a no-op (an erasure
/// sweep racing a concurrent drop).
///
/// "Not there" is decided by the CATALOGUE, not by the resident map. The map
/// holds what is open right now; an evicted disk index is committed, on disk,
/// and comes back on the next access. Reading absence off the map told a DROP
/// its target did not exist and let a tenant erasure walk past the tenant's own
/// vectors while reporting success - the KV sweep took the payload blobs and
/// left the index behind. So a miss reopens through `get_or_reopen`, which is
/// already the one place that turns a catalogue entry back into a live index,
/// and only a miss THERE is a genuine absence.
///
/// Reopening an index in order to delete it is not wasted work: its quota
/// fragment and the ids of its payload blobs are only knowable from the open
/// index, and both must be reclaimed here.
///
/// Pops the entry from the outer map first; this prevents new ops from
/// observing it. In-flight ops on this vindex keep their cloned `Arc` alive and
/// finish their inner lock window before dropping it. `remove_dir_all` on POSIX
/// deletes the path immediately even if open file handles persist on the still-
/// alive Arc clones; the handles close when the last clone drops.
async fn drop_vindex(
    vlog: &VLog,
    vindexes: &RwLock<VindexSet>,
    catalogue: &RwLock<IdentityCatalogue>,
    dir: &Path,
    quota: &Arc<crate::quota::TenantVectorQuota>,
    name: &str,
    tenant: u128,
    credit: DropCredit,
    tier: QuantKind,
    mmap_tier: bool,
    mmap_graph: bool,
    read_only: bool,
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> Result<bool, String> {
    // Bound to a local FIRST: a guard built in a `match` scrutinee lives for
    // the whole `match`, so the miss arm below would hold the write lock across
    // its `.await` and `get_or_reopen`'s own `read()` would never be granted.
    // Measured as a hang, not reasoned about. `clippy::await_holding_lock` is
    // denied workspace-wide so the compiler holds this rule now.
    let resident = vindexes.write().remove(name);
    let target = if let Some(arc) = resident {
        DropTarget::Live(arc)
    } else {
        // Not resident. Readiness built the catalogue fail-closed and
        // create/drop update it with the registry commit, so it is the
        // process-lifetime answer without synchronous filesystem work.
        let listed = catalogue.read().contains_key(name);
        if !listed {
            // Not catalogued means not held by this live shard. It may be
            // gone because an earlier drop of it published a registry it
            // could not certify - and the caller clears the drop's intent
            // on this answer. The registry is certified first, so that
            // intent never goes with the removal it records undurable.
            catalogue.write().remove(name);
            registry::certify_registry(dir)
                .map_err(|e| format!("vindex registry not made durable: {e}"))?;
            return Ok(false);
        }
        // Listed. Reopening is worth attempting because only the open index
        // knows its quota fragment; if it will not open, the entry is still
        // committed and still has to go.
        match get_or_reopen(
            vindexes, dir, tier, mmap_tier, mmap_graph, read_only, name, memory,
        )
        .await
        {
            // `None` from the map means a concurrent drop won the race.
            Ok(Some(_)) => match vindexes.write().remove(name) {
                Some(arc) => DropTarget::Live(arc),
                None => return Ok(false),
            },
            // Listed a moment ago and now neither resident nor openable:
            // an orphan either way, and the drop goes on.
            Ok(None) | Err(_) => DropTarget::Orphan,
        }
    };
    let arc = match target {
        DropTarget::Live(arc) => arc,
        DropTarget::Orphan => {
            // Committed but unopenable. Same commit order as below - registry
            // first, files after - but nothing to roll back, because nothing
            // was taken out of the resident map. A failed commit leaves the
            // store exactly as it was.
            // Published counts as committed even when it is not certified:
            // the registry no longer names the index. The drop goes on, and
            // is reported failed at the end so its intent stays for the next
            // open to certify.
            let uncertified = match persist_registry_removing(dir, catalogue, Some(name)) {
                Ok(()) => None,
                Err(e) if e.published => Some(e),
                Err(e) => return Err(format!("vindex registry not updated: {e}")),
            };
            catalogue.write().remove(name);
            remove_vindex_dir(dir, name);
            // The quota is deliberately NOT credited: only the open index knows
            // how many vectors it held, and subtracting a guess corrupts a
            // counter that other tenants share the meaning of. The tenant's
            // count stays high until it is rebuilt from the data.
            tracing::warn!(
                index = name,
                tenant,
                "dropped a committed vindex that would not open: its vector \
                 quota cannot be credited and must be rebuilt"
            );
            count_dropped_index_blobs(vlog, tenant, name).await?;
            if let Some(e) = uncertified {
                return Err(format!("vindex registry not made durable: {e}"));
            }
            return Ok(true);
        }
    };
    // The commit and the `dropped` mark happen under the index's WRITE lock,
    // which is the lock a maintenance job publishes under: a job either
    // finished before the drop, or finds the mark and installs nothing. No
    // await while it is held, and a build never holds it, so nothing here
    // waits on a build.
    let mut guard = arc.write_async().await;
    let was_disk = matches!(guard.backend, VectorBackend::Disk(_));
    let mut uncertified = None;
    let fragment = guard.backend.len() as u64;
    if was_disk {
        // COMMIT FIRST, then delete, and change NOTHING the client can observe
        // until the commit lands. The registry is the commit record, so the
        // order decides both what a crash means and what a failure means.
        //
        // Deleting the directory first and rewriting the registry after would
        // be wrong: a crash between the two would leave the registry naming a
        // directory that no longer exists, and recovery opens every entry it
        // lists - so the next start would fail outright, on a shard whose data
        // is intact. This way a crash after the commit leaves a directory
        // nobody references, which is reclaimable garbage rather than a store
        // that will not open.
        //
        // The `arc` is still held and the quota untouched, so a failed commit
        // can be undone. Doing that work first would make a refused DROP
        // incoherent: the index would be gone from this process but still
        // listed in the registry - so it would come back on the next open or
        // lazy reopen - and its quota would already have been returned to the
        // tenant.
        //
        // The rewrite drops the entry because the index is out of the resident
        // map; putting it back is what makes the rollback complete.
        //
        // A rewrite that published but could not certify is a commit all
        // the same - the registry no longer names the index - so it goes on
        // as one, and is reported failed at the end: the intent stays, and
        // the next open certifies the drop.
        match persist_registry_removing(dir, catalogue, Some(name)) {
            Ok(()) => {}
            Err(e) if e.published => uncertified = Some(e),
            Err(e) => {
                drop(guard);
                vindexes.write().insert(name.to_owned(), arc);
                return Err(format!("vindex registry not updated: {e}"));
            }
        }
    }
    guard.dropped = true;
    drop(guard);
    // Past this point the drop is COMMITTED: the registry no longer lists
    // it, and neither does the identity catalogue (a flat index was never
    // in the registry; it leaves the catalogue here all the same).
    catalogue.write().remove(name);
    drop(arc);
    // `fragment` is what THIS shard physically held, and the quota counts
    // LOGICAL rows. They are the same number only when an id lives on exactly
    // one shard, which is why the coordinator decides who credits.
    match credit {
        DropCredit::Fragment => quota.sub(tenant, fragment),
        DropCredit::Coordinator => {}
    }
    // Cleanup, after the fact. A failure here is NOT a failed drop - the
    // commit record is already published, so the index will not come back at
    // the next open, and telling the client otherwise invites a retry of an
    // operation that has already happened. What is left is an orphan
    // directory: reclaimable, protected from being overwritten by a
    // same-named create, and owed an ORPHAN line in HEALTH.
    //
    // Unconditional on the backend. "Only a disk index has files" stopped
    // being true when an ephemeral index started writing its payload index
    // to scratch, and a cleanup that asks what KIND of index this was can
    // only be as right as that premise. It asks nothing: the name is dead,
    // so what is named after it goes, and both roots are no-ops when empty.
    remove_vindex_dir(dir, name);
    // Same rule as the directory removal above, and for the same reason: the
    // commit record is published, so this is cleanup after the fact. Returning
    // an error here told the caller a drop had failed when the catalogue had
    // already forgotten the index, inviting a retry of something that has
    // happened. A blob left behind is reclaimable garbage, like an orphan
    // directory - and unlike a drop the caller now believes did not occur.
    if let Err(e) = count_dropped_index_blobs(vlog, tenant, name).await {
        tracing::error!(
            index = name,
            error = %e,
            "vindex dropped but its payload blobs were not reclaimed"
        );
    }
    if let Some(e) = uncertified {
        return Err(format!("vindex registry not made durable: {e}"));
    }
    Ok(true)
}

/// What a DROP found when it looked for its target.
enum DropTarget {
    /// Open, in hand, and out of the resident map.
    Live(VectorEntry),
    /// In the catalogue, on disk, and it will not open. Still has to go.
    Orphan,
}

/// The scratch root, one per shard: where an EPHEMERAL index's payload index
/// file lives.
///
/// Not a `vindex-<name>/` directory, and that is the whole point. An
/// unregistered `vindex-<name>/` is ambiguous - a dead ephemeral index, or a
/// durable one whose registry entry was lost - and the second is data: a
/// create over one is refused rather than allowed to overwrite it. Under this
/// root the question does not arise. Nothing here outlives the process that
/// wrote it, so a restart removes the root whole, without deciding anything.
pub(crate) const SCRATCH: &str = "scratch";

/// Where `scoped`'s payload index file lives, by what the index promised
/// about surviving a restart.
pub(crate) fn payload_dir(
    dir: &Path,
    scoped: &str,
    persistence: Persistence,
) -> std::path::PathBuf {
    let vdir = format!("vindex-{scoped}");
    match persistence {
        Persistence::Durable => dir.join(vdir),
        Persistence::Ephemeral => dir.join(SCRATCH).join(vdir),
    }
}

/// Drop everything the previous process left in this shard's scratch root.
///
/// Called once at open, while the store lock is held: whatever is here
/// belongs to a process that is gone, whether it exited cleanly or was
/// killed.
///
/// A failure does NOT refuse the open. Scratch carries nothing by
/// definition, and refusing would hold a store of healthy durable data shut
/// over bytes no index will use - the same trade `remove_vindex_dir` makes,
/// and here the case for it is stronger: what is left cannot be ADOPTED by
/// the index that reuses the name, because the file is stamped with a log
/// position and a generation no later incarnation has, so
/// `DiskPostings::open` turns it down. (The bytes remain perfectly readable
/// to anything else on the machine; this is about what skeg will serve, not
/// about erasure.) What an operator is owed is the fact, not a dead process:
/// the counter says there is disk to reclaim by hand, and until it is
/// reclaimed every ephemeral payload snapshot on this shard keeps failing.
fn clear_scratch(dir: &Path) {
    let root = dir.join(SCRATCH);
    match std::fs::remove_dir_all(&root) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::ScratchNotRemovedAtOpen);
            tracing::error!(
                dir = %root.display(),
                error = %e,
                "scratch of a previous run could not be removed; the store opens \
                 without it, and the disk it holds must be reclaimed by hand"
            );
        }
    }
}

/// Remove a vindex's directory after its catalogue entry is already gone.
///
/// A failure here is NOT a failed drop: the commit record is published, so the
/// index will not come back at the next open, and telling the client otherwise
/// invites a retry of an operation that has already happened. What is left is
/// an orphan directory - reclaimable, protected from being overwritten by a
/// same-named create, and owed an ORPHAN line in HEALTH.
fn remove_vindex_dir(dir: &Path, name: &str) {
    if let Err(e) = remove_vindex_dirs(dir, name) {
        tracing::error!(
            error = %e,
            "vindex dropped from the registry but its directory could not \
             be removed: it is now an orphan and must be reclaimed by hand"
        );
    }
}

/// Remove `name`'s directories, in both roots, saying whether they went.
///
/// Both roots, because a name dies in one place and its artifacts must not
/// outlive it in the other. An index is durable or ephemeral, never both, so
/// one of these two is always a no-op - and which one it is is not a question
/// this has to answer correctly to be correct.
fn remove_vindex_dirs(dir: &Path, name: &str) -> std::io::Result<()> {
    #[cfg(any(test, feature = "failpoints"))]
    if crate::failpoint::armed_at(crate::failpoint::WriteFailpoint::DropDirRemove, name) {
        return Err(std::io::Error::other(
            "failpoint: vindex directory removal refused",
        ));
    }
    for vdir in [
        payload_dir(dir, name, Persistence::Durable),
        payload_dir(dir, name, Persistence::Ephemeral),
    ] {
        match std::fs::remove_dir_all(&vdir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(std::io::Error::new(
                    e.kind(),
                    format!("{}: {e}", vdir.display()),
                ));
            }
        }
    }
    Ok(())
}

// ── ShardSet ──────────────────────────────────────────────────────────────────

/// One row a reshard or an overlap is relocating: `(id, vector, payload,
/// destination shard, version)`. The version is the copy the SOURCE held when
/// the batch was collected, which is what the destination stores and what
/// tells the mover the row has been written again since.
type MoveRow = (u64, Vec<f32>, Option<Bytes>, u8, u64);

/// What a shard has to say when asked to enumerate an index.
///
/// A name this shard never had and a name it has whose files will not open
/// are two different states with one safe answer between them, so they are
/// two variants; `get_or_reopen` tells them apart (`Ok(None)` against
/// `Err`), and this answer carries the distinction to the caller.
enum LiveIdsAnswer {
    /// Not in this shard's registry. Normal: a routed index need not exist on
    /// every shard, and a create can still be in flight.
    Absent,
    /// Registered here and it did not open, or the registry cannot be read.
    /// The shard may HAVE rows and cannot say which, so nothing derived from
    /// this answer can be trusted.
    Unreadable(ReopenFailure),
    /// Live ids with the version of the copy held here, plus this shard's
    /// high-water version for the index - which the live rows do not give,
    /// since a tombstone can hold it.
    Held {
        ids: Vec<(u64, u64)>,
        high_water: u64,
    },
}

/// One hit from one shard's fragment of a search: `(id, cosine, payload,
/// version)`. The version is read from the shard that produced the hit, and it
/// is what the global merge uses to tell two copies of one id apart - the
/// owner map cannot, when it is the thing that is out of date.
type VsearchHit = (u64, f32, Option<Bytes>, u64);

/// Containers and the credit that covers them, in one owner: the containers
/// are freed first and the credit after, however the owner ends.
pub(crate) struct Credited<T> {
    pub(crate) value: T,
    pub(crate) credit: Option<crate::memory::MemoryReservation>,
}

/// A search's answer. Each payload in `hits` carries its own credit (see
/// `charged`); `overhead` is the credit of the answer's containers, apart
/// from any payload's.
///
/// It reads as its hits (`Deref` to them, compared with a vector of them),
/// and iterating it by value carries the overhead along until the last hit
/// is taken: whoever holds the answer or its iterator holds the credit of
/// what it allocated.
///
/// ```
/// let answer = skeg_server::shard::PayloadAnswer::default();
/// assert!(answer.is_empty());
/// assert_eq!((&answer).into_iter().count(), 0);
/// assert_eq!(answer.into_iter().count(), 0);
/// ```
///
/// The hits cannot be taken out apart from their credit:
///
/// ```compile_fail,E0616
/// let answer = skeg_server::shard::PayloadAnswer::default();
/// let _hits = answer.hits;
/// ```
///
/// ```compile_fail,E0451
/// let skeg_server::shard::PayloadAnswer { hits: _hits, .. } = skeg_server::shard::PayloadAnswer::default();
/// ```
///
/// nor the credit taken away from them, here or from the iterator:
///
/// ```compile_fail,E0616
/// let mut answer = skeg_server::shard::PayloadAnswer::default();
/// drop(answer.overhead.take());
/// ```
///
/// ```compile_fail,E0616
/// let mut hits = skeg_server::shard::PayloadAnswer::default().into_iter();
/// drop(hits._overhead.take());
/// ```
#[derive(Debug, Default)]
pub struct PayloadAnswer {
    pub(crate) hits: Vec<(u64, f32, Option<Bytes>)>,
    pub(crate) overhead: Option<crate::memory::MemoryReservation>,
}

impl std::ops::Deref for PayloadAnswer {
    type Target = Vec<(u64, f32, Option<Bytes>)>;

    fn deref(&self) -> &Self::Target {
        &self.hits
    }
}

/// Two answers are equal when their hits are: the credit is not an answer.
impl PartialEq for PayloadAnswer {
    fn eq(&self, other: &Self) -> bool {
        self.hits == other.hits
    }
}

impl PartialEq<Vec<(u64, f32, Option<Bytes>)>> for PayloadAnswer {
    fn eq(&self, other: &Vec<(u64, f32, Option<Bytes>)>) -> bool {
        &self.hits == other
    }
}

/// [`PayloadAnswer`]'s hits by value, with its overhead: dropped after the
/// hits it has not yet handed out.
#[derive(Debug)]
pub struct PayloadHits {
    hits: std::vec::IntoIter<(u64, f32, Option<Bytes>)>,
    _overhead: Option<crate::memory::MemoryReservation>,
}

impl Iterator for PayloadHits {
    type Item = (u64, f32, Option<Bytes>);

    fn next(&mut self) -> Option<Self::Item> {
        self.hits.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.hits.size_hint()
    }
}

impl ExactSizeIterator for PayloadHits {}

impl IntoIterator for PayloadAnswer {
    type Item = (u64, f32, Option<Bytes>);
    type IntoIter = PayloadHits;

    fn into_iter(self) -> PayloadHits {
        PayloadHits {
            hits: self.hits.into_iter(),
            _overhead: self.overhead,
        }
    }
}

impl<'a> IntoIterator for &'a PayloadAnswer {
    type Item = &'a (u64, f32, Option<Bytes>);
    type IntoIter = std::slice::Iter<'a, (u64, f32, Option<Bytes>)>;

    fn into_iter(self) -> Self::IntoIter {
        self.hits.iter()
    }
}

/// id -> (primary shard, optional replica shard, version) for one routed
/// vindex.
///
/// The version is the version of the PRIMARY copy: what the map is asserting
/// is "shard p holds copy v of this row, and it is the live one". It is
/// derived, never persisted - a rebuild reads it back off the shards - and it
/// is what lets a relocation tell "this row is where I left it" from "this row
/// has been written again since I read it".
type OwnerMap = ahash::AHashMap<u64, (u8, Option<u8>, u64)>;

/// What a shard needs to rule out the copies of a routed index's rows that
/// are not authoritative while it scores: the set's owner map, shared, and
/// its own number. One pointer and one byte per request; the map is read
/// under its lock for one check at a time, never across an await.
#[derive(Clone)]
pub(crate) struct Authority {
    owners: Arc<parking_lot::RwLock<HashMap<String, OwnerMap>>>,
    shard: u8,
}

impl Authority {
    /// Whether this shard's copy of `id`, at `version`, may answer.
    fn admits(&self, name: &str, id: u64, version: skeg_vector::VectorVersion) -> bool {
        let owners = self.owners.read();
        vector::authoritative(
            owners.get(name).and_then(|m| m.get(&id).copied()),
            self.shard,
            version.get(),
        )
    }
}

/// Bind `owner` as the runtime `memory`'s routed writes run on for the
/// governor's whole life. A governor that has one keeps it.
pub(crate) fn open_routed_scope(
    memory: &Arc<crate::memory::MemoryGovernor>,
    owner: tokio::runtime::Handle,
) -> Result<(), ShardError> {
    routed_pool::bind_owner(memory, owner);
    Ok(())
}

/// What a routed write on `name` allocates for itself beside its task, with
/// `n` shards: a sender for each, and the index's name. Read without
/// allocating, so its credit can be taken first.
fn routed_write_bytes(n: usize, name: &str) -> usize {
    n * std::mem::size_of::<Sender<ShardMsg>>() + name.len()
}

/// A routed write's buffers, made once their credit is held: every shard's
/// sender - `Unavailable` once a shutdown has taken them, or their count is
/// no longer the `n` paid for - and the index's name.
fn routed_write_buffers(
    senders: &parking_lot::Mutex<Vec<Sender<ShardMsg>>>,
    n: usize,
    name: &str,
) -> Result<(Vec<Sender<ShardMsg>>, String), ShardError> {
    let senders = {
        let senders = senders.lock();
        if senders.len() != n || n == 0 {
            return Err(ShardError::Unavailable);
        }
        senders.clone()
    };
    Ok((senders, name.to_owned()))
}

/// Routed writes that may run at once. Each holds its inputs, the row's
/// stripe and two shard round trips; the semaphore makes the count a bound
/// and not a hope.
const ROUTED_WRITES: usize = 256;

/// Which conversion state an open requires.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Activation {
    /// An ordinary open: a conversion that did not conclude is refused.
    Gate,
    /// The converter's: only a conversion in progress is accepted.
    Converting,
}

struct ShardSetInner {
    /// Opened by the converter on its destination.
    converting: bool,
    /// Where this process asks its disk indexes to keep their graph and
    /// codes: the target, not any index's backing.
    memory_placement: skeg_vector::Placement,
    /// The memory profile that target came from, set once by the server
    /// that resolved it; `latency` when nobody did.
    memory_profile: std::sync::OnceLock<&'static str>,
    /// The `index_defaults` and templates a wire create starts from, set
    /// once by the server that read them; the built-in ones when nobody did.
    index_settings: std::sync::OnceLock<crate::index_settings::IndexSettings>,
    /// The store's keys are owner-prefixed (its `LAYOUT` says so). A store
    /// without it opens only read-only, and its KV keys are not read at all.
    owner_prefixed_keys: bool,
    /// Empty once shutdown starts. Calls clone one sender under this short
    /// lock and never hold the guard across an await.
    senders: Mutex<Vec<Sender<ShardMsg>>>,
    /// Taken exactly once by `shutdown`; empty afterwards makes Drop
    /// idempotent and lets clones observe a closed shard set.
    handles: Mutex<Vec<JoinHandle<Result<(), String>>>>,
    /// One shared, cancellation-safe shutdown operation. The first caller
    /// starts a coordinator that owns the worker handles; every concurrent or
    /// later caller watches the same terminal result instead of mistaking an
    /// already-taken handle vector for a completed barrier.
    shutdown_result:
        std::sync::OnceLock<tokio::sync::watch::Receiver<Option<Result<(), ShardShutdownError>>>>,
    vsearch_admission: Option<Arc<Semaphore>>,
    /// How long a VSEARCH waits for any one shard's reply before it fails
    /// closed, in milliseconds. Atomic so a test can shorten it on a live
    /// set; the default comes from `vsearch_deadline()`.
    vsearch_deadline_ms: std::sync::atomic::AtomicU64,
    n: usize,
    /// What an offline conversion declared for the settings the data
    /// directory does not hold, if this store is one's destination. The
    /// server serves it only as declared.
    conversion: Option<crate::conversion_marker::Security>,
    /// Serve mode: every shard refuses mutations (`worker::process`). Kept
    /// here so the server can say so (`SKEG.CAPABILITIES` `access_mode`).
    read_only: bool,
    /// Per-tenant vector counter, shared across shards and consulted on
    /// VSET/VDEL/VINDEX.DROP to enforce `max_vectors`.
    quota: Arc<crate::quota::TenantVectorQuota>,
    /// Per-tenant live disk-byte counter, shared with every shard's `VLog` so
    /// the `max_disk_bytes` quota is global per tenant.
    disk_counter: skeg_core::SharedTenantDisk,
    /// Shard-set root: sidecars that describe the SET (semantic routers)
    /// live here, not inside a shard.
    root: std::path::PathBuf,
    /// Loaded semantic routers per vindex name (scoped names included).
    routers: parking_lot::RwLock<HashMap<String, Arc<crate::router::Router>>>,
    /// id -> owner shard, per semantically-resharded vindex. Hash placement
    /// makes an id's shard computable; semantic placement does not, so the
    /// set keeps the map (8B+overhead per id, rebuilt at open from the
    /// shards' live id sets) and point ops stay O(1) instead of broadcast.
    ///
    /// Shared with the shards through an [`Authority`], so a search can tell
    /// an authoritative copy of a row from one that is not while it scores.
    owners: Arc<parking_lot::RwLock<HashMap<String, OwnerMap>>>,
    /// Per-vindex version allocator, so a user write gets a version that beats
    /// every copy of the row anywhere in the set.
    ///
    /// It has to be here rather than on a shard: a shard's own counter only
    /// knows the copies IT holds, and a row that moves to a shard which has
    /// never seen it would be handed a version below the one it already
    /// carried. Seeded past the highest version observed whenever the owner
    /// map is rebuilt, and floored by the version already recorded for the row
    /// on every allocation, so a value read off disk can never be reissued.
    ///
    /// Derived state, like `owners`: dropped with the index and rebuilt on
    /// demand.
    versions: parking_lot::RwLock<HashMap<String, Arc<std::sync::atomic::AtomicU64>>>,
    /// Process-wide memory admission. Kept here so `SKEG.STATS` can report the
    /// budget: a ceiling that is enforced and not readable leaves an operator
    /// to discover it from the refusals.
    memory: Arc<crate::memory::MemoryGovernor>,
    /// Serialises catalogue fan-outs (CREATE/DROP). They record an intent,
    /// touch every shard and clear it; two of them interleaving would read and
    /// write that one file underneath each other. It also removes the race
    /// where two CREATEs of the same name both find it absent.
    catalog: tokio::sync::Mutex<()>,
    /// Held by an ALTER that builds codes, from before it does until it is
    /// over: it holds the index's heavy gate on every shard, and two would
    /// wait on each other's. Taken with no catalogue lock held.
    alter: tokio::sync::Mutex<()>,
    /// One turn per index for its explicit consolidates, while any runs or
    /// waits. The shards would run them one after another anyway, each in a
    /// place it keeps while it waits for the index's heavy permit, and an
    /// alter that holds the permit needs a place to finish.
    consolidates: parking_lot::Mutex<HashMap<String, std::sync::Weak<tokio::sync::Semaphore>>>,
    /// Per-id serialisation of point writes, [`OWNER_STRIPES`] of them. A
    /// routed vset/vdel is read-await-write on `owners` with shard calls
    /// between, and a hash-placed vset stages a blob, commits and reclaims
    /// across awaits, so concurrent ops on the SAME id could interleave. Ops
    /// on one id take its stripe for the whole span; ops on different ids
    /// wait on each other only when their ids share a stripe.
    owner_locks: Vec<tokio::sync::Mutex<()>>,
    /// THE PLACEMENT AUTHORITY: one `RwLock` per SCOPED index name, guarding
    /// that index's epoch.
    ///
    /// The owner stripe above serialises two point ops on the same id. It says
    /// nothing about a REBUILD, which touches every id of an index and takes no
    /// stripe at all - so a publish could land between a point op's decision
    /// and its commit and undo it. The placement authority orders them: shared
    /// for a decision-and-commit, exclusive for a rebuild.
    ///
    /// Per name, so a reshard of one tenant's index does not stall another
    /// tenant's point ops. The outer `parking_lot::Mutex` guards only the
    /// registry lookup - it is never held across an await.
    ///
    /// The `u64` is the epoch: bumped on every publish, asserted equal across a
    /// reshard row's read and its publish, carried as a tracing field. It is
    /// internal, never on the wire, and not persisted: the map is derived, and
    /// the store lock is what guarantees a single authority per store.
    placement: parking_lot::Mutex<HashMap<String, Arc<tokio::sync::RwLock<u64>>>>,
    /// The store's one placement-job permit (reshard, overlap, router
    /// training), whatever the tenant: held by the job's task until it ends,
    /// not by its caller.
    placement_jobs: Arc<tokio::sync::Semaphore>,
    /// Test-only wakeup for the actual periodic snapshot task. It reaches the
    /// task owned by the worker's `JoinSet`, not the request handler that can
    /// also force a snapshot, so shutdown tests can distinguish drain from
    /// abort without waiting for the production five-minute interval.
    #[cfg(test)]
    snapshot_tick: Arc<LoopProbe>,
    /// Test-only wakeup for the periodic compaction task, as for snapshots.
    #[cfg(test)]
    compaction_tick: Arc<LoopProbe>,
}

/// Test-only view of one kind of periodic background loop, over every shard.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct LoopProbe {
    /// Wakes one loop, as its interval would.
    pub tick: tokio::sync::Notify,
    /// Wakes the snapshot loop for one look at whether the store went quiet.
    pub quiet: tokio::sync::Notify,
    /// Loops started.
    pub loops: std::sync::atomic::AtomicUsize,
    /// Passes the loops finished.
    pub passes: std::sync::atomic::AtomicUsize,
    /// Passes that did the loop's work: a segment compacted.
    pub worked: std::sync::atomic::AtomicUsize,
}

/// The SHARED placement authority for one index, held for the whole span in
/// which a decision is taken and committed.
///
/// Owned rather than borrowed so it can be held across the shard calls in the
/// middle of that span. Every owner-map accessor takes one by reference: that
/// is what makes "read the map without the authority" a compile error.
pub(crate) struct PlacementShared {
    guard: tokio::sync::OwnedRwLockReadGuard<u64>,
    lock: Arc<tokio::sync::RwLock<u64>>,
    name: String,
    inner: Arc<ShardSetInner>,
}

impl std::ops::Deref for PlacementShared {
    type Target = u64;
    fn deref(&self) -> &u64 {
        &self.guard
    }
}

impl Drop for PlacementShared {
    /// The registry entry for a name nobody else holds, that has no router and
    /// no owner map, goes with the last guard. Without this every point op on
    /// a name that does not exist (`VGET nope`) left an entry behind for ever:
    /// an authenticated client could grow the registry without bound. Checked
    /// under the registry mutex, where `placement_of` clones, so a concurrent
    /// resolver keeps the entry alive (count > 3: registry, this, the guard).
    fn drop(&mut self) {
        let mut reg = self.inner.placement.lock();
        let ours = reg
            .get(&self.name)
            .is_some_and(|a| Arc::ptr_eq(a, &self.lock));
        if ours
            && Arc::strong_count(&self.lock) <= 3
            && !self.inner.routers.read().contains_key(&self.name)
            && !self.inner.owners.read().contains_key(&self.name)
        {
            reg.remove(&self.name);
        }
    }
}

/// The EXCLUSIVE placement authority for one index. Only a rebuild and
/// `drop_router_state` take it.
type PlacementExclusive = tokio::sync::OwnedRwLockWriteGuard<u64>;

impl Drop for ShardSetInner {
    fn drop(&mut self) {
        // Drop senders first: workers see the channel disconnect and exit.
        self.senders.get_mut().clear();
        for h in self.handles.get_mut().drain(..) {
            let _ = h.join();
        }
    }
}

/// Every shard failure observed by the shutdown barrier. Aggregated rather
/// than fail-fast so one broken disk cannot hide a second shard that failed to
/// flush or panicked.
#[derive(Clone, Debug)]
pub struct ShardShutdownError {
    failures: Vec<String>,
}

impl ShardShutdownError {
    #[must_use]
    pub fn failures(&self) -> &[String] {
        &self.failures
    }
}

impl std::fmt::Display for ShardShutdownError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "shard shutdown failed: {}", self.failures.join("; "))
    }
}

impl std::error::Error for ShardShutdownError {}

async fn join_shard_workers(
    handles: Vec<JoinHandle<Result<(), String>>>,
) -> Result<(), ShardShutdownError> {
    let failures = tokio::task::spawn_blocking(move || {
        let mut failures = Vec::new();
        for (shard, handle) in handles.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => failures.push(e),
                Err(panic) => {
                    let reason = panic.downcast_ref::<&str>().map_or_else(
                        || {
                            panic
                                .downcast_ref::<String>()
                                .map_or("unknown panic", String::as_str)
                        },
                        |s| *s,
                    );
                    failures.push(format!("shard {shard}: worker panicked: {reason}"));
                }
            }
        }
        failures
    })
    .await
    .map_err(|e| ShardShutdownError {
        failures: vec![format!("join coordinator failed: {e}")],
    })?;
    if failures.is_empty() {
        Ok(())
    } else {
        Err(ShardShutdownError { failures })
    }
}

/// The exclusive store lock of every `shard-N` directory already under
/// `base_dir`, by shard, taken before a writable open decides anything. A
/// lock still being released by a store closed in this process is waited for
/// briefly, as the value log does; a store open elsewhere is refused.
fn lock_existing_shards(
    base_dir: &Path,
    n_shards: usize,
) -> std::io::Result<HashMap<usize, skeg_platform::ExclusiveDirLock>> {
    const LOCK_WAIT: std::time::Duration = std::time::Duration::from_millis(500);
    const LOCK_POLL: std::time::Duration = std::time::Duration::from_millis(2);
    let mut locks = HashMap::new();
    let entries = match std::fs::read_dir(base_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(locks),
        Err(e) => return Err(e),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let Some(number) = name.to_str().and_then(|n| n.strip_prefix("shard-")) else {
            continue;
        };
        // The one spelling the layout accepts; another would map two
        // directories to one shard, and one of their locks would be lost.
        let Some(id) = number
            .parse::<usize>()
            .ok()
            .filter(|id| id.to_string() == number)
        else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{} is not the canonical name of a shard",
                    entry.path().display()
                ),
            ));
        };
        // Not one of this store's shards: nothing is written into it, and
        // the layout check refuses the store over it.
        if id >= n_shards {
            continue;
        }
        // Followed if a link, as the layout check and the shard's own open
        // follow it: a shard on another disk is locked like the others.
        if !std::fs::metadata(entry.path())?.is_dir() {
            continue;
        }
        let deadline = std::time::Instant::now() + LOCK_WAIT;
        let lock = loop {
            match skeg_platform::ExclusiveDirLock::acquire(&entry.path()) {
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(LOCK_POLL);
                }
                other => break other?,
            }
        };
        locks.insert(id, lock);
    }
    Ok(locks)
}

/// Test probes on the path of a writable open, run once each by the next
/// open that reaches `path`: the store's root after its preflight and layout
/// and before its shards start, and a shard's directory before it opens its
/// value log - the window a writable open must hold the store through.
#[cfg(test)]
pub(crate) type OpenProbe = (std::path::PathBuf, Box<dyn FnOnce() + Send>);
#[cfg(test)]
pub(crate) static OPEN_PROBES: Mutex<Vec<OpenProbe>> = Mutex::new(Vec::new());

/// Where a shard's worker is in its runtime's end: its work has returned,
/// its runtime is gone too, the task cells' credit it kept is released, or
/// it is returning.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RuntimeEnd {
    Ran,
    Gone,
    Released,
    Returned,
}

/// Called on a worker's own thread at each [`RuntimeEnd`], with all the
/// worker still holds: a test reads the budget there.
#[cfg(test)]
pub(crate) static RUNTIME_PROBE: Mutex<Option<Box<dyn Fn(RuntimeEnd) + Send>>> = Mutex::new(None);

#[cfg(test)]
pub(crate) fn runtime_probe(at: RuntimeEnd) {
    if let Some(probe) = RUNTIME_PROBE.lock().as_ref() {
        probe(at);
    }
}

/// Test probe: per store, what an open decided about unfinished catalogue
/// operations - the names it removes and those it blocks - once it decided.
#[cfg(test)]
pub(crate) static OPEN_DECISIONS: Mutex<Vec<(std::path::PathBuf, Vec<String>, Vec<String>)>> =
    Mutex::new(Vec::new());

/// A test's partial spawn: an open fails to spawn shard `at`, and each
/// started shard's worker waits at its start until the test lets it go,
/// then says when it has exited. Process-wide: its test runs alone in a
/// child.
#[cfg(test)]
pub(crate) mod spawn_fault {
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::sync::{Condvar, Mutex};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Event {
        /// Shard `k`'s worker is running, held at its start.
        Started(usize),
        /// Shard `k`'s worker has returned, everything it held dropped.
        Exited(usize),
        /// The open is about to join shard `k`'s worker.
        Joining(usize),
        /// The open has returned to its caller.
        Returned,
    }

    struct Armed {
        at: usize,
        events: Sender<Event>,
        released: bool,
    }

    static ARMED: Mutex<Option<Armed>> = Mutex::new(None);
    static RELEASED: Condvar = Condvar::new();

    /// Fail the spawn of shard `at`; the events come to the receiver.
    pub(crate) fn arm(at: usize) -> (Sender<Event>, Receiver<Event>) {
        let (tx, rx) = channel();
        *ARMED.lock().unwrap() = Some(Armed {
            at,
            events: tx.clone(),
            released: false,
        });
        (tx, rx)
    }

    /// Let every held worker go on.
    pub(crate) fn release() {
        if let Some(a) = ARMED.lock().unwrap().as_mut() {
            a.released = true;
        }
        RELEASED.notify_all();
    }

    fn send(e: Event) {
        if let Some(a) = ARMED.lock().unwrap().as_ref() {
            let _ = a.events.send(e);
        }
    }

    /// The spawn of shard `id`, refused when armed for it.
    pub(crate) fn spawn(id: usize) -> std::io::Result<()> {
        match ARMED.lock().unwrap().as_ref() {
            Some(a) if a.at == id => Err(std::io::Error::other(format!(
                "spawn_fault: shard {id}'s thread not spawned"
            ))),
            _ => Ok(()),
        }
    }

    pub(crate) fn joining(shard: usize) {
        send(Event::Joining(shard));
    }

    /// Shard `shard`'s worker at its start: held there until released. The
    /// guard says when the worker has exited.
    pub(crate) fn started(shard: usize) -> Exit {
        send(Event::Started(shard));
        let mut armed = ARMED.lock().unwrap();
        while armed.as_ref().is_some_and(|a| !a.released) {
            armed = RELEASED.wait(armed).unwrap();
        }
        Exit(shard)
    }

    pub(crate) struct Exit(usize);

    impl Drop for Exit {
        fn drop(&mut self) {
            send(Event::Exited(self.0));
        }
    }
}

/// Stop the shards an open started and wait for them: every inbox closed
/// first, so each worker leaves its loop, then every worker joined.
fn stop_started(
    senders: Vec<tokio::sync::mpsc::Sender<ShardMsg>>,
    handles: Vec<std::thread::JoinHandle<Result<(), String>>>,
) {
    drop(senders);
    #[allow(clippy::unused_enumerate_index)] // the index is the test build's
    for (_shard, h) in handles.into_iter().enumerate() {
        #[cfg(test)]
        spawn_fault::joining(_shard);
        let _ = h.join();
    }
}

/// Whether the workers note themselves in the test registries (each loop
/// entered, each log's active segment), which keep what they note for the
/// process: a gate of the whole process's heap, in a process of its own,
/// turns them off.
#[cfg(test)]
pub(crate) static TEST_REGISTRIES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

#[cfg(test)]
pub(crate) fn open_probe(at: &Path) {
    let probe = {
        let mut probes = OPEN_PROBES.lock();
        let i = probes.iter().position(|(p, _)| p == at);
        i.map(|i| probes.remove(i).1)
    };
    if let Some(probe) = probe {
        probe();
    }
}

/// Set of shards. Cheap to clone - clones share the same worker threads.
#[derive(Clone)]
pub struct ShardSet {
    inner: Arc<ShardSetInner>,
}

impl ShardSet {
    /// What the conversion that produced this store declared for its
    /// authentication and quotas; `None` for a store no conversion wrote.
    pub(crate) fn conversion(&self) -> Option<&crate::conversion_marker::Security> {
        self.inner.conversion.as_ref()
    }

    fn sender(&self, shard: usize) -> Result<Sender<ShardMsg>, ShardError> {
        self.inner
            .senders
            .lock()
            .get(shard)
            .cloned()
            .ok_or(ShardError::Unavailable)
    }

    #[cfg(test)]
    fn trigger_snapshot_tick_for_test(&self) {
        self.inner.snapshot_tick.tick.notify_one();
    }

    #[cfg(test)]
    fn snapshot_probe_for_test(&self) -> &LoopProbe {
        &self.inner.snapshot_tick
    }

    #[cfg(test)]
    fn trigger_compaction_tick_for_test(&self) {
        self.inner.compaction_tick.tick.notify_one();
    }

    #[cfg(test)]
    fn compaction_probe_for_test(&self) -> &LoopProbe {
        &self.inner.compaction_tick
    }

    /// `base_dir/shard-{id}/`.
    ///
    /// # Errors
    ///
    /// Returns an IO error if a worker thread cannot be spawned.
    ///
    /// # Panics
    ///
    /// Panics if `n_shards` is zero.
    pub fn open(base_dir: &Path, n_shards: usize) -> std::io::Result<Self> {
        Self::open_mode(base_dir, n_shards, false, QuantKind::Int8)
    }

    /// Open `n_shards` shards. With `read_only`, every shard rejects mutations
    /// (KV and vector) and skips background compaction/snapshots: this serves
    /// an offline-built index at its clean resident footprint. `tier` is the
    /// compatibility default for legacy registries with no recorded kind. A
    /// recorded kind takes precedence; legacy PQ is refused until the server
    /// has a qualified durable model format.
    ///
    /// # Errors
    ///
    /// Returns an IO error if a worker thread cannot be spawned.
    ///
    /// # Panics
    ///
    /// Panics if `n_shards` is zero.
    pub fn open_mode(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        tier: QuantKind,
    ) -> std::io::Result<Self> {
        Self::open_mode_with_workers(base_dir, n_shards, read_only, tier, 0)
    }

    /// Like [`open_mode`](Self::open_mode), with optional dedicated VSEARCH
    /// workers per shard. `workers == 0` keeps searches inline. `workers > 0`
    /// creates that many workers per shard and rejects overload before scatter.
    ///
    /// Tradeoff: with the pool enabled, KV latency under mixed VSEARCH+KV
    /// load no longer queues behind multi-ms vector searches; in exchange
    /// the `VindexSet` is touched under a `RwLock` (uncontended ~10ns on M1).
    ///
    /// # Errors
    ///
    /// Returns an IO error if a worker thread cannot be spawned.
    ///
    /// # Panics
    ///
    /// Panics if `n_shards` is zero.
    pub fn open_mode_with_workers(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        tier: QuantKind,
        workers: usize,
    ) -> std::io::Result<Self> {
        Self::open_mode_full(base_dir, n_shards, read_only, tier, workers, false)
    }

    /// Like [`open_mode_with_workers`](Self::open_mode_with_workers), plus
    /// the opt-in `mmap_tier` and `mmap_graph` flags that swap, respectively,
    /// the `TurboQuant` codes buffer and the graph Node array for memory-mapped
    /// views at open time. Other tiers (`int8`, `pq`) are unaffected by
    /// `mmap_tier`; `mmap_graph` applies to any disk VINDEX regardless of
    /// tier (the graph file format is the same).
    ///
    /// # Errors
    ///
    /// Returns an IO error if a worker thread cannot be spawned.
    ///
    /// # Panics
    ///
    /// Panics if `n_shards` is zero.
    pub fn open_mode_full(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        tier: QuantKind,
        workers: usize,
        mmap_tier: bool,
    ) -> std::io::Result<Self> {
        Self::open_mode_full_mmap(
            base_dir, n_shards, read_only, tier, workers, mmap_tier, false,
        )
    }

    /// All-knobs constructor. Adds `mmap_graph` to
    /// [`open_mode_full`](Self::open_mode_full).
    ///
    /// # Errors
    ///
    /// Returns an IO error if a worker thread cannot be spawned.
    ///
    /// # Panics
    ///
    /// Panics if `n_shards` is zero.
    pub fn open_mode_full_mmap(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        tier: QuantKind,
        workers: usize,
        mmap_tier: bool,
        mmap_graph: bool,
    ) -> std::io::Result<Self> {
        let memory = Arc::new(
            crate::memory::MemoryGovernor::platform(None, None).map_err(std::io::Error::other)?,
        );
        Self::open_mode_full_governed(
            base_dir, n_shards, read_only, tier, workers, mmap_tier, mmap_graph, memory,
        )
    }

    /// [`ShardSet::open_mode_full_mmap`] under the governor the server's
    /// configuration built, registered as the one both telemetry surfaces
    /// read.
    ///
    /// # Errors
    ///
    /// As `ShardSet::open_full_with_memory`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_mode_full_governed(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        tier: QuantKind,
        workers: usize,
        mmap_tier: bool,
        mmap_graph: bool,
        memory: Arc<crate::memory::MemoryGovernor>,
    ) -> std::io::Result<Self> {
        // A test that supplies its own governor through the seam below
        // registers it itself.
        memory.register_metrics();
        Self::open_full_with_memory(
            base_dir, n_shards, read_only, tier, workers, mmap_tier, mmap_graph, memory,
        )
    }

    /// [`ShardSet::open_mode_full_mmap`] with the memory governor supplied, so a
    /// test can hand it a budget it controls instead of the machine's.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the layout refuses, a shard fails to open, or a
    /// worker thread cannot be spawned.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_full_with_memory(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        tier: QuantKind,
        workers: usize,
        mmap_tier: bool,
        mmap_graph: bool,
        memory: Arc<crate::memory::MemoryGovernor>,
    ) -> std::io::Result<Self> {
        Self::open_with(
            base_dir,
            n_shards,
            read_only,
            tier,
            workers,
            mmap_tier,
            mmap_graph,
            memory,
            Activation::Gate,
            Vec::new(),
            skeg_core::new_shared_disk(),
        )
    }

    /// The converter's open of the destination it is writing: refused
    /// unless the conversion is in progress there (`CONVERTING`, no
    /// manifest), where every other open is refused. Only the converter
    /// calls it, holding the source's locks; the shards' own locks are taken
    /// as by any open. A store opened so may write the converted records of
    /// the reserved namespace ([`ShardSet::set_converted`]).
    ///
    /// # Errors
    ///
    /// Not a conversion in progress, or any error of an ordinary open.
    #[cfg(test)]
    pub(crate) fn open_for_conversion(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        governor: Arc<crate::memory::MemoryGovernor>,
    ) -> std::io::Result<Self> {
        Self::open_for_conversion_admitted(
            base_dir,
            n_shards,
            read_only,
            governor,
            Vec::new(),
            skeg_core::new_shared_disk(),
        )
    }

    /// [`Self::open_for_conversion`], each shard's disk indexes admitted
    /// before they load: shard `i` opens them out of `admitted[i]`, each at
    /// its bound ([`admitted_index_bytes`]), and gives back what is left
    /// once it is ready. Without a promise a shard's indexes are accounted
    /// for once loaded, as in any open.
    ///
    /// # Errors
    ///
    /// As [`Self::open_for_conversion`], and an index whose files need more
    /// than its shard was given, or that holds more than its bound once open.
    pub(crate) fn open_for_conversion_admitted(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        governor: Arc<crate::memory::MemoryGovernor>,
        admitted: Vec<crate::memory::MemoryReservation>,
        disk_counter: skeg_core::SharedTenantDisk,
    ) -> std::io::Result<Self> {
        let memory = governor;
        Self::open_with(
            base_dir,
            n_shards,
            read_only,
            crate::DEFAULT_RW_TIER,
            0,
            false,
            false,
            memory,
            Activation::Converting,
            admitted,
            disk_counter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_with(
        base_dir: &Path,
        n_shards: usize,
        read_only: bool,
        tier: QuantKind,
        workers: usize,
        mmap_tier: bool,
        mmap_graph: bool,
        memory: Arc<crate::memory::MemoryGovernor>,
        activation: Activation,
        admitted: Vec<crate::memory::MemoryReservation>,
        disk_counter: skeg_core::SharedTenantDisk,
    ) -> std::io::Result<Self> {
        // The routed writes' owner runtime: the opener's, unless the
        // governor already has one. Bound once, never replaced.
        if let Ok(owner) = tokio::runtime::Handle::try_current() {
            routed_pool::bind_owner(&memory, owner);
        }
        // The store declares its own shape, and this is the ONE place that
        // asks. A caller's `n_shards` is a request, not an authority: if the
        // manifest disagrees, or the directories disagree with the manifest,
        // the open refuses instead of picking a winner. Read-only opens never
        // write - serve mode runs over copies an operator may have mounted
        // read-only, and over stores older than the manifest itself.
        //
        // The request goes through the same bound as the file does. It reaches
        // the same loop below - one OS thread and one channel per shard - so a
        // caller asking for ten million is refused for the same reason a file
        // declaring ten million is, and by the same code.
        // A writable open holds every existing shard before it judges the
        // store, and hands each lock to its shard: what the checks below
        // saw is what the shards open, and a store held elsewhere is refused
        // before the layout or anything else is written. All or none: a
        // lock that cannot be had releases the ones already taken.
        // A conversion's destination first, in every mode, and before any
        // lock (taking one creates a shard's missing lock file): one that did
        // not conclude is not a store at all, and nothing is written into it.
        let conversion = match activation {
            Activation::Gate => crate::conversion_marker::gate(base_dir)?,
            Activation::Converting => {
                crate::conversion_marker::require_converting(base_dir)?;
                None
            }
        };
        let mut locks = if read_only {
            HashMap::new()
        } else {
            lock_existing_shards(base_dir, n_shards)?
        };
        if !read_only {
            recovery::refuse_stores_needing_conversion(base_dir)?;
        }
        let mode = if read_only {
            crate::layout_manifest::OpenMode::ReadOnly
        } else {
            crate::layout_manifest::OpenMode::ReadWrite {
                requested_shards: crate::layout_manifest::ShardCount::checked(
                    n_shards,
                    "this open",
                )?,
            }
        };
        let layout = crate::layout_manifest::LayoutManifest::open_or_migrate(base_dir, mode)?;
        let owner_prefixed_keys = layout.owner_prefixed_keys();
        let n_shards = layout.shard_count().get();
        skeg_vector::process_query_cache().set_shards(n_shards);
        #[cfg(test)]
        open_probe(base_dir);
        let mut senders = Vec::with_capacity(n_shards);
        let mut handles = Vec::with_capacity(n_shards);
        // Readiness barrier: each shard reports its startup outcome once recovery
        // is done. We block below until all have, so `open` (and the caller's
        // bind-after-open) means "queryable": no phantom stall on the first
        // query. A shard that fails to open its store reports `Err` and aborts
        // the whole open.
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<ShardReady, String>>();
        // One vector quota shared across all shards: a tenant's vectors are
        // spread over shards by id, so the counter must aggregate cross-shard.
        let quota = Arc::new(crate::quota::TenantVectorQuota::new());
        // The semantic routers, loaded BEFORE the shards start rather than
        // after they report ready: which indexes are routed decides how each
        // shard has to report its rows for the quota rebuild, and a shard
        // cannot know - the sidecars sit beside the shard directories, not
        // inside them.
        let routers = load_routers(base_dir, n_shards)?;
        let routed: Arc<HashSet<String>> = Arc::new(routers.keys().cloned().collect());
        let vsearch_admission = (workers > 0).then(|| Arc::new(Semaphore::new(workers)));
        // `disk_counter`: one, shared across all shards, so the disk quota is
        // global per tenant (a tenant's keys spread over shards by hash).
        // Catalogue fan-outs that never finished, decided ONCE and here, because
        // the decision needs to see every shard's registry and no shard can.
        //
        // `k` is the number of shards still listing the name. `k < n` means the
        // fan-out reached some and not others, and undoing a create is the same
        // action as finishing a drop: remove it. `k == n` means nothing was
        // removed anywhere - a create that succeeded unacknowledged, which is
        // undone, or a DROP THE STORE REFUSED, whose index is whole and whose
        // caller was told it failed. Removing that one would turn a refused
        // drop into a silent deletion.
        //
        // A read-only open decides the same and acts on none of it: it refuses
        // over a name still catalogued, and leaves the rest as found below.
        let mut blocked: Vec<String> = Vec::new();
        let in_flight: Vec<String> = {
            let mut remove = Vec::new();
            for (op, name) in crate::catalog_intent::pending(base_dir)? {
                // Fail-closed: a registry that will not parse cannot be
                // counted as "does not have it", which would turn a refused
                // drop into a deletion. The shard open refuses on it too.
                let listed = shards_listing(base_dir, n_shards, &name)?;
                // An alter nobody acknowledged did not happen: every shard
                // gets the contract the index had, before any opens it. A
                // reader is refused only over shards that disagree.
                if let crate::catalog_intent::Op::Alter(old) = op {
                    if !read_only {
                        tracing::warn!(index = %name, "undoing an unfinished alter");
                        for id in 0..n_shards {
                            registry::restore_contract(
                                &base_dir.join(format!("shard-{id}")),
                                &name,
                                &old,
                            )?;
                        }
                    } else if !contracts_agree(base_dir, n_shards, &name)? {
                        blocked.push(name);
                    }
                    continue;
                }
                // A drop the store refused on EVERY shard removed nothing and
                // left its index whole. Everything else needs finishing.
                let settled = op == crate::catalog_intent::Op::Drop && listed == n_shards;
                if !settled {
                    if listed > 0 {
                        tracing::warn!(
                            index = %name,
                            listed_on = listed,
                            of = n_shards,
                            "resolving an unfinished catalogue operation by removing the index"
                        );
                        // An index still catalogued somewhere is a half-state a
                        // reader cannot fix, which is what a read-only open
                        // refuses over. At `listed == 0` there is nothing left
                        // to serve, so nothing to refuse.
                        blocked.push(name.clone());
                    }
                    // Kept even at `listed == 0`, where no catalogue entry is
                    // left to remove: a crash between that removal and the blob
                    // sweep leaves exactly this state, and dropping it here
                    // orphans those blobs for good.
                    remove.push(name);
                }
            }
            remove
        };
        #[cfg(test)]
        OPEN_DECISIONS
            .lock()
            .push((base_dir.to_path_buf(), in_flight.clone(), blocked.clone()));
        // A read-only open can DECIDE - reading registries writes nothing - but
        // it cannot act, so it refuses rather than serve around a half-state.
        //
        // Skipping those names at open was tried and is NOT a guard: the first
        // query reopens the index lazily from the registry, so the store served
        // it anyway. Measured, `resident=0` right after the open and fifteen
        // rows out of the next search. A guard that reads as protection and is
        // not one is worse than no guard.
        if read_only && !blocked.is_empty() {
            return Err(std::io::Error::other(format!(
                "read-only open refused: {} has unfinished catalogue operations on {}; open it writable once to resolve them",
                base_dir.display(),
                blocked.join(", ")
            )));
        }
        // What is left for a read-only open is a name no shard lists: nothing
        // to serve, and nothing for it to resolve - intent, registries,
        // directories and blobs stay for a writable open.
        let in_flight = if read_only { Vec::new() } else { in_flight };

        #[cfg(test)]
        let snapshot_tick = Arc::new(LoopProbe::default());
        #[cfg(test)]
        let compaction_tick = Arc::new(LoopProbe::default());

        let mut admitted = admitted.into_iter();
        for id in 0..n_shards {
            let dir = base_dir.join(format!("shard-{id}"));
            let admitted = admitted.next();
            let in_flight = in_flight.clone();
            let (tx, rx) = tokio::sync::mpsc::channel::<ShardMsg>(SHARD_INBOX_CAPACITY);
            let quota = quota.clone();
            let memory = memory.clone();
            let disk_counter = disk_counter.clone();
            let routed = routed.clone();
            let converting = activation == Activation::Converting;
            let ready_tx = ready_tx.clone();
            let lock = locks.remove(&id);
            #[cfg(test)]
            let snapshot_tick = snapshot_tick.clone();
            #[cfg(test)]
            let compaction_tick = compaction_tick.clone();
            #[cfg(test)]
            let refused = spawn_fault::spawn(id).err();
            #[cfg(not(test))]
            let refused: Option<std::io::Error> = None;
            let spawned = match refused {
                Some(e) => Err(e),
                None => std::thread::Builder::new()
                    .name(format!("skeg-shard-{id}"))
                    .spawn(move || {
                        worker::run_shard(
                            id,
                            dir,
                            rx,
                            read_only,
                            converting,
                            tier,
                            workers,
                            mmap_tier,
                            mmap_graph,
                            #[cfg(test)]
                            snapshot_tick,
                            #[cfg(test)]
                            compaction_tick,
                            quota,
                            memory,
                            disk_counter,
                            in_flight,
                            routed,
                            lock,
                            admitted,
                            ready_tx,
                        )
                    }),
            };
            let handle = match spawned {
                Ok(handle) => handle,
                // The shards already started hold their stores, which the
                // caller's credit covers until this returns: they stop first.
                Err(e) => {
                    stop_started(senders, handles);
                    return Err(e);
                }
            };
            senders.push(tx);
            handles.push(handle);
        }
        drop(ready_tx); // only shard threads hold senders now
        let mut fatal: Option<String> = None;
        let mut reports: Vec<ShardReady> = Vec::with_capacity(n_shards);
        for _ in 0..n_shards {
            // Each shard signals exactly once: `Ok` when queryable, `Err` when
            // its store could not be opened. recover_vindexes never panics (an
            // index that will not open fails the shard's open, reported as
            // `Err`), so this always gets its n signals.
            // A hard panic before signalling (e.g. OOM) drops the sender and
            // yields a recv error, which we treat as a failed shard.
            match ready_rx.recv() {
                Ok(Ok(report)) => reports.push(report),
                Ok(Err(msg)) => {
                    fatal.get_or_insert(msg);
                }
                Err(_) => {
                    fatal.get_or_insert_with(|| "a shard died before signalling".to_owned());
                }
            }
        }
        if let Some(msg) = fatal {
            // Abort startup: the shard threads exit and release their store
            // locks before we return (and free the lock for a retry).
            stop_started(senders, handles);
            return Err(std::io::Error::other(format!(
                "shard startup failed: {msg}"
            )));
        }
        report_copies_that_are_not_one_index(&reports, n_shards);
        // ── The vector quota, put back before anything can spend it ──────
        //
        // `TenantVectorQuota` is process state and starts every open empty.
        // Left that way, a tenant sitting at its limit would get its whole
        // budget back by restarting the server: the limit would be a limit
        // per uptime. The shards have just counted what they hold; this is
        // where the halves are added up.
        //
        // Still inside the barrier. Every shard has reported and none has
        // served a request, `open` has not returned, and the listener binds
        // after it does - so no write is admitted against a count that is not
        // yet in place. Read-only opens report nothing and rebuild nothing:
        // they admit no writes.
        let mut per_tenant: HashMap<u128, u64> = HashMap::new();
        for report in &reports {
            for (name, rows) in &report.counts {
                *per_tenant.entry(tenant_of_scoped_index(name)).or_default() += rows;
            }
        }
        // A routed index is the case a per-shard count cannot answer: a
        // boundary replica is a second PHYSICAL copy of one LOGICAL row, and
        // a crash between a move's write to the destination and the delete of
        // its source leaves another. Adding the shards up would charge the
        // tenant twice for a row it has once - and a restart is exactly when
        // both of those states are on disk.
        //
        // So: one entry per logical id, across every shard that holds a copy,
        // which is the same rule `rebuild_owner_maps` applies when it decides
        // who is primary. The dedup is done here rather than by calling that
        // function because `open` is synchronous - it cannot await a request
        // round trip - and because the answer needed here is a cardinality,
        // not a placement.
        let mut ids: HashMap<&str, HashSet<u64>> = HashMap::new();
        for report in &reports {
            for (name, shard_ids) in &report.routed_ids {
                ids.entry(name.as_str())
                    .or_default()
                    .extend(shard_ids.iter().copied());
            }
        }
        for (name, ids) in ids {
            *per_tenant.entry(tenant_of_scoped_index(name)).or_default() += ids.len() as u64;
        }
        for (tenant, count) in per_tenant {
            quota.rebuild(tenant, count);
        }
        let set = Self {
            inner: Arc::new(ShardSetInner {
                converting: activation == Activation::Converting,
                memory_placement: skeg_vector::Placement {
                    mmap_tier,
                    mmap_graph,
                },
                memory_profile: std::sync::OnceLock::new(),
                index_settings: std::sync::OnceLock::new(),
                owner_prefixed_keys,
                senders: Mutex::new(senders),
                handles: Mutex::new(handles),
                shutdown_result: std::sync::OnceLock::new(),
                vsearch_admission,
                vsearch_deadline_ms: std::sync::atomic::AtomicU64::new(
                    vsearch_deadline().as_millis() as u64,
                ),
                n: n_shards,
                conversion,
                read_only,
                quota,
                disk_counter,
                root: base_dir.to_path_buf(),
                routers: parking_lot::RwLock::new(routers),
                owners: Arc::new(parking_lot::RwLock::new(HashMap::new())),
                versions: parking_lot::RwLock::new(HashMap::new()),
                memory: memory.clone(),
                catalog: tokio::sync::Mutex::new(()),
                alter: tokio::sync::Mutex::new(()),
                consolidates: parking_lot::Mutex::new(HashMap::new()),
                owner_locks: (0..OWNER_STRIPES)
                    .map(|_| tokio::sync::Mutex::new(()))
                    .collect(),
                placement: parking_lot::Mutex::new(HashMap::new()),
                placement_jobs: Arc::new(tokio::sync::Semaphore::new(1)),
                #[cfg(test)]
                snapshot_tick,
                #[cfg(test)]
                compaction_tick,
            }),
        };
        // Every shard has now applied the decision against its own registry (it
        // happens before it reports ready), so what is left is the
        // coordinator's own derived state and the record itself.
        //
        // The router sidecar goes with the index: it is what a recreated name
        // would inherit stale centroids and a stale owner map from, and this is
        // the one path that removes an index without going through
        // `vindex_drop`. A failure is logged, not fatal - the catalogue is
        // already consistent, and a stale sidecar is a lesser fault than a
        // store that refuses to open.
        if !read_only {
            for name in &in_flight {
                // No await here, and none needed: `open` has not handed this
                // set to anybody, so there is no placement to order against.
                if let Err(e) = set.drop_router_state_locked(name) {
                    error!("router state of resolved vindex '{name}' not removed: {e}");
                }
            }
            for (_, name) in crate::catalog_intent::pending(base_dir)? {
                set.writable()
                    .map_err(std::io::Error::other)?
                    .clear_intent(&name)?;
            }
        }
        Ok(set)
    }

    /// The process-wide memory governor, for reporting.
    #[must_use]
    pub fn memory(&self) -> &Arc<crate::memory::MemoryGovernor> {
        &self.inner.memory
    }

    /// Stop every shard, drain work already accepted, flush its active
    /// committer and join all worker threads.
    ///
    /// The method is idempotent and linearizable: the first caller starts one
    /// coordinator; concurrent and later callers observe its same terminal
    /// result. Calls through any surviving clone fail with `Unavailable` once
    /// shutdown has begun.
    pub async fn shutdown(&self) -> Result<(), ShardShutdownError> {
        let mut result = self
            .inner
            .shutdown_result
            .get_or_init(|| {
                let senders = std::mem::take(&mut *self.inner.senders.lock());
                drop(senders);
                let handles = std::mem::take(&mut *self.inner.handles.lock());
                let (tx, rx) = tokio::sync::watch::channel(None);
                // The coordinator owns the handles independently of the first
                // waiter. Cancelling that waiter cannot orphan an in-progress
                // durable barrier or make the next caller answer early.
                tokio::spawn(async move {
                    let joined = join_shard_workers(handles).await;
                    tx.send_replace(Some(joined));
                });
                rx
            })
            .clone();
        loop {
            if let Some(done) = result.borrow_and_update().clone() {
                return done;
            }
            result.changed().await.map_err(|e| ShardShutdownError {
                failures: vec![format!("shutdown coordinator disappeared: {e}")],
            })?;
        }
    }

    /// Serve mode: every mutation is refused by the shards. What the
    /// capabilities map reports as `access_mode`.
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.inner.read_only
    }

    /// Where this process asks its disk indexes to keep graph and codes.
    #[must_use]
    pub fn placement(&self) -> skeg_vector::Placement {
        self.inner.memory_placement
    }

    /// Name the memory profile [`placement`](Self::placement) came from, once.
    pub fn set_memory_profile(&self, profile: &'static str) {
        let _ = self.inner.memory_profile.set(profile);
    }

    /// Give the wire creates their `index_defaults` and templates, once.
    pub fn set_index_settings(&self, settings: crate::index_settings::IndexSettings) {
        let _ = self.inner.index_settings.set(settings);
    }

    /// The `index_defaults` and templates in force: the built-in ones unless
    /// some were given.
    #[must_use]
    pub fn index_settings(&self) -> &crate::index_settings::IndexSettings {
        self.inner
            .index_settings
            .get_or_init(crate::index_settings::IndexSettings::builtin)
    }

    /// The memory profile in force: `latency` unless one was named.
    #[must_use]
    pub fn memory_profile(&self) -> &'static str {
        self.inner
            .memory_profile
            .get()
            .copied()
            .unwrap_or("latency")
    }

    /// Number of shards.
    #[must_use]
    pub fn n_shards(&self) -> usize {
        self.inner.n
    }

    /// [`call`](Self::call) for a test that drives one request at a time, so
    /// that a page contract can be asserted where it is produced rather than
    /// through what a whole reshard happens to move.
    #[cfg(test)]
    pub(in crate::shard) async fn call_for_test(
        &self,
        shard: usize,
        req: ShardReq,
    ) -> Result<ShardResp, ShardError> {
        self.call(shard, req).await
    }

    /// What every message to a shard is sent as. A store being converted
    /// runs on one budget: a request without credit of its own carries one
    /// for its task and its reply, taken here - before the reply's channel
    /// is made - and given back when the shard reaps the task. A write of
    /// data comes only as a converted write, with its credit.
    fn admit(&self, req: ShardReq) -> Result<ShardReq, ShardError> {
        match req {
            ShardReq::Held { .. } => Ok(req),
            // A write's data is charged by the converted write that carries it;
            // an ordinary one would hold its data on no credit at all.
            ShardReq::Set(..)
            | ShardReq::SetMany(..)
            | ShardReq::Append(..)
            | ShardReq::IncrBy(..)
            | ShardReq::Del(..)
            | ShardReq::Vset { .. }
            | ShardReq::Vdel { .. }
                if self.inner.converting =>
            {
                Err(ShardError::InvalidRequest(
                    "a store being converted takes only converted writes, each on its data's credit".to_owned(),
                ))
            }
            req if self.inner.converting => {
                let credit = self
                    .inner
                    .memory
                    .try_reserve(conversion::request_bytes())
                    .map_err(|e| ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(e)))?;
                Ok(ShardReq::Held { req: Box::new(req), credit })
            }
            req => Ok(req),
        }
    }

    /// The channel a request's answer comes back on. For a request that
    /// carries credit, the caller's end comes with its own promise for the
    /// channel's block: freed by whichever end goes last, the block is
    /// covered by the worker's credit while the worker holds its end and by
    /// this while the caller holds its own.
    // The block is promised twice while both ends live; one promise would need
    // its last owner known in advance.
    fn reply_channel(
        &self,
        req: &ShardReq,
    ) -> Result<(oneshot::Sender<ShardResp>, Reply), ShardError> {
        let credit = match req {
            ShardReq::Held { .. } => {
                Some(self.inner.memory.try_reserve(reply_bytes()).map_err(|e| {
                    ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(e))
                })?)
            }
            _ => None,
        };
        let (tx, rx) = oneshot::channel();
        Ok((
            tx,
            Reply {
                rx,
                _credit: credit,
            },
        ))
    }

    async fn call(&self, shard: usize, req: ShardReq) -> Result<ShardResp, ShardError> {
        self.call_via(|| self.sender(shard), req).await
    }

    /// The catalogue lock, when `result` found the index on some shards and
    /// not the others, or under different contracts; the caller asks again
    /// while it holds it. CREATE, DROP and ALTER change an index on every
    /// shard under this lock, so an index caught halfway by one of them is
    /// whole or gone once the lock is free, and one still partial with the
    /// lock held is a real fault. An alter whose caller went away halfway is
    /// undone here. Never called with the lock held: the wait would never end.
    async fn wait_if_partial<T>(
        &self,
        name: &str,
        result: &Result<T, ShardError>,
    ) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        match result {
            Err(ShardError::IndexIncomplete { .. }) => Some(self.inner.catalog.lock().await),
            Err(ShardError::IndexInconsistent { .. }) => {
                let catalog = self.inner.catalog.lock().await;
                if let Ok(writable) = self.writable()
                    && let Err(e) = self.undo_alter(&writable, name, &self.no_codes()).await
                {
                    error!("an unfinished alter of '{name}' was not undone: {e}");
                }
                Some(catalog)
            }
            _ => None,
        }
    }

    /// [`call`](Self::call) through a sender the caller kept: an admitted
    /// routed write still reaches its shards once a shutdown has taken the
    /// set's.
    async fn call_on(
        &self,
        senders: &[Sender<ShardMsg>],
        shard: usize,
        req: ShardReq,
    ) -> Result<ShardResp, ShardError> {
        self.call_via(
            || senders.get(shard).cloned().ok_or(ShardError::Unavailable),
            req,
        )
        .await
    }

    /// The routed writes' pool: the governor's, made with the first routed
    /// write on any store it governs.
    fn routed_pool(&self) -> Result<Arc<routed_pool::Pool<vector::RoutedWrite>>, ShardError> {
        routed_pool::Pool::scope(&self.inner.memory, ROUTED_WRITES)
    }

    async fn call_via(
        &self,
        sender: impl FnOnce() -> Result<Sender<ShardMsg>, ShardError>,
        req: ShardReq,
    ) -> Result<ShardResp, ShardError> {
        let req = self.admit(req)?;
        let (tx, rx) = self.reply_channel(&req)?;
        // A bounded `send` awaits if the shard inbox is full: backpressure.
        sender()?
            .send(ShardMsg::new(req, tx))
            .await
            .map_err(|_| ShardError::Unavailable)?;
        rx.await.map_err(|_| ShardError::Unavailable)
    }

    /// Test probe: whether shard `shard` holds this vindex OPEN with its
    /// payload index loaded. `None` when the index is not open there at
    /// all - after an eviction the entry is gone from the map until a
    /// request reopens it, and "not open" is itself proof that no payload
    /// index was built. Lives here because `ShardReq` and `call` are
    /// internal to this module and a test outside it cannot reach them.
    #[cfg(test)]
    pub(crate) async fn payload_index_loaded(&self, shard: usize, name: &str) -> Option<bool> {
        match self
            .call(
                shard,
                ShardReq::PayloadLoaded {
                    name: name.to_owned(),
                },
            )
            .await
        {
            Ok(ShardResp::Count(n)) => Some(n == 1),
            Ok(ShardResp::Err(_)) => None,
            _ => panic!("PayloadLoaded answered neither a count nor an error"),
        }
    }

    /// Which shard each id lives on: `(primary, replica)` per id, in the
    /// order given. Diagnostic, and the enabling piece for a benchmark that
    /// must SHOW its placement instead of claiming to be representative: a
    /// uniformly-placed corpus and a semantically-resharded one need
    /// completely different per-shard budgets, and only the second is what
    /// production looks like.
    ///
    /// # Errors
    ///
    /// Returns an error if the name is invalid or a shard is unavailable.
    pub async fn owners_of(
        &self,
        name: &str,
        ids: &[u64],
    ) -> Result<Vec<(u8, Option<u8>)>, ShardError> {
        validate_vindex_name(name)?;
        // One guard for the whole list: two ids answered from two different
        // maps is a report of a placement that never existed.
        let placement = self.placement_shared(name).await?;
        Ok(ids
            .iter()
            .map(|&id| {
                self.owner_entry_at(&placement, name, id).map_or_else(
                    || {
                        // Unrouted vindex: placement is computable from the id.
                        #[allow(clippy::cast_possible_truncation)] // n <= 255 shards
                        (shard_for(&id.to_le_bytes(), self.inner.n) as u8, None)
                    },
                    |(p, r, _)| (p, r),
                )
            })
            .collect())
    }

    /// Rebuild the id -> owner-shard map for every routed vindex by asking
    /// each shard for its live ids. Called once after open.
    ///
    /// The primary is the copy with the HIGHEST VERSION, not the first one
    /// seen. The first seen is the lowest shard number, so a restart would
    /// promote whichever copy of a duplicated row happens to sit lower - and a
    /// duplicate is a normal state here, left by a crash mid-move or a cleanup
    /// that failed after an overwrite committed elsewhere. Half the time the
    /// promoted copy would be the one the overwrite replaced, and every read
    /// after the restart would return it. Equal versions go to the lowest
    /// shard, so a set where nothing is versioned still has a deterministic
    /// primary.
    ///
    /// It also seeds this index's version allocator past everything on disk,
    /// which is what makes a user write after a restart beat every copy that
    /// already exists.
    ///
    /// Each index is rebuilt under its OWN exclusive placement authority, and
    /// the lock is dropped between names: one tenant's rebuild must not stall
    /// another tenant's point ops.
    ///
    /// # Errors
    ///
    /// A shard being unavailable.
    pub async fn rebuild_owner_maps(&self) -> Result<(), ShardError> {
        let names: Vec<String> = self.inner.routers.read().keys().cloned().collect();
        for name in names {
            let mut g = self.placement_exclusive(&name).await;
            self.rebuild_owner_map_locked(&name, &mut g, None).await?;
        }
        Ok(())
    }

    /// [`rebuild_owner_maps`](Self::rebuild_owner_maps) for ONE index.
    ///
    /// What a reshard wants at the end of its run: it touched one index, and
    /// taking every other routed index's authority to rebuild maps nothing
    /// changed would block their tenants for nothing.
    ///
    /// # Errors
    ///
    /// A shard being unavailable.
    pub async fn rebuild_owner_map(&self, name: &str) -> Result<(), ShardError> {
        if !self.inner.routers.read().contains_key(name) {
            return Ok(());
        }
        let mut g = self.placement_exclusive(name).await;
        self.rebuild_owner_map_locked(name, &mut g, None).await
    }

    /// The per-name body: scan every shard, then publish - all of it under the
    /// caller's EXCLUSIVE authority for this index. The scan awaits one round
    /// trip per shard; the authority must span that window so publishing the
    /// rebuilt map cannot undo a concurrent point operation.
    ///
    /// `via`: the senders an admitted routed write kept, for a rebuild it
    /// runs; `None` reaches the shards through the set's.
    async fn rebuild_owner_map_locked(
        &self,
        name: &str,
        epoch: &mut PlacementExclusive,
        via: Option<&[Sender<ShardMsg>]>,
    ) -> Result<(), ShardError> {
        {
            let name = name.to_owned();
            let mut map: OwnerMap = ahash::AHashMap::new();
            let mut highest = 0u64;
            for shard in 0..self.inner.n {
                let req = ShardReq::LiveIds { name: name.clone() };
                match match via {
                    Some(senders) => self.call_on(senders, shard, req).await?,
                    None => self.call(shard, req).await?,
                } {
                    ShardResp::LiveIds(LiveIdsAnswer::Held { ids, high_water }) => {
                        // The shard's own high-water, not the maximum over the
                        // live ids: a row deleted right after it was written
                        // leaves its version only in a tombstone, and seeding
                        // the allocator below that hands the next write to
                        // that id a version the tombstone beats - a write
                        // acknowledged and dropped.
                        highest = highest.max(high_water);
                        for (id, version) in ids {
                            match map.entry(id) {
                                std::collections::hash_map::Entry::Occupied(mut e) => {
                                    let (primary, _, live) = *e.get();
                                    if version > live {
                                        // The NEWER copy takes the primary
                                        // slot and demotes the one that was
                                        // there.
                                        e.insert((shard as u8, Some(primary), version));
                                    } else {
                                        e.get_mut().1 = Some(shard as u8);
                                    }
                                }
                                std::collections::hash_map::Entry::Vacant(e) => {
                                    e.insert((shard as u8, None, version));
                                }
                            }
                        }
                    }
                    // A shard that genuinely does not have the index yet.
                    ShardResp::LiveIds(LiveIdsAnswer::Absent) => {}
                    // One that has it and cannot read it. Building the map
                    // without its rows leaves the allocator seeded BELOW the
                    // versions that shard holds, and the next user write to
                    // one of them is refused as superseded at the
                    // destination - a `+OK` for a write that never happened.
                    // There is no answer here that is better than refusing.
                    ShardResp::LiveIds(LiveIdsAnswer::Unreadable(why)) => {
                        return Err(why.into_error(&name));
                    }
                    ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                    ShardResp::Refused(e) => return Err(e),
                    _ => return Err(ShardError::Unavailable),
                }
            }
            // Past everything on disk, so the next user write to this index
            // beats every copy the rebuild just saw.
            self.observe_version(&name, highest);
            // Every shard has been scanned and nothing is published yet: the
            // one instant at which a point op could still be reading the map
            // this line is about to throw away - if it were not holding the
            // exclusive authority, which it is. A test parks here and decides
            // what runs during it; the answer must be "nothing that touches
            // this index's placement".
            crate::gate_at!(crate::failpoint::PlacementFailpoint::OwnerMapPublish, &name);
            self.inner.owners.write().insert(name, map);
            // Internal, never on the wire: a placement decision read and
            // committed under one shared guard is by construction in a single
            // epoch, and this is what a reshard row asserts against.
            **epoch = epoch.wrapping_add(1);
        }
        Ok(())
    }

    /// Tombstone the vector for `id` in `name`. Routes by `id`.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is missing or the shard is unavailable.
    /// The stripe serialising routed point ops on `(name, id)`. Hashing the
    /// index name in too keeps equal ids across different indexes - and
    /// adversarial id distributions - from serialising on the same stripe.
    ///
    /// This vindex's version allocator, created empty on first use.
    fn version_counter(&self, name: &str) -> Arc<std::sync::atomic::AtomicU64> {
        if let Some(c) = self.inner.versions.read().get(name) {
            return c.clone();
        }
        self.inner
            .versions
            .write()
            .entry(name.to_owned())
            .or_insert_with(|| Arc::new(std::sync::atomic::AtomicU64::new(0)))
            .clone()
    }

    /// Allocate the version of a user write to `name`, never below `at_least`.
    ///
    /// The floor is what makes this safe without a durable counter: `at_least`
    /// is the version the caller already knows for the row, so a value read
    /// off disk can never be reissued even if the allocator was seeded from a
    /// map that had not seen it. The result is strictly greater, so a user
    /// write always beats every copy of the row that already exists.
    fn next_version(&self, name: &str, at_least: u64, id: u64) -> Result<u64, ShardError> {
        use std::sync::atomic::Ordering;
        let c = self.version_counter(name);
        c.fetch_max(at_least, Ordering::SeqCst);
        // Checked: at the last version there is no next one, and a counter
        // that wrapped would hand out versions every copy beats.
        c.try_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
            .map(|previous| previous + 1)
            .map_err(|_| last_version_reached(name, id))
    }

    /// Raise the allocator's floor to a version seen on disk.
    fn observe_version(&self, name: &str, version: u64) {
        self.version_counter(name)
            .fetch_max(version, std::sync::atomic::Ordering::SeqCst);
    }

    fn owner_stripe(&self, name: &str, id: u64) -> &tokio::sync::Mutex<()> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        name.hash(&mut h);
        id.hash(&mut h);
        &self.inner.owner_locks[(h.finish() % self.inner.owner_locks.len() as u64) as usize]
    }

    /// This index's placement authority, created on first use.
    ///
    /// The registry mutex is held for the lookup only - never across an await,
    /// and never while the `RwLock` it hands back is being taken.
    fn placement_of(&self, name: &str) -> Arc<tokio::sync::RwLock<u64>> {
        let mut reg = self.inner.placement.lock();
        if let Some(a) = reg.get(name) {
            return Arc::clone(a);
        }
        let a = Arc::new(tokio::sync::RwLock::new(0));
        reg.insert(name.to_owned(), Arc::clone(&a));
        a
    }

    /// Take the SHARED placement authority for `name`, having first made sure
    /// the owner map exists.
    ///
    /// The only way to obtain a [`PlacementShared`], and therefore the only way
    /// to reach the owner map at all. `ensure_owner_map` runs FIRST and with no
    /// guard in hand: it may need the exclusive lock, and a re-entrant call
    /// would be a deadlock rather than a compile error.
    ///
    /// # Errors
    ///
    /// A shard being unavailable while the map is built.
    async fn placement_shared(&self, name: &str) -> Result<PlacementShared, ShardError> {
        self.placement_shared_via(name, None).await
    }

    /// [`placement_shared`](Self::placement_shared), a cold map built
    /// through `via` (see [`rebuild_owner_map_locked`](Self::rebuild_owner_map_locked)).
    async fn placement_shared_via(
        &self,
        name: &str,
        via: Option<&[Sender<ShardMsg>]>,
    ) -> Result<PlacementShared, ShardError> {
        self.ensure_owner_map_via(name, via).await?;
        let lock = self.placement_of(name);
        let guard = Arc::clone(&lock).read_owned().await;
        // A drop that ran while this op was queued removed the entry under its
        // exclusive guard: the lock this op holds is an orphan, and serving on
        // it would recreate the derived state of an index that no longer
        // exists. The identity check turns that into the answer a dropped
        // index gives.
        if !self.placement_is_current(name, &lock) {
            return Err(ShardError::NotFound {
                index: name.to_owned(),
            });
        }
        Ok(PlacementShared {
            guard,
            lock,
            name: name.to_owned(),
            inner: Arc::clone(&self.inner),
        })
    }

    /// Whether `lock` is still the registry's authority for `name`.
    fn placement_is_current(&self, name: &str, lock: &Arc<tokio::sync::RwLock<u64>>) -> bool {
        self.inner
            .placement
            .lock()
            .get(name)
            .is_some_and(|a| Arc::ptr_eq(a, lock))
    }

    #[cfg(test)]
    fn placement_registry_len(&self) -> usize {
        self.inner.placement.lock().len()
    }

    /// Take the EXCLUSIVE placement authority for `name`: a rebuild, or the
    /// removal of the index's derived state.
    async fn placement_exclusive(&self, name: &str) -> PlacementExclusive {
        loop {
            let lock = self.placement_of(name);
            let guard = Arc::clone(&lock).write_owned().await;
            // Same identity rule as the shared side: an entry a drop removed
            // while this waited is not the authority any more; resolve again.
            if self.placement_is_current(name, &lock) {
                return guard;
            }
        }
    }

    /// The shard a point op for `id` addresses: the owner map for a
    /// semantically-resharded vindex, hash otherwise (an id absent from the
    /// map is unknown; any shard answers None, hash picks one).
    fn point_shard_at(&self, g: &PlacementShared, name: &str, id: u64) -> usize {
        if let Some((s, _, _)) = self.owner_entry_at(g, name, id) {
            return usize::from(s);
        }
        shard_for(&id.to_le_bytes(), self.inner.n)
    }

    /// This row's `(primary, replica, version)`, if the map names it.
    fn owner_entry_at(
        &self,
        _g: &PlacementShared,
        name: &str,
        id: u64,
    ) -> Option<(u8, Option<u8>, u64)> {
        self.inner
            .owners
            .read()
            .get(name)
            .and_then(|m| m.get(&id).copied())
    }

    /// How many LOGICAL rows the map names - one entry per id, however many
    /// physical copies exist. `None` when this index has no map.
    fn owner_rows_at(&self, _g: &PlacementShared, name: &str) -> Option<u64> {
        self.inner.owners.read().get(name).map(|m| m.len() as u64)
    }

    /// Entries naming a shard this set does not have. For `check`.
    fn owner_out_of_range_at(&self, _g: &PlacementShared, name: &str) -> usize {
        self.inner.owners.read().get(name).map_or(0, |m| {
            m.values()
                .filter(|(p, r, _)| {
                    usize::from(*p) >= self.inner.n
                        || r.is_some_and(|s| usize::from(s) >= self.inner.n)
                })
                .count()
        })
    }

    /// Record where this row's live copy is. THE COMMIT POINT of a routed
    /// write: reads route through the map, so the new copy becomes the live one
    /// here.
    fn publish_owner_at(
        &self,
        _g: &PlacementShared,
        name: &str,
        id: u64,
        entry: (u8, Option<u8>, u64),
    ) {
        self.inner
            .owners
            .write()
            .entry(name.to_owned())
            .or_default()
            .insert(id, entry);
    }

    /// Give a row the map already names a replica slot. A no-op otherwise: a
    /// replica of a row nothing names is a ghost, and recording it would be
    /// worse than losing it.
    fn set_replica_at(&self, _g: &PlacementShared, name: &str, id: u64, replica: u8) {
        if let Some(m) = self.inner.owners.write().get_mut(name)
            && let Some(e) = m.get_mut(&id)
        {
            e.1 = Some(replica);
        }
    }

    /// Forget this row: it left the index.
    fn forget_owner_at(&self, _g: &PlacementShared, name: &str, id: u64) {
        if let Some(m) = self.inner.owners.write().get_mut(name) {
            m.remove(&id);
        }
    }

    /// A routed vindex whose owner map is missing (fresh open) rebuilds it
    /// before the first point op resolves: correctness cannot depend on a
    /// caller remembering an init step.
    ///
    /// Double-checked, and the ONLY place that upgrades to the exclusive lock
    /// on behalf of a point op. Must be called with no guard in hand - it is
    /// what [`placement_shared`](Self::placement_shared) does first, and why
    /// every entry point calls that before taking an owner stripe.
    ///
    /// # Errors
    ///
    /// A shard being unavailable while the map is built.
    async fn ensure_owner_map(&self, name: &str) -> Result<(), ShardError> {
        self.ensure_owner_map_via(name, None).await
    }

    /// [`ensure_owner_map`](Self::ensure_owner_map), built through `via`.
    async fn ensure_owner_map_via(
        &self,
        name: &str,
        via: Option<&[Sender<ShardMsg>]>,
    ) -> Result<(), ShardError> {
        if !self.inner.routers.read().contains_key(name) {
            return Ok(());
        }
        if self.inner.owners.read().contains_key(name) {
            return Ok(());
        }
        let mut g = self.placement_exclusive(name).await;
        // Re-checked under the exclusive lock: two point ops racing a cold map
        // both see it missing, and only one of them may scan.
        if self.inner.owners.read().contains_key(name) {
            return Ok(());
        }
        self.rebuild_owner_map_locked(name, &mut g, via).await
    }

    /// Shorten (or lengthen) how long a VSEARCH waits for any one shard.
    /// Takes effect for the next search; a search already waiting keeps the
    /// deadline it started with.
    pub fn set_vsearch_deadline(&self, deadline: Duration) {
        self.inner.vsearch_deadline_ms.store(
            deadline.as_millis() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// The deadline the next VSEARCH will apply to each shard's reply.
    #[must_use]
    pub fn vsearch_deadline(&self) -> Duration {
        Duration::from_millis(
            self.inner
                .vsearch_deadline_ms
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }
}

/// One open vindex on one shard, as seen by the tiering controller. A vindex is
/// sharded, so a logical index produces up to `n_shards` of these.
///
/// `#[non_exhaustive]`: this will grow (resident tier, pinned flag, ...); a new
/// field must not be a breaking change for the policy crate that reads it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexStat {
    /// Owning tenant id (`0` = single-tenant / anonymous namespace).
    pub tenant: u128,
    /// Index name without the tenant scope prefix.
    pub index: String,
    /// Shard this fragment lives on.
    pub shard: usize,
    /// RAM held by this fragment as the engine counts it (graph + tier +
    /// delta for disk; f32 rows and tombstones for flat), as of the last
    /// release of the fragment's write lock. The payload index a filtered
    /// search builds is not counted here.
    pub resident_bytes: usize,
    /// Canonical owned heap bytes for this fragment.
    pub bytes_ram: u64,
    /// Canonical mapped bytes for this fragment.
    pub bytes_mapped: u64,
    /// Query-cache heap bytes held by this fragment.
    pub query_cache_bytes: u64,
    /// Configured query-cache budget represented by the process.
    pub query_cache_budget: u64,
    /// `now_ms()` of the last access on this shard.
    pub last_access_ms: u64,
    /// Live vectors in this fragment.
    pub vectors: usize,
    /// True if the fragment can be evicted and lazily reopened (disk-backed).
    pub evictable: bool,
    /// A request held a reference or a read/write lock on the fragment when
    /// this row was read. `resident_bytes` and `vectors` come from the mirror;
    /// `last_access_ms` is current; the RAM is held and counted; `evictable`
    /// is false for this tick, and an eviction of the fragment answers `Busy`.
    pub busy: bool,
}

impl IndexStat {
    /// Construct one stat row. Needed because the struct is `#[non_exhaustive]`,
    /// so downstream crates (the policy crate's tests, an alternative backend)
    /// cannot use a struct literal. Takes today's fields; any field added later
    /// defaults here and gets a `with_*` setter, so this signature stays stable
    /// as the struct grows - the whole point of `#[non_exhaustive]`.
    #[must_use]
    pub fn new(
        tenant: u128,
        index: String,
        shard: usize,
        resident_bytes: usize,
        last_access_ms: u64,
        vectors: usize,
        evictable: bool,
    ) -> Self {
        Self {
            tenant,
            index,
            shard,
            resident_bytes,
            bytes_ram: 0,
            bytes_mapped: 0,
            query_cache_bytes: 0,
            query_cache_budget: 0,
            last_access_ms,
            vectors,
            evictable,
            busy: false,
        }
    }

    /// Attach the canonical memory snapshot while preserving the stable
    /// constructor used by policy consumers.
    #[must_use]
    pub fn with_memory(
        mut self,
        bytes_ram: u64,
        bytes_mapped: u64,
        query_cache_bytes: u64,
        query_cache_budget: u64,
    ) -> Self {
        self.bytes_ram = bytes_ram;
        self.bytes_mapped = bytes_mapped;
        self.query_cache_bytes = query_cache_bytes;
        self.query_cache_budget = query_cache_budget;
        self
    }

    /// Mark the row as read while the fragment could not be evicted.
    #[must_use]
    pub fn with_busy(mut self, busy: bool) -> Self {
        self.busy = busy;
        self
    }
}

/// Control-plane handle for vindex lifecycle: enumerate open indexes, report
/// their RAM, and evict (non-destructive, lazy-reopen) ones the policy chooses.
///
/// This is the *mechanism* half of the tiering seam. The *policy* - global RAM
/// budget, LRU vs working-set, anti-thrash hysteresis, hot-tenant pinning -
/// lives in a separate crate that drives this handle from a background task.
///
/// Cheap to clone; clones share the same shard worker threads.
#[derive(Clone)]
pub struct ControlHandle {
    shards: ShardSet,
}

impl ControlHandle {
    /// Snapshot of every open vindex across all shards, one row per
    /// (shard, index). The caller aggregates per logical index as it needs.
    /// An index held by a request is reported from its mirror and marked
    /// `busy`: see [`IndexStat::busy`].
    ///
    /// # Errors
    ///
    /// A shard that did not answer: the inventory is then unknown, never
    /// partial.
    pub async fn open_indices(&self) -> Result<Vec<IndexStat>, ShardError> {
        let mut out = Vec::new();
        for shard in 0..self.shards.inner.n {
            // Every shard, or an error: a shard that cannot answer is not
            // an empty shard, and a total summed over the ones that did
            // would let a memory policy budget against an inventory it
            // does not have (the failure was
            // swallowed and the shard left out).
            let rows = match self.shards.call(shard, ShardReq::IndexStats).await? {
                ShardResp::IndexStats(rows) => rows,
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            };
            for row in rows {
                let (tenant, index) = unscope_key(&row.name);
                out.push(
                    IndexStat::new(
                        tenant,
                        index,
                        shard,
                        row.resident_bytes,
                        row.last_access_ms,
                        row.vectors,
                        row.evictable,
                    )
                    .with_memory(
                        row.bytes_ram,
                        row.bytes_mapped,
                        row.query_cache_bytes,
                        row.query_cache_budget,
                    )
                    .with_busy(row.busy),
                );
            }
        }
        Ok(out)
    }

    /// Evict `index` for `tenant` from RAM on every shard. Non-destructive: the
    /// files stay and the index reopens lazily on its next access. `Ok(true)`
    /// if any shard had it resident, `Ok(false)` if it was already absent
    /// everywhere.
    ///
    /// # Errors
    ///
    /// Returns an error if a shard is unavailable or reports a storage error.
    pub async fn evict(&self, tenant: u128, index: &str) -> Result<bool, ShardError> {
        let name = scope_key(tenant, index);
        let mut any = false;
        for shard in 0..self.shards.inner.n {
            match self
                .shards
                .call(shard, ShardReq::Evict { name: name.clone() })
                .await?
            {
                ShardResp::Evicted(b) => any |= b,
                ShardResp::Err(e) => return Err(ShardError::Storage(e)),
                ShardResp::Refused(e) => return Err(e),
                _ => return Err(ShardError::Unavailable),
            }
        }
        Ok(any)
    }

    /// Total resident bytes of all open vindexes across all shards, as the
    /// engine counts them (see [`IndexStat::resident_bytes`]: the payload
    /// index a filtered search builds is not in it). Convenience for a
    /// global RAM budget check.
    ///
    /// # Errors
    ///
    /// A shard that did not answer: the total is then unknown, not smaller.
    pub async fn total_resident_bytes(&self) -> Result<usize, ShardError> {
        Ok(self
            .open_indices()
            .await?
            .iter()
            .map(|s| s.resident_bytes)
            .sum())
    }
}

/// A [`ShardSet`] scoped to one tenant for per-tenant cache accounting.
///
/// Created by [`ShardSet::tenant`]. Zero-cost: a borrow of the `ShardSet` plus
/// the tenant id. KV operations route with the tenant so each shard's `VLog`
/// charges cache residency correctly. Mirrors `skeg_core::TenantView`.
#[derive(Clone, Copy)]
pub struct ShardTenantView<'a> {
    shards: &'a ShardSet,
    tenant: u128,
    /// Disk-quota limit applied on `set`. `None` skips enforcement.
    disk_limit: Option<u64>,
}

impl ShardTenantView<'_> {
    /// Every KV access a protocol makes passes here: on a store of the old
    /// key space it is refused, never answered by reading an old key under
    /// the owner prefix.
    fn key_space(&self) -> Result<(), ShardError> {
        if self.shards.inner.owner_prefixed_keys {
            Ok(())
        } else {
            Err(ShardError::InvalidRequest(
                "ERR this store was written before the owner-prefixed key space: its KV \
                 keys are not served; convert it (skeg convert)"
                    .to_owned(),
            ))
        }
    }

    /// Apply a disk-quota limit on this view's `set`. An over-limit set is
    /// rejected before anything is written.
    #[must_use]
    pub fn with_disk_limit(mut self, limit: Option<u64>) -> Self {
        self.disk_limit = limit;
        self
    }

    /// GET a key, charging any read-path cache insert to this tenant.
    ///
    /// # Errors
    ///
    /// Returns an error if the shard is unavailable or storage fails.
    pub async fn get(&self, key: &[u8]) -> Result<Option<Bytes>, ShardError> {
        self.key_space()?;
        self.shards.get_scoped(key, self.tenant).await
    }

    /// SET a key-value pair, charging the write-through entry to this tenant.
    ///
    /// # Errors
    ///
    /// Returns an error if the shard is unavailable or storage fails.
    pub async fn set(
        &self,
        key: &[u8],
        value: &[u8],
        durability: Durability,
    ) -> Result<(), ShardError> {
        self.key_space()?;
        self.shards
            .set_scoped(key, value, durability, self.tenant, self.disk_limit)
            .await
    }

    /// APPEND to a key, charged and quota-checked against this tenant. Returns
    /// the new value length.
    ///
    /// # Errors
    ///
    /// Returns an error if the shard is unavailable, storage fails, or the disk
    /// quota would be exceeded.
    pub async fn append(
        &self,
        key: &[u8],
        value: &[u8],
        durability: Durability,
    ) -> Result<u64, ShardError> {
        self.key_space()?;
        self.shards
            .append_scoped(key, value, durability, self.tenant, self.disk_limit)
            .await
    }

    /// INCRBY a counter, charged and quota-checked against this tenant: the
    /// new value, or why the counter was left as it was.
    ///
    /// # Errors
    ///
    /// The shard is unavailable, storage fails, or the disk quota would be
    /// exceeded.
    pub async fn incr_by(
        &self,
        key: &[u8],
        delta: i64,
        durability: Durability,
    ) -> Result<Result<i64, skeg_core::counter::Refused>, ShardError> {
        self.key_space()?;
        self.shards
            .incr_scoped(key, delta, durability, self.tenant, self.disk_limit)
            .await
    }

    /// MGET multiple keys, charging read-path cache inserts to this tenant.
    ///
    /// # Errors
    ///
    /// Returns an error if any shard is unavailable or storage fails.
    pub async fn mget(&self, keys: &[Bytes]) -> Result<Vec<Option<Bytes>>, ShardError> {
        self.key_space()?;
        self.shards.mget_scoped(keys, self.tenant).await
    }

    /// The padded on-disk record size of each key that exists, without
    /// reading any of them. See [`ShardSet::value_sizes`].
    ///
    /// # Errors
    ///
    /// Returns an error if any shard is unavailable or storage fails.
    pub async fn value_sizes(&self, keys: &[Bytes]) -> Result<Vec<u32>, ShardError> {
        self.key_space()?;
        self.shards.value_sizes_scoped(keys, self.tenant).await
    }

    /// MGET where each key's record must still fit the bound reserved for it.
    /// See [`ShardSet::mget_bounded`].
    ///
    /// # Errors
    ///
    /// Returns an error if any shard is unavailable or storage fails.
    pub async fn mget_bounded(
        &self,
        keys: &[Bytes],
        bounds: &[u32],
    ) -> Result<Vec<skeg_core::BoundedGet>, ShardError> {
        self.key_space()?;
        self.shards
            .mget_bounded_scoped(keys, bounds, self.tenant)
            .await
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "placement_job_tests.rs"]
mod placement_job_tests;
#[cfg(test)]
mod reshard_page_tests;
#[cfg(test)]
#[path = "router_protocol_tests.rs"]
mod router_protocol_tests;

#[cfg(test)]
mod compaction_turn_tests;
#[cfg(test)]
mod finite_vector_tests;
#[cfg(test)]
mod owner_stripe_tests;
#[cfg(test)]
mod shutdown_snapshot_tests;
#[cfg(test)]
mod snapshot_tick_tests;

#[cfg(test)]
mod payload_memory_tests;

#[cfg(test)]
mod fold_refusal_tests;

#[cfg(test)]
mod fold_pace_tests;

pub(crate) mod fold_pace;

#[cfg(test)]
mod rebuild_cost_tests;

#[cfg(test)]
mod vmset_cancel_tests;

#[cfg(test)]
mod flush_whole_tests;
#[cfg(test)]
mod payload_barrier_tests;

#[cfg(test)]
mod payload_heap_tests;

#[cfg(test)]
mod payload_credit_tests;

#[cfg(test)]
mod placement_tests;

#[cfg(test)]
mod tests {

    /// Two registries, one name, two dimensions: the store's catalogue
    /// disagrees with itself, and the router check would then pass against
    /// whichever shard was read last. The open refuses and says which shard
    /// said what.
    #[test]
    fn registries_that_disagree_about_a_dimension_refuse_the_open() {
        use super::registry::write_registry;
        let dir = tempfile::TempDir::new().unwrap();
        for (shard, dim) in [(0usize, 128usize), (1, 256)] {
            let sdir = dir.path().join(format!("shard-{shard}"));
            std::fs::create_dir_all(&sdir).unwrap();
            write_registry(
                &sdir,
                &[("docs", dim, 1, super::IndexGeneration::LEGACY, None)],
            )
            .unwrap();
        }
        let dims = super::registered_dims(dir.path(), 2).expect("a disagreement is not fatal");
        assert_eq!(
            dims.get("docs"),
            Some(&None),
            "a name two registries describe differently has no identity to check against"
        );
    }

    /// Registries that agree - including one that has not heard of the index
    /// yet - produce the dimension the router is checked against.
    #[test]
    fn registries_that_agree_yield_the_dimension() {
        use super::registry::write_registry;
        let dir = tempfile::TempDir::new().unwrap();
        for shard in 0..3usize {
            let sdir = dir.path().join(format!("shard-{shard}"));
            std::fs::create_dir_all(&sdir).unwrap();
            // Shard 2 does not name it: a create that has not reached
            // everywhere is not a disagreement.
            let entries: &[crate::shard::registry::RegistryRecord<'_>] = if shard == 2 {
                &[]
            } else {
                &[("docs", 128, 1, super::IndexGeneration::LEGACY, None)]
            };
            write_registry(&sdir, entries).unwrap();
        }
        let dims = super::registered_dims(dir.path(), 3).expect("agreement");
        assert_eq!(
            dims.get("docs"),
            Some(&Some((128, super::IndexGeneration::LEGACY)))
        );
    }

    /// The case this format version exists for, end to end: DROP, CREATE the
    /// same name, and a sidecar that survived the unlink. The successor must
    /// not route by the dead index's centroids - those describe rows nobody
    /// has - and it must not silently open unrouted either, which is why the
    /// open refuses and says what to do.
    #[tokio::test]
    async fn a_sidecar_that_outlived_a_drop_does_not_route_its_successor() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("docs", 8, 1, 1).await.unwrap();
        let dead = registered_dims(dir.path(), 1).unwrap()["docs"]
            .expect("the registries agree")
            .1;
        let sidecar = crate::router::router_path(dir.path(), "docs");
        crate::router::Router {
            k: 1,
            dim: 8,
            epoch: 1,
            generation: dead,
            centroids: vec![0.5; 8],
        }
        .save(&sidecar)
        .unwrap();

        // The drop removes it; the crash this stands in for is what puts it
        // back, byte for byte.
        let survivor = std::fs::read(&sidecar).unwrap();
        shards.vindex_drop("docs", 0).await.unwrap();
        shards.vindex_create("docs", 8, 1, 1).await.unwrap();
        let successor = registered_dims(dir.path(), 1).unwrap()["docs"]
            .expect("the registries agree")
            .1;
        assert_ne!(successor, dead, "the fixture reused an incarnation");
        std::fs::write(&sidecar, &survivor).unwrap();
        shards.shutdown().await.unwrap();

        // `ShardSet` is not `Debug`, so the refusal is taken by match rather
        // than `expect_err`: what matters is that the open did not succeed.
        let Err(err) = ShardSet::open(dir.path(), 1) else {
            panic!("a router for a dead incarnation must not be adopted in silence");
        };
        let msg = format!("{err}");
        assert!(
            msg.contains("partitions incarnation") || msg.contains("will not read"),
            "the refusal must explain which file is wrong: {msg}"
        );
    }

    /// Registries that disagree about the INCARNATION are the same fault as
    /// disagreeing about the dimension: whichever was read last would decide
    /// which sidecar looks legitimate.
    #[test]
    fn registries_that_disagree_about_a_generation_refuse_the_open() {
        use super::registry::write_registry;
        let dir = tempfile::TempDir::new().unwrap();
        for (shard, generation) in [(0usize, 11u128), (1, 22)] {
            let sdir = dir.path().join(format!("shard-{shard}"));
            std::fs::create_dir_all(&sdir).unwrap();
            write_registry(
                &sdir,
                &[(
                    "docs",
                    128,
                    1,
                    super::IndexGeneration::new(generation),
                    None,
                )],
            )
            .unwrap();
        }
        let dims = super::registered_dims(dir.path(), 2).expect("a disagreement is not fatal");
        assert_eq!(
            dims.get("docs"),
            Some(&None),
            "registries that disagree about the incarnation are no identity either"
        );
    }

    /// A reshard writes a sidecar for the incarnation it trained on, and the
    /// next open accepts it because the two agree. The end of the round trip
    /// the format version is for.
    #[tokio::test]
    async fn a_reshard_writes_the_current_incarnation_and_it_reopens() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("docs", 4, 1, 1).await.unwrap();
        for id in 0..64u64 {
            let v = vec![id as f32, 1.0, 2.0, 3.0];
            shards.vset("docs", id, v, 0, None, None).await.unwrap();
        }
        shards.reshard("docs", 0.5, 4, 0).await.expect("reshard");
        let trained = shards.router("docs").expect("a router was trained");
        let generation = registered_dims(dir.path(), 2).unwrap()["docs"]
            .expect("the registries agree")
            .1;
        assert_eq!(
            trained.generation, generation,
            "the sidecar was trained for another incarnation than the index has"
        );
        // Written as V2, not as the shape that cannot name an incarnation.
        let bytes = std::fs::read(crate::router::router_path(dir.path(), "docs")).unwrap();
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        shards.shutdown().await.unwrap();

        let reopened = ShardSet::open(dir.path(), 2).expect("the sidecar it just wrote");
        let loaded = reopened.router("docs").expect("the router came back");
        assert_eq!(loaded.generation, generation);
        assert_eq!(loaded.centroids, trained.centroids);
        reopened.shutdown().await.unwrap();
    }

    /// The orphan rule runs BEFORE the parser, and the proof is that an
    /// enormous file costs nothing to ignore.
    ///
    /// Binding first is what makes the load safe: if the open decided to
    /// ignore a sidecar only after reading it, a file nobody will ever use
    /// would still size an allocation at the worst moment. Measured on this
    /// thread, which is where `load_routers` runs - the shard workers have
    /// their own, and the allocator counts per thread.
    #[test]
    fn an_orphan_sidecar_is_ignored_without_being_read() {
        const HUGE: u64 = 64 << 20;
        let dir = tempfile::TempDir::new().unwrap();
        {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let shards = ShardSet::open(dir.path(), 1).unwrap();
            rt.block_on(shards.vindex_create("docs", 8, 1, 1)).unwrap();
            rt.block_on(shards.shutdown()).unwrap();
        }
        // Not a router at all: 64 MiB of nothing, under a name no registry
        // mentions. Sparse, so the fixture costs no disk either.
        let ghost = crate::router::router_path(dir.path(), "ghost");
        std::fs::File::create(&ghost)
            .unwrap()
            .set_len(HUGE)
            .unwrap();

        crate::counting_allocator::reset_peak();
        let before = crate::counting_allocator::live_bytes();
        let shards = ShardSet::open(dir.path(), 1).expect("an orphan must not stop the open");
        let peak = crate::counting_allocator::peak_bytes() - before;
        assert!(
            shards.router("ghost").is_none(),
            "a 64 MiB file that is not a router was adopted"
        );
        assert!(
            (peak as u64) < HUGE / 8,
            "the open allocated {peak} bytes with a {HUGE}-byte orphan beside it: \
             the file was read before it was found irrelevant"
        );
        drop(shards);
    }

    /// A create that reached some shards and not others: the index IS the
    /// dimension the registries that know it agree on, so its sidecar loads.
    ///
    /// The contract, stated rather than inherited: a partial create is an
    /// incomplete catalogue operation, which the open resolves through the
    /// catalogue intent it already keeps - not something the router loader
    /// second-guesses by refusing to route an index the store is about to
    /// finish creating.
    #[tokio::test]
    async fn a_sidecar_loads_when_only_some_registries_name_its_index() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("docs", 8, 1, 1).await.unwrap();
        shards.shutdown().await.unwrap();
        crate::router::Router {
            k: 2,
            dim: 8,
            epoch: 1,
            generation: registered_dims(dir.path(), 2).unwrap()["docs"]
                .expect("the registries agree")
                .1,
            centroids: vec![0.25; 16],
        }
        .save(&crate::router::router_path(dir.path(), "docs"))
        .unwrap();

        // Shard 1 forgets the index; shard 0 still names it at 8 dimensions.
        super::registry::write_registry(&dir.path().join("shard-1"), &[]).unwrap();

        let reopened = ShardSet::open(dir.path(), 2).expect("open");
        assert!(
            reopened.router("docs").is_some(),
            "the sidecar was dropped because one registry had not caught up"
        );
        reopened.shutdown().await.unwrap();
    }

    /// A catalogue that disagrees with itself is a diagnosis, not a locked
    /// door: the store opens, and HEALTH reports it. Only a ROUTED index is
    /// refused, because there the missing identity means its sidecar cannot
    /// be checked and serving it unrouted would misplace writes.
    #[tokio::test]
    async fn a_store_whose_registries_disagree_opens_when_nothing_routes_it() {
        use super::registry::write_registry;
        let dir = tempfile::TempDir::new().unwrap();
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards.vindex_create("docs", 8, 1, 1).await.unwrap();
            shards.shutdown().await.unwrap();
        }
        // Shard 1 now says something else about it, and no sidecar exists.
        write_registry(
            &dir.path().join("shard-1"),
            &[("docs", 16, 1, super::IndexGeneration::new(2), None)],
        )
        .unwrap();
        let shards = ShardSet::open(dir.path(), 2)
            .expect("a disagreeing catalogue is reported, not a reason to refuse the store");
        shards.shutdown().await.unwrap();

        // With a sidecar, the same disagreement refuses - there is nothing to
        // check the file against, and this index is routed.
        crate::router::Router {
            k: 2,
            dim: 8,
            epoch: 1,
            generation: super::IndexGeneration::LEGACY,
            centroids: vec![0.25; 16],
        }
        .save(&crate::router::router_path(dir.path(), "docs"))
        .unwrap();
        let Err(err) = ShardSet::open(dir.path(), 2) else {
            panic!("a routed index with no checkable identity must not open unrouted");
        };
        let msg = format!("{err}");
        assert!(
            msg.contains("described differently") && msg.contains("CHECK"),
            "the refusal must say what to do about it, got: {msg}"
        );
    }

    /// A sidecar for an index no registry names is not adopted: there is
    /// nothing for it to route, and loading it would let the file decide how
    /// much this open allocates.
    #[tokio::test]
    async fn a_router_sidecar_for_an_unregistered_index_is_not_loaded() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("docs", 8, 1, 1).await.unwrap();
        shards.shutdown().await.unwrap();

        // The shape a drop that died before unlinking leaves: a sidecar whose
        // index is not in any registry. Its header is valid and its shard
        // count right, so only the "no registry names it" rule can refuse it.
        let ghost = crate::router::Router {
            k: 1,
            dim: 8,
            epoch: 1,
            generation: super::IndexGeneration::LEGACY,
            centroids: vec![0.5; 8],
        };
        ghost
            .save(&crate::router::router_path(dir.path(), "ghost"))
            .unwrap();

        let reopened =
            ShardSet::open(dir.path(), 1).expect("an orphan sidecar must not stop the open");
        assert!(
            reopened.router("ghost").is_none(),
            "a sidecar with no registered index was adopted"
        );
        // The registered index is unaffected by the orphan beside it.
        assert!(
            reopened
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .any(|r| r.name == "docs"),
            "the orphan took the healthy index with it"
        );
        reopened.shutdown().await.unwrap();
    }
    fn payload_disk_of(
        dir: &std::path::Path,
        stamp: (u64, u64),
        generation: u128,
        id: u64,
        field: &str,
        value: &crate::payload::Value,
    ) -> crate::payload_disk::DiskPostings {
        crate::payload_disk::write(
            dir,
            stamp,
            generation,
            &[id],
            std::iter::once((field, value, [id].as_slice())),
        )
        .unwrap();
        crate::payload_disk::DiskPostings::open(dir, stamp, generation)
            .expect("the file just written must open")
    }

    fn payload_vindex(governor: &Arc<crate::memory::MemoryGovernor>) -> Vindex {
        let backend = VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(
            4,
            skeg_vector::QuantKind::F32,
        )));
        Vindex::new_with_governor(backend, 1, Arc::clone(governor))
    }

    /// What the governor holds for `g`'s own vector heap, checked against
    /// the heap it covers, and what it holds beside the engine: the share a
    /// test about another credit sets aside.
    fn vector_share(g: &Vindex) -> u64 {
        let held = Vindex::reservation_bytes(&g.memory);
        let resident = g.backend.resident_bytes();
        assert!(
            resident <= held && held <= Vindex::chunked_memory(resident),
            "the vector promise {held} does not cover its heap {resident}"
        );
        held + Vindex::reservation_bytes(&g.catalog_memory)
    }

    /// A recovered index with `n` live rows and a matching payload blob per
    /// id, ready for `ensure_payload_loaded`'s slow rebuild path: no
    /// `payload.idx` on disk, so `allow_cache` never finds a cache to trust.
    /// `name` becomes both the map key and the `SearchFailpoint` gate key a
    /// rebuild fires under: every caller of this helper must pass a name
    /// unique to ITS test, never the literal `"idx"` shared by several -
    /// `cargo test` runs tests concurrently, and two tests arming the same
    /// gate key at once panic (`KeyedGate::arm`'s own "give them different
    /// keys" assertion), intermittently, exactly the flake this exists to
    /// rule out.
    async fn cold_vindex_with_blobs(
        vlog: &VLog,
        governor: &Arc<crate::memory::MemoryGovernor>,
        n: u64,
        name: &'static str,
    ) -> (VectorEntry, BlobScope<'static>) {
        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name,
        };
        let mut backend = skeg_vector::FlatIndex::new(4, skeg_vector::QuantKind::F32);
        for id in 0..n {
            backend.insert(id, &[1.0; 4]);
            vlog.tenant(0)
                .set(
                    &scope.key(id, 0),
                    format!("tag=v{id}").as_bytes(),
                    Durability::Relaxed,
                )
                .await
                .expect("a blob to seed the rebuild with");
        }
        let vindex = Vindex::recovered(
            "v",
            VectorBackend::Flat(Box::new(backend)),
            1,
            IndexGeneration::LEGACY,
            Arc::clone(governor),
        );
        (Arc::new(index_lock::IndexLock::new(name, vindex)), scope)
    }

    /// A vindex ready for `ensure_payload_loaded`'s FAST path: `n` blobs
    /// with a distinct, `value_len`-byte tag each (so the directory the
    /// cache file ends up with is large and known), a `payload.idx` written
    /// and stamped to match a real snapshot, and a fresh `VLog` reopened on
    /// that same directory so `recovered_from()` answers for it - the fast
    /// path's own precondition, not something a test may skip past.
    async fn fast_path_vindex_with_valid_cache(
        dir: &std::path::Path,
        governor: &Arc<crate::memory::MemoryGovernor>,
        n: u64,
        value_len: usize,
        name: &'static str,
    ) -> (VectorEntry, VLog, std::path::PathBuf) {
        use crate::payload::Value;

        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name,
        };
        let tag = |id: u64| format!("{id:08x}-{}", "x".repeat(value_len));
        let vlog = VLog::open(dir).await.unwrap();
        let mut backend = skeg_vector::FlatIndex::new(4, skeg_vector::QuantKind::F32);
        for id in 0..n {
            backend.insert(id, &[1.0; 4]);
            vlog.tenant(0)
                .set(
                    &scope.key(id, 0),
                    format!("tag={}", tag(id)).as_bytes(),
                    Durability::Relaxed,
                )
                .await
                .expect("a blob to seed the cache with");
        }
        let stamp = vlog.write_snapshot().await.unwrap();
        drop(vlog);
        // Reopened: `recovered_from()` describes what THIS instance recovered
        // from at open, not a snapshot a still-open instance wrote itself.
        let vlog = VLog::open(dir).await.unwrap();

        let mut payload = PayloadIndex::default();
        for id in 0..n {
            payload.upsert(id, vec![("tag".into(), Value::Keyword(tag(id)))]);
        }
        let vdir = dir.join(format!("vindex-{name}"));
        std::fs::create_dir_all(&vdir).unwrap();
        payload
            .persist(&vdir, stamp, IndexGeneration::LEGACY.get())
            .unwrap();

        let vindex = Vindex::recovered(
            "v",
            VectorBackend::Flat(Box::new(backend)),
            1,
            IndexGeneration::LEGACY,
            Arc::clone(governor),
        );
        (
            Arc::new(index_lock::IndexLock::new(name, vindex)),
            vlog,
            vdir,
        )
    }

    /// The fast path's directory is an ordinary heap `BTreeMap`, exactly like
    /// a fold's, and a tail-refreshed row on top of it lands in the delta -
    /// so the credit the fast path ends up holding must be the two summed,
    /// not the delta alone.
    #[tokio::test]
    async fn fast_path_cache_load_admits_directory_and_delta_together() {
        use crate::payload::{Filter, Value};

        let dir = tempfile::TempDir::new().unwrap();
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (arc, vlog, vdir) =
            fast_path_vindex_with_valid_cache(dir.path(), &governor, 512, 4_096, "idx").await;

        // A write AFTER the snapshot the cache file is stamped with: recovery
        // will report it in the tail, exercising the fast path's OWN delta
        // growth on top of the directory it just admitted.
        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name: "idx",
        };
        vlog.tenant(0)
            .set(&scope.key(0, 0), b"tag=refreshed", Durability::Relaxed)
            .await
            .unwrap();
        drop(vlog);
        let vlog = VLog::open(dir.path()).await.unwrap();
        assert!(
            vlog.recovered_from()
                .is_some_and(|rec| !rec.tail_keys.is_empty()),
            "the fixture must actually exercise a tail refresh"
        );

        let loaded = ensure_payload_loaded(&vlog, &vdir, &arc, 0, "idx", true, &governor)
            .await
            .expect("a generous budget must admit the fast path");
        assert!(!loaded, "the fast path never reports a rebuild");

        // Computed from `memory_bytes()` directly, NOT from
        // `payload_heap_bytes()`: the assertion must not ask the same
        // function it is checking what the answer should be.
        let (loaded_flag, directory_heap, delta_heap, vector) = arc
            .with_read(|g| {
                let (directory_heap, _mapped, delta_heap) = g.payload.memory_bytes();
                (
                    g.payload_loaded,
                    directory_heap,
                    delta_heap,
                    vector_share(g),
                )
            })
            .await;
        assert!(loaded_flag);
        assert!(delta_heap > 0, "the tail refresh must have grown the delta");
        // The fixture must cross a reservation chunk on the directory ALONE,
        // and stay comfortably under a second one on the delta ALONE: a
        // directory this small would let "delta alone" and "directory plus
        // delta" round to the same chunk count, passing whether or not the
        // directory is actually included.
        assert!(
            directory_heap > MEMORY_CHUNK,
            "fixture must cross a reservation chunk: directory={directory_heap}"
        );
        assert!(
            delta_heap < MEMORY_CHUNK,
            "fixture's delta alone must stay under one chunk: delta={delta_heap}"
        );
        assert_eq!(
            governor.reserved_bytes(),
            Vindex::chunked_memory(directory_heap.saturating_add(delta_heap)) + vector,
            "the fast path's credit must cover directory and delta together"
        );

        let hits = arc
            .with_read(|g| {
                Filter::Eq("tag".into(), Value::Keyword("refreshed".into())).evaluate(&g.payload)
            })
            .await;
        assert_eq!(hits, vec![0], "the tail refresh did not take effect");
    }

    /// A cache whose directory alone cannot be admitted must not be
    /// published at all: `payload_loaded` stays false, and a filtered
    /// search that follows fails closed rather than answering from a
    /// corpus the fast path never actually finished loading.
    #[tokio::test]
    async fn fast_path_cache_load_is_refused_before_publishing_when_credit_runs_out() {
        let dir = tempfile::TempDir::new().unwrap();

        #[derive(Debug)]
        struct FixedMemory(u64);
        impl crate::memory::MemorySource for FixedMemory {
            fn headroom(&self) -> crate::memory::Headroom {
                crate::memory::Headroom::Known(self.0)
            }
        }
        // Room for the resident vectors but smaller than one chunk: even the
        // directory alone, rounded up, cannot be admitted.
        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(Arc::new(FixedMemory(1000)), None, Some(0)).unwrap(),
        );
        let (arc, vlog, vdir) =
            fast_path_vindex_with_valid_cache(dir.path(), &governor, 20, 2_000, "idx").await;

        let result = ensure_payload_loaded(&vlog, &vdir, &arc, 0, "idx", true, &governor).await;
        assert!(
            result.is_err(),
            "an exhausted budget must refuse the cache load"
        );

        let (loaded, delta, vector, engine) = arc
            .with_read(|g| {
                (
                    g.payload_loaded,
                    g.payload.memory_bytes().2,
                    vector_share(g),
                    Vindex::reservation_bytes(&g.memory),
                )
            })
            .await;
        assert!(!loaded, "a refused fast-path load left payload_loaded set");
        assert_eq!(
            delta, 0,
            "a refused fast-path load published a partial index"
        );
        assert!(engine < 1000, "the refusal came from the resident vectors");
        assert_eq!(
            governor.reserved_bytes(),
            vector,
            "the refused credit leaked"
        );
    }

    /// A rebuild that would out-grow the budget must be refused before ANY
    /// of it is published: no partial index, `payload_loaded` stays false,
    /// and a filtered search that follows still fails closed rather than
    /// answering from a corpus that stopped partway through.
    #[tokio::test]
    async fn rebuild_from_log_is_refused_before_publishing_when_credit_runs_out() {
        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();

        #[derive(Debug)]
        struct FixedMemory(u64);
        impl crate::memory::MemorySource for FixedMemory {
            fn headroom(&self) -> crate::memory::Headroom {
                crate::memory::Headroom::Known(self.0)
            }
        }
        // Room for the resident vectors but smaller than one chunk: even the
        // first row's estimate, rounded up, cannot be admitted.
        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(Arc::new(FixedMemory(1000)), None, Some(0)).unwrap(),
        );
        let (arc, scope) = cold_vindex_with_blobs(&vlog, &governor, 8, "idx").await;
        let vdir = dir.path().join("vindex-idx");

        let result =
            ensure_payload_loaded(&vlog, &vdir, &arc, scope.tenant, "idx", false, &governor).await;
        assert!(
            result.is_err(),
            "an exhausted budget must refuse the rebuild"
        );

        let (loaded, delta, vector, engine) = arc
            .with_read(|g| {
                (
                    g.payload_loaded,
                    g.payload.memory_bytes().2,
                    vector_share(g),
                    Vindex::reservation_bytes(&g.memory),
                )
            })
            .await;
        assert!(!loaded, "a refused rebuild left payload_loaded set");
        assert_eq!(delta, 0, "a refused rebuild published a partial index");
        assert!(engine < 1000, "the refusal came from the resident vectors");
        assert_eq!(
            governor.reserved_bytes(),
            vector,
            "the refused credit leaked"
        );
    }

    /// The ordinary case: a generous budget rebuilds every row, publishes
    /// once, and the promise it ends up holding is the TRUED-UP total, not
    /// the wider running estimate the incremental admission used along the
    /// way.
    #[tokio::test]
    async fn rebuild_from_log_publishes_once_and_trues_up_the_promise() {
        use crate::payload::{Filter, Value};

        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (arc, scope) = cold_vindex_with_blobs(&vlog, &governor, 32, "idx").await;
        let vdir = dir.path().join("vindex-idx");

        let rebuilt =
            ensure_payload_loaded(&vlog, &vdir, &arc, scope.tenant, "idx", false, &governor)
                .await
                .expect("a generous budget must admit the whole rebuild");
        assert!(rebuilt);

        let (loaded, delta, hits, vector) = arc
            .with_read(|g| {
                let hits =
                    Filter::Eq("tag".into(), Value::Keyword("v7".into())).evaluate(&g.payload);
                (
                    g.payload_loaded,
                    g.payload.memory_bytes().2,
                    hits,
                    vector_share(g),
                )
            })
            .await;
        assert!(loaded, "a successful rebuild must mark the index loaded");
        assert_eq!(hits, vec![7], "the rebuild lost or misfiled a row");
        assert_eq!(
            governor.reserved_bytes(),
            Vindex::chunked_memory(delta) + vector,
            "the promise was not trued up to the settled (chunked) delta after the rebuild"
        );
    }

    /// Two rebuilds of the same cold vindex, genuinely overlapping rather
    /// than one quietly finishing before the other is ever polled (which is
    /// what a bare `tokio::join!` on two calls this cheap actually gives:
    /// nothing here suspends unless the shared gate makes it). The first is
    /// driven to the point where its private index is built and its own
    /// credit is already reserved, then waiting at the publish site; the
    /// second is started only once that is confirmed, and the gate's entry
    /// counter proves BOTH have reached the same site before either is
    /// released. No conclusion is inferred from elapsed time.
    /// Which of the two then wins the write lock is not something this test
    /// controls or needs to: exactly one may publish, and the other must
    /// discard its own private index and credit without a trace.
    #[tokio::test]
    async fn two_concurrent_rebuilds_of_the_same_vindex_publish_exactly_once() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_entries_at,
            wait_search_reached,
        };
        use crate::payload::{Filter, Value};

        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (arc, scope) = cold_vindex_with_blobs(&vlog, &governor, 16, "idx-two-concurrent").await;
        let vdir = dir.path().join("vindex-idx-two-concurrent");

        arm_search_gate_at(
            SearchFailpoint::PayloadRebuildBeforePublish,
            "idx-two-concurrent",
        );
        let first = ensure_payload_loaded(
            &vlog,
            &vdir,
            &arc,
            scope.tenant,
            "idx-two-concurrent",
            false,
            &governor,
        );
        tokio::pin!(first);
        tokio::select! {
            result = &mut first => panic!("the first rebuild published without parking: {result:?}"),
            () = wait_search_reached(SearchFailpoint::PayloadRebuildBeforePublish, "idx-two-concurrent") => {}
        }
        let vector = arc.with_read(vector_share).await;
        assert!(
            governor.reserved_bytes() > vector,
            "the first rebuild must hold its own credit while waiting"
        );

        let second = ensure_payload_loaded(
            &vlog,
            &vdir,
            &arc,
            scope.tenant,
            "idx-two-concurrent",
            false,
            &governor,
        );
        tokio::pin!(second);
        tokio::select! {
            result = &mut second => panic!("the second rebuild completed before its gate: {result:?}"),
            () = wait_search_entries_at(SearchFailpoint::PayloadRebuildBeforePublish, "idx-two-concurrent", 2) => {}
        }

        release_search_gate_at(
            SearchFailpoint::PayloadRebuildBeforePublish,
            "idx-two-concurrent",
        );
        let (r1, r2) = tokio::join!(first, second);
        let results = [r1, r2];
        assert_eq!(
            results.iter().filter(|r| matches!(r, Ok(true))).count(),
            1,
            "exactly one of two concurrent rebuilds must publish: {results:?}"
        );
        assert_eq!(
            results.iter().filter(|r| matches!(r, Ok(false))).count(),
            1,
            "the loser must be a clean no-op, not an error: {results:?}"
        );

        let (loaded, delta, hits, vector) = arc
            .with_read(|g| {
                let hits =
                    Filter::Eq("tag".into(), Value::Keyword("v9".into())).evaluate(&g.payload);
                (
                    g.payload_loaded,
                    g.payload.memory_bytes().2,
                    hits,
                    vector_share(g),
                )
            })
            .await;
        assert!(loaded);
        assert_eq!(hits, vec![9], "the winning rebuild lost or misfiled a row");
        assert_eq!(
            governor.reserved_bytes(),
            Vindex::chunked_memory(delta) + vector,
            "the loser's credit leaked or double-booked against the winner's promise"
        );
    }

    /// `VINDEX.DROP` does not check outstanding `Arc` clones the way
    /// eviction does (`index_is_busy_for_eviction`): it removes the map
    /// entry and proceeds regardless, so a rebuild that is still holding its
    /// own clone keeps the `Vindex` alive - orphaned, reachable only through
    /// that clone - until it finishes. There is no payload mutation in this
    /// fixture, so the rebuild MUST publish into the orphan. Its credit stays
    /// charged until that last clone drops; returning it when the rebuild
    /// future returns would admit unaccounted heap beside a new index of the
    /// same name.
    #[tokio::test]
    async fn dropping_a_vindex_while_its_rebuild_is_parked_leaks_no_credit() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };

        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (entry, scope) = cold_vindex_with_blobs(&vlog, &governor, 8, "idx-drop-leak").await;
        let vindexes: RwLock<VindexSet> =
            RwLock::new(HashMap::from([("idx-drop-leak".to_owned(), entry)]));
        let vdir = dir.path().join("vindex-idx-drop-leak");
        let catalogue: RwLock<IdentityCatalogue> = RwLock::new(HashMap::new());
        let quota = Arc::new(crate::quota::TenantVectorQuota::new());

        // Held the way a request holds it: a clone taken from the map, kept
        // for the rebuild's whole span.
        let arc = vindex_entry(&vindexes, "idx-drop-leak").unwrap();
        {
            arm_search_gate_at(
                SearchFailpoint::PayloadRebuildBeforePublish,
                "idx-drop-leak",
            );
            let rebuild = ensure_payload_loaded(
                &vlog,
                &vdir,
                &arc,
                scope.tenant,
                "idx-drop-leak",
                false,
                &governor,
            );
            tokio::pin!(rebuild);
            tokio::select! {
                result = &mut rebuild => panic!("the rebuild published without parking: {result:?}"),
                () = wait_search_reached(SearchFailpoint::PayloadRebuildBeforePublish, "idx-drop-leak") => {}
            }
            let vector = arc.with_read(vector_share).await;
            assert!(
                governor.reserved_bytes() > vector,
                "the rebuild must hold its own credit while waiting"
            );

            // The drop that races it: the map still lists the entry (the
            // rebuild holds a SEPARATE clone), so this succeeds exactly as
            // it would with nothing racing.
            let dropped = drop_vindex(
                &vlog,
                &vindexes,
                &catalogue,
                dir.path(),
                &quota,
                "idx-drop-leak",
                scope.tenant,
                DropCredit::Fragment,
                skeg_vector::QuantKind::F32,
                false,
                false,
                false,
                &governor,
            )
            .await
            .expect("a drop must succeed even while a rebuild holds a clone");
            assert!(dropped);
            assert!(
                vindexes.read().get("idx-drop-leak").is_none(),
                "the map must no longer list the dropped vindex"
            );

            release_search_gate_at(
                SearchFailpoint::PayloadRebuildBeforePublish,
                "idx-drop-leak",
            );
            assert!(
                rebuild.await.expect("the orphaned rebuild must not fail"),
                "drop removes the map entry, not the rebuild's private snapshot"
            );
            let (payload_bytes, vector) = arc
                .with_read(|g| (g.payload.memory_bytes().2, vector_share(g)))
                .await;
            assert_eq!(
                governor.reserved_bytes(),
                Vindex::chunked_memory(payload_bytes) + vector,
                "the orphaned Vindex must still own the published rebuild credit"
            );
        }
        drop(arc);
        assert_eq!(
            governor.reserved_bytes(),
            0,
            "the rebuild's credit was not released once the orphaned vindex's \
             last clone dropped"
        );
    }

    /// A rebuild owns the `Arc` it was started with, not the vindex name it
    /// was started for. `VINDEX.DROP` deliberately permits an outstanding
    /// clone, and a new `VINDEX.CREATE idx` may therefore put a DIFFERENT
    /// entry under the same map key before the orphan completes. The old
    /// rebuild may finish its private snapshot, but it must never publish it
    /// into - or otherwise change - that new index.
    ///
    /// This is a characterisation test for the existing design, rather than
    /// a presently-red bug: `ensure_payload_loaded` already publishes through
    /// its captured `Arc`. It is deliberately kept next to the DROP race so a
    /// future refactor that resolves the name again at publication has a
    /// concrete counterexample.
    #[tokio::test]
    async fn an_orphaned_rebuild_cannot_publish_into_a_recreated_same_name_vindex() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };

        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (old, scope) = cold_vindex_with_blobs(&vlog, &governor, 8, "idx-drop-recreate").await;
        let vindexes: RwLock<VindexSet> = RwLock::new(HashMap::from([(
            "idx-drop-recreate".to_owned(),
            old.clone(),
        )]));
        let catalogue: RwLock<IdentityCatalogue> = RwLock::new(HashMap::new());
        let quota = Arc::new(crate::quota::TenantVectorQuota::new());
        let vdir = dir.path().join("vindex-idx-drop-recreate");

        let new = {
            arm_search_gate_at(
                SearchFailpoint::PayloadRebuildBeforePublish,
                "idx-drop-recreate",
            );
            let rebuild = ensure_payload_loaded(
                &vlog,
                &vdir,
                &old,
                scope.tenant,
                "idx-drop-recreate",
                false,
                &governor,
            );
            tokio::pin!(rebuild);
            tokio::select! {
                result = &mut rebuild => panic!("the old rebuild published without parking: {result:?}"),
                () = wait_search_reached(SearchFailpoint::PayloadRebuildBeforePublish, "idx-drop-recreate") => {}
            }

            assert!(
                drop_vindex(
                    &vlog,
                    &vindexes,
                    &catalogue,
                    dir.path(),
                    &quota,
                    "idx-drop-recreate",
                    scope.tenant,
                    DropCredit::Fragment,
                    skeg_vector::QuantKind::F32,
                    false,
                    false,
                    false,
                    &governor,
                )
                .await
                .unwrap(),
                "DROP must remove the old map entry while its rebuild is waiting"
            );

            let new = Arc::new(index_lock::IndexLock::new(
                "idx-drop-recreate",
                payload_vindex(&governor),
            ));
            vindexes
                .write()
                .insert("idx-drop-recreate".to_owned(), new.clone());

            release_search_gate_at(
                SearchFailpoint::PayloadRebuildBeforePublish,
                "idx-drop-recreate",
            );
            assert!(
                rebuild.await.unwrap(),
                "the orphaned rebuild still completes against its own captured index"
            );
            new
        };

        let old_hits = old
            .with_read(|g| {
                crate::payload::Filter::Eq(
                    "tag".into(),
                    crate::payload::Value::Keyword("v7".into()),
                )
                .evaluate(&g.payload)
            })
            .await;
        assert_eq!(
            old_hits,
            vec![7],
            "the orphaned rebuild did not finish against its captured index"
        );
        let payload_bytes = new.with_read(|g| g.payload.memory_bytes().2).await;
        assert_eq!(
            payload_bytes, 0,
            "the recreated index inherited payload fields from its dropped predecessor"
        );

        drop(old);
        assert_eq!(
            governor.reserved_bytes(),
            0,
            "the old index's payload credit outlived its final orphaned clone"
        );
    }

    /// Eviction, unlike drop, IS gated on outstanding clones
    /// (`index_is_busy_for_eviction`) - and a warm-time rebuild holds one for
    /// its whole span, the same way `warm_payload_indexes` does. This pins the
    /// eviction gate's composition with the rebuild path: busy
    /// while a caller's clone is outstanding, free again the instant it is
    /// not.
    #[tokio::test]
    async fn eviction_is_refused_while_a_rebuild_holds_its_clone_and_allowed_once_dropped() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };

        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (entry, scope) = cold_vindex_with_blobs(&vlog, &governor, 8, "idx-evict").await;
        let vindexes: RwLock<VindexSet> =
            RwLock::new(HashMap::from([("idx-evict".to_owned(), entry)]));
        let catalogue: RwLock<IdentityCatalogue> = RwLock::new(HashMap::new());
        let provenance = parking_lot::Mutex::new(provenance::Provenance::load(dir.path()));
        let quota = Arc::new(crate::quota::TenantVectorQuota::new());
        let vdir = dir.path().join("vindex-idx-evict");

        let evict = || {
            worker::vindex::on_evict(
                worker::WorkerCx {
                    vlog: &vlog,
                    vindexes: &vindexes,
                    catalogue: &catalogue,
                    provenance: &provenance,
                    dir: dir.path(),
                    vsearch_pool: None,
                    quota: &quota,
                    memory: &governor,
                    tier: skeg_vector::QuantKind::F32,
                    mmap_tier: false,
                    mmap_graph: false,
                    read_only: false,
                    pressure: None,
                },
                "idx-evict".to_owned(),
            )
        };

        // Held exactly the way `warm_payload_indexes` holds it: a clone taken
        // from the map, kept for the rebuild's whole span.
        let arc = vindex_entry(&vindexes, "idx-evict").unwrap();
        {
            arm_search_gate_at(SearchFailpoint::PayloadRebuildBeforePublish, "idx-evict");
            let rebuild = ensure_payload_loaded(
                &vlog,
                &vdir,
                &arc,
                scope.tenant,
                "idx-evict",
                false,
                &governor,
            );
            tokio::pin!(rebuild);
            tokio::select! {
                result = &mut rebuild => panic!("the rebuild published without parking: {result:?}"),
                () = wait_search_reached(SearchFailpoint::PayloadRebuildBeforePublish, "idx-evict") => {}
            }

            assert!(
                matches!(evict().await, ShardResp::Refused(ShardError::Busy)),
                "the worker must refuse eviction while the rebuild's clone is outstanding"
            );
            assert!(
                vindexes.read().contains_key("idx-evict"),
                "a refused eviction must leave the resident entry in place"
            );

            release_search_gate_at(SearchFailpoint::PayloadRebuildBeforePublish, "idx-evict");
            assert!(
                rebuild
                    .await
                    .expect("a generous budget must admit the rebuild"),
                "the cold rebuild must publish before the final eviction"
            );
        }
        drop(arc);

        assert!(matches!(evict().await, ShardResp::Evicted(true)));
        assert!(
            vindexes.read().get("idx-evict").is_none(),
            "the free entry must be removed by the real eviction path"
        );
    }

    /// The slow rebuild runs without the index lock. Its final publication
    /// must therefore reject a payload mutation that committed while the
    /// private index was being built, rather than overwriting that delta.
    #[tokio::test]
    async fn a_payload_mutation_in_the_rebuild_publish_gap_is_not_overwritten() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };
        use crate::payload::{Filter, Value};

        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (arc, scope) = cold_vindex_with_blobs(&vlog, &governor, 8, "idx-mutation-gap").await;
        let vdir = dir.path().join("vindex-idx-mutation-gap");
        arm_search_gate_at(
            SearchFailpoint::PayloadRebuildBeforePublish,
            "idx-mutation-gap",
        );
        let rebuild = ensure_payload_loaded(
            &vlog,
            &vdir,
            &arc,
            scope.tenant,
            "idx-mutation-gap",
            false,
            &governor,
        );
        tokio::pin!(rebuild);
        tokio::select! {
            result = &mut rebuild => panic!("rebuild ended before publication gate: {result:?}"),
            () = wait_search_reached(SearchFailpoint::PayloadRebuildBeforePublish, "idx-mutation-gap") => {}
        }

        let fields = vec![("tag".into(), Value::Keyword("new".into()))];
        arc.with_write(|g| {
            // The write path's payload half: reserve before applying the
            // mutation, then commit it while the rebuild is waiting.
            let want = g
                .payload
                .memory_bytes()
                .2
                .saturating_add(PayloadIndex::estimate_upsert_bytes(&fields));
            let governor = g.governor.clone();
            g.reserve_payload_memory(&governor, want).unwrap();
            g.payload.upsert(99, fields);
        })
        .await;

        release_search_gate_at(
            SearchFailpoint::PayloadRebuildBeforePublish,
            "idx-mutation-gap",
        );
        let error = rebuild
            .as_mut()
            .await
            .expect_err("the rebuild must refuse its stale private snapshot");
        assert!(
            error.contains("raced a mutation"),
            "wrong rejection: {error}"
        );
        let (loaded, hits, reserved, delta) = arc
            .with_read(|g| {
                let hits =
                    Filter::Eq("tag".into(), Value::Keyword("new".into())).evaluate(&g.payload);
                (
                    g.payload_loaded,
                    hits,
                    Vindex::reservation_bytes(&g.payload_memory),
                    g.payload.memory_bytes().2,
                )
            })
            .await;
        assert!(!loaded, "the stale rebuild marked the partial index loaded");
        assert_eq!(hits, vec![99], "the committed delta was overwritten");
        assert_eq!(
            reserved,
            Vindex::chunked_memory(delta),
            "the live delta lost its reservation when the rebuild was refused"
        );
    }

    /// The ordinary case: nothing raced, so the fold swaps the delta for the
    /// mapped file, the delta heap clears, postings still answer correctly,
    /// and the payload promise shrinks to match what actually remains.
    #[test]
    fn fold_swaps_to_the_mapped_file_and_clears_the_delta_when_nothing_raced() {
        use crate::payload::Value;

        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let mut idx = payload_vindex(&governor);
        let generation = idx.generation.get();
        idx.payload
            .upsert(1, vec![("tag".into(), Value::Keyword("old".into()))]);
        idx.reserve_payload_memory(&governor, idx.payload.memory_bytes().2)
            .unwrap();
        assert!(governor.reserved_bytes() > 0, "the delta must be reserved");
        let epoch_before = idx.payload.epoch().unwrap();

        let tmp = tempfile::TempDir::new().unwrap();
        let disk = payload_disk_of(
            tmp.path(),
            (1, 0),
            generation,
            1,
            "tag",
            &Value::Keyword("old".into()),
        );
        let expected_directory = disk.directory_heap_bytes();

        let credit = governor
            .try_reserve(Vindex::chunked_memory(expected_directory))
            .expect("the candidate's own credit");
        assert!(
            idx.try_fold_payload(generation, epoch_before, disk, credit)
                .is_ok()
        );
        let (_, mapped, delta) = idx.payload.memory_bytes();
        assert_eq!(delta, 0, "the delta did not clear after a clean fold");
        assert!(mapped > 0, "the fold did not adopt the mapped file");
        assert_eq!(
            crate::payload::Filter::Eq("tag".into(), Value::Keyword("old".into()))
                .evaluate(&idx.payload),
            vec![1],
            "the fold changed what a filtered search sees"
        );
        assert_eq!(
            governor.reserved_bytes(),
            Vindex::chunked_memory(expected_directory),
            "the payload promise was not trued up to the resident directory after the fold"
        );
    }

    /// The postings themselves become a mapping after a fold, but their parsed
    /// field/value directory remains an ordinary heap `BTreeMap`.  The payload
    /// promise must follow that directory across the swap: releasing the whole
    /// delta promise would otherwise make resident directory bytes invisible to
    /// admission exactly when a large folded index is published.
    #[test]
    fn fold_keeps_the_mapped_payload_directory_admitted() {
        use crate::payload::Value;

        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let mut idx = payload_vindex(&governor);
        let generation = idx.generation.get();

        // Each value has its own directory entry.  Make the directory exceed
        // one governor chunk, so this cannot accidentally pass because both
        // the expected reservation and a zero reservation round alike.
        for id in 0..512_u64 {
            idx.payload.upsert(
                id,
                vec![(
                    "tag".into(),
                    Value::Keyword(format!("{id:04x}-{}", "x".repeat(4096))),
                )],
            );
        }
        idx.reserve_payload_memory(&governor, idx.payload.memory_bytes().2)
            .unwrap();
        let epoch_before = idx.payload.epoch().unwrap();

        let tmp = tempfile::TempDir::new().unwrap();
        idx.payload.persist(tmp.path(), (1, 0), generation).unwrap();
        let disk = crate::payload_disk::DiskPostings::open(tmp.path(), (1, 0), generation)
            .expect("the payload index just persisted must reopen");
        let expected_directory = disk.directory_heap_bytes();
        assert!(
            expected_directory > MEMORY_CHUNK,
            "fixture must cross a reservation chunk: directory={expected_directory}"
        );

        let credit = governor
            .try_reserve(Vindex::chunked_memory(expected_directory))
            .expect("the candidate's own credit");
        assert!(
            idx.try_fold_payload(generation, epoch_before, disk, credit)
                .is_ok()
        );
        assert_eq!(
            governor.reserved_bytes(),
            Vindex::chunked_memory(expected_directory),
            "the folded directory remains resident and must remain admitted"
        );
    }

    /// The directory's credit is exactly as RAII as the delta's: it lives in
    /// the same `Option<MemoryReservation>`, so dropping (or evicting) the
    /// folded `Vindex` must release it, not leak it as a promise nothing
    /// will ever true up again.
    #[test]
    fn dropping_a_folded_vindex_releases_the_directory_credit() {
        use crate::payload::Value;

        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let mut idx = payload_vindex(&governor);
        let generation = idx.generation.get();
        for id in 0..512_u64 {
            idx.payload.upsert(
                id,
                vec![(
                    "tag".into(),
                    Value::Keyword(format!("{id:04x}-{}", "x".repeat(4096))),
                )],
            );
        }
        idx.reserve_payload_memory(&governor, idx.payload.memory_bytes().2)
            .unwrap();
        let epoch_before = idx.payload.epoch().unwrap();
        let tmp = tempfile::TempDir::new().unwrap();
        idx.payload.persist(tmp.path(), (1, 0), generation).unwrap();
        let disk = crate::payload_disk::DiskPostings::open(tmp.path(), (1, 0), generation).unwrap();
        let credit = governor
            .try_reserve(Vindex::chunked_memory(disk.directory_heap_bytes()))
            .expect("the candidate's own credit");
        assert!(
            idx.try_fold_payload(generation, epoch_before, disk, credit)
                .is_ok()
        );
        assert!(
            governor.reserved_bytes() > 0,
            "the fold must have admitted the directory"
        );

        drop(idx);
        assert_eq!(
            governor.reserved_bytes(),
            0,
            "dropping the folded vindex must release the directory's credit"
        );
    }

    /// A write that committed after the fold observed its epoch must not be
    /// silently discarded by the swap: the fold must recognise it changed
    /// and leave the live, fully up to date index in place.
    #[test]
    fn fold_is_skipped_when_the_index_mutated_after_the_epoch_was_observed() {
        use crate::payload::Value;

        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let mut idx = payload_vindex(&governor);
        let generation = idx.generation.get();
        idx.payload
            .upsert(1, vec![("tag".into(), Value::Keyword("old".into()))]);
        let epoch_before = idx.payload.epoch().unwrap();

        let tmp = tempfile::TempDir::new().unwrap();
        let disk = payload_disk_of(
            tmp.path(),
            (1, 0),
            generation,
            1,
            "tag",
            &Value::Keyword("old".into()),
        );

        // Races the write the fold above would have persisted: this commits
        // AFTER the epoch the fold observed, so the file being swapped in
        // does not know about it.
        idx.payload
            .upsert(2, vec![("tag".into(), Value::Keyword("new".into()))]);

        let credit = governor
            .try_reserve(Vindex::chunked_memory(disk.directory_heap_bytes()))
            .expect("the candidate's own credit");
        assert_eq!(
            idx.try_fold_payload(generation, epoch_before, disk, credit),
            Err(FoldRefusal::Stale)
        );
        assert_eq!(
            crate::payload::Filter::Eq("tag".into(), Value::Keyword("new".into()))
                .evaluate(&idx.payload),
            vec![2],
            "a skipped fold must not have dropped the racing write"
        );
        assert_eq!(
            crate::payload::Filter::Eq("tag".into(), Value::Keyword("old".into()))
                .evaluate(&idx.payload),
            vec![1],
            "a skipped fold must leave the pre-existing row untouched too"
        );
    }

    /// A fold that started against one incarnation of an index must not land
    /// on a different one that has since taken the same name: `generation`
    /// is the check that stops it, independent of the epoch.
    #[test]
    fn fold_is_skipped_when_the_generation_changed() {
        use super::*;
        use crate::payload::Value;

        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let mut idx = payload_vindex(&governor);
        let generation = idx.generation.get();
        idx.payload
            .upsert(1, vec![("tag".into(), Value::Keyword("old".into()))]);
        let epoch_before = idx.payload.epoch().unwrap();

        let tmp = tempfile::TempDir::new().unwrap();
        let disk = payload_disk_of(
            tmp.path(),
            (1, 0),
            generation,
            1,
            "tag",
            &Value::Keyword("old".into()),
        );

        idx.generation = IndexGeneration::new(generation.wrapping_add(1));
        let credit = governor
            .try_reserve(Vindex::chunked_memory(disk.directory_heap_bytes()))
            .expect("the candidate's own credit");
        assert_eq!(
            idx.try_fold_payload(generation, epoch_before, disk, credit),
            Err(FoldRefusal::Stale)
        );
        assert_eq!(
            crate::payload::Filter::Eq("tag".into(), Value::Keyword("old".into()))
                .evaluate(&idx.payload),
            vec![1],
            "a generation mismatch must leave the live index exactly as it was"
        );
    }

    /// `reserve_payload_memory` is `reserve_memory`'s shape, applied to the
    /// SEPARATE payload promise: it grows on request, refuses when the
    /// governor has no room, and a refusal leaves the vector-side promise
    /// (and everything else about the index) untouched.
    #[test]
    fn payload_memory_reserves_and_refuses_independently_of_vector_memory() {
        use super::*;

        #[derive(Debug)]
        struct FixedMemory(u64);
        impl crate::memory::MemorySource for FixedMemory {
            fn headroom(&self) -> crate::memory::Headroom {
                crate::memory::Headroom::Known(self.0)
            }
        }

        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(
                Arc::new(FixedMemory(2 * MEMORY_CHUNK)),
                None,
                Some(0),
            )
            .unwrap(),
        );
        let backend = VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(
            4,
            skeg_vector::QuantKind::F32,
        )));
        let mut idx = Vindex::new_with_governor(backend, 1, Arc::clone(&governor));

        // Grows, and the vector promise is untouched.
        idx.reserve_payload_memory(&governor, MEMORY_CHUNK / 2)
            .unwrap();
        assert_eq!(governor.reserved_bytes(), MEMORY_CHUNK);
        assert!(
            idx.memory.is_none(),
            "payload admission grew the vector promise"
        );

        // A vector reservation stacks with the payload one on the SAME
        // governor: together they exceed the fixed 2-chunk budget.
        let vector_err = idx.reserve_memory(&governor, 2 * MEMORY_CHUNK).unwrap_err();
        assert!(matches!(
            vector_err,
            crate::memory::MemoryRejected::NoHeadroom { .. }
        ));
        assert_eq!(
            governor.reserved_bytes(),
            MEMORY_CHUNK,
            "a refused vector reservation must not touch the payload promise \
             or leak a partial one of its own"
        );

        // Shrinking back to zero releases the promise entirely.
        idx.reserve_payload_memory(&governor, 0).unwrap();
        assert_eq!(governor.reserved_bytes(), 0);
    }

    /// Heap already resident is charged even when the budget has no room for
    /// it, and then nothing new is admitted: the promise is accounting, and
    /// an admission past it would be memory the budget never had.
    #[test]
    fn resident_heap_past_the_budget_is_charged_and_refuses_what_follows() {
        use super::*;

        #[derive(Debug)]
        struct FixedMemory(u64);
        impl crate::memory::MemorySource for FixedMemory {
            fn headroom(&self) -> crate::memory::Headroom {
                crate::memory::Headroom::Known(self.0)
            }
        }

        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(
                Arc::new(FixedMemory(2 * MEMORY_CHUNK)),
                None,
                Some(0),
            )
            .unwrap(),
        );
        let mut flat = skeg_vector::FlatIndex::new(256, skeg_vector::QuantKind::F32);
        for id in 0..3_000u64 {
            flat.insert(id, &[id as f32; 256]);
        }
        let mut idx = Vindex::new_with_governor(
            VectorBackend::Flat(Box::new(flat)),
            1,
            Arc::clone(&governor),
        );
        let resident = idx.backend.resident_bytes();
        assert!(resident > 2 * MEMORY_CHUNK);
        idx.reserve_memory(&governor, MEMORY_CHUNK).unwrap();
        let over_before =
            skeg_telemetry::counter_value(skeg_telemetry::Counter::MemoryResidentOverBudget);

        idx.settle_memory();
        assert_eq!(Vindex::reservation_bytes(&idx.memory), resident);
        assert_eq!(governor.reserved_bytes(), resident);
        assert!(
            skeg_telemetry::counter_value(skeg_telemetry::Counter::MemoryResidentOverBudget)
                > over_before,
            "the excess was not recorded"
        );
        assert!(
            governor.try_reserve(1).is_err(),
            "an admission past the excess"
        );
        assert!(
            idx.reserve_write_memory(&governor, resident + 1024, None)
                .is_err(),
            "a write admitted past the excess"
        );
        assert_eq!(
            governor.reserved_bytes(),
            resident,
            "a refusal moved the promise"
        );
    }

    /// `resident_bytes` is the backend's estimate, and the promise follows
    /// it. The child below sets it beside what the allocator saw the whole
    /// process take for the same index, for each shape the promise follows:
    /// delta only, flushed run, consolidated graph, IVF router. The estimate
    /// may fall short of the heap - capacity slack, maps, `versions` are its
    /// known omissions - but never above it: a promise wider than the heap
    /// would refuse writes for memory nobody holds.
    #[test]
    fn the_resident_estimate_never_exceeds_the_heap() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::tests::resident_estimate_child",
                "--exact",
                "--include-ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let rows: Vec<(String, u64, u64)> = stdout
            .lines()
            .filter_map(|l| l.split_once("RESIDENT-ESTIMATE ").map(|(_, m)| m))
            .map(|m| {
                let f: Vec<&str> = m.split(' ').collect();
                (
                    f[0].to_owned(),
                    f[1].parse().unwrap(),
                    f[2].parse().unwrap(),
                )
            })
            .collect();
        let shapes: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(
            shapes,
            ["delta", "flushed", "consolidated", "ivf"],
            "{stdout}"
        );
        for (shape, estimate, heap) in &rows {
            assert!(
                estimate <= heap,
                "{shape}: estimate {estimate} over the heap {heap}"
            );
            assert!(*estimate > 0, "{shape}: nothing estimated");
        }
    }

    #[test]
    #[ignore = "measures the whole process: run alone, by the test above"]
    fn resident_estimate_child() {
        use crate::counting_allocator::process_live_bytes;
        let dir = tempfile::TempDir::new().unwrap();
        let before = process_live_bytes();
        let mut idx = DiskVamanaIndex::create_empty(dir.path(), 32, 32).unwrap();
        idx.set_auto_flush(false);
        let mut next = 0u64;
        let mut fill = |idx: &mut DiskVamanaIndex| {
            for _ in 0..4_000 {
                idx.insert(next, &[next as f32; 32]).unwrap();
                next += 1;
            }
        };
        let measure = |idx: &DiskVamanaIndex, shape: &str| {
            let heap = process_live_bytes() - before;
            println!("RESIDENT-ESTIMATE {shape} {} {heap}", idx.resident_bytes());
        };
        fill(&mut idx);
        measure(&idx, "delta");
        let job = idx.flush_begin().unwrap().unwrap();
        let built = job.build(dir.path()).unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        measure(&idx, "flushed");
        fill(&mut idx);
        let job = idx.consolidate_begin().unwrap().unwrap();
        let built = job.build(dir.path()).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
        measure(&idx, "consolidated");
        let job = idx.ivf_begin(0, 8).unwrap().unwrap();
        let built = job.build().unwrap();
        idx.ivf_finish(built).unwrap().expect_clean();
        measure(&idx, "ivf");
    }

    /// A planned runs merge holds, at its peak, no more heap than its plan
    /// says to reserve: the whole process, every thread, from the begin's
    /// snapshot to the finish, at dimension 384, the dimension of the consumer's index.
    #[test]
    fn a_planned_runs_merge_stays_within_its_plan() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "shard::tests::planned_merge_child",
                "--exact",
                "--include-ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let m = stdout
            .lines()
            .find_map(|l| l.split_once("PLANNED-MERGE ").map(|(_, m)| m.to_owned()))
            .expect(&stdout);
        let f: Vec<i64> = m.split(' ').map(|x| x.parse().unwrap()).collect();
        let (plan, peak, rows) = (f[0], f[1], f[2]);
        assert_eq!(rows, 8192, "the plan took two runs");
        assert!(peak <= plan, "peak {peak} over the plan's {plan}");
        assert!(peak > 0, "nothing measured");
    }

    #[test]
    #[ignore = "measures the whole process: run alone, by the test above"]
    fn planned_merge_child() {
        use crate::counting_allocator::{
            process_live_bytes, process_peak_bytes, process_reset_peak,
        };
        let dir = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(dir.path(), 384, 64).unwrap();
        idx.set_auto_flush(false);
        for id in 0..3 * 4096u64 {
            let v: Vec<f32> = (0..384)
                .map(|d| ((id * 7 + d) % 97) as f32 / 97.0)
                .collect();
            idx.insert(id, &v).unwrap();
            if idx.delta_len() == 4096 {
                let job = idx.flush_begin().unwrap().unwrap();
                idx.flush_finish(job.build(dir.path()).unwrap())
                    .unwrap()
                    .expect_clean();
            }
        }
        let plan = idx.runs_merge_plan(8192, false).unwrap().unwrap();
        let before = process_live_bytes();
        process_reset_peak();
        let job = idx.merge_runs_begin_planned(&plan).unwrap().unwrap();
        let built = job.build(dir.path()).unwrap();
        idx.merge_runs_finish(built).unwrap().expect_clean();
        let peak = process_peak_bytes() - before;
        println!("PLANNED-MERGE {} {peak} {}", plan.bytes(), plan.rows());
    }

    /// An index is charged for what it holds from the moment its lock exists,
    /// before any write: a loaded index is heap already.
    #[test]
    fn a_loaded_index_is_charged_before_its_first_write() {
        use super::*;
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let mut flat = skeg_vector::FlatIndex::new(256, skeg_vector::QuantKind::F32);
        for id in 0..3_000u64 {
            flat.insert(id, &[id as f32; 256]);
        }
        let idx = Vindex::new_with_governor(
            VectorBackend::Flat(Box::new(flat)),
            1,
            Arc::clone(&governor),
        );
        let resident = idx.backend.resident_bytes();
        let _lock = index_lock::IndexLock::new("loaded", idx);
        assert_eq!(governor.reserved_bytes(), resident);
    }

    /// The two admission promises are one logical decision.  In particular,
    /// a payload refusal after the vector half found room must not strand the
    /// vector chunk: that chunk would make a later unrelated write fail even
    /// though this write never staged nor committed anything.
    #[test]
    fn payload_refusal_rolls_back_the_vector_admission_candidate() {
        use super::*;

        #[derive(Debug)]
        struct FixedMemory(u64);
        impl crate::memory::MemorySource for FixedMemory {
            fn headroom(&self) -> crate::memory::Headroom {
                crate::memory::Headroom::Known(self.0)
            }
        }

        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(Arc::new(FixedMemory(MEMORY_CHUNK)), None, Some(0))
                .unwrap(),
        );
        let backend = VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(
            4,
            skeg_vector::QuantKind::F32,
        )));
        let mut idx = Vindex::new_with_governor(backend, 1, Arc::clone(&governor));

        let refused = idx.reserve_write_memory(&governor, MEMORY_CHUNK / 2, Some(MEMORY_CHUNK / 2));
        assert!(refused.is_err(), "the payload half must run out of room");
        assert!(idx.memory.is_none());
        assert!(idx.payload_memory.is_none());
        assert_eq!(
            governor.reserved_bytes(),
            0,
            "a rejected two-part admission left a vector reservation behind"
        );

        idx.reserve_memory(&governor, MEMORY_CHUNK / 2)
            .expect("the rejected write must not poison the next admission");
    }

    /// Growing both promises must be judged against their final four chunks,
    /// not against a six-chunk temporary made of both old and both new
    /// promises.  The latter is a false refusal at an otherwise valid limit.
    #[test]
    fn paired_growth_does_not_require_a_double_reservation_peak() {
        use super::*;

        #[derive(Debug)]
        struct FixedMemory(u64);
        impl crate::memory::MemorySource for FixedMemory {
            fn headroom(&self) -> crate::memory::Headroom {
                crate::memory::Headroom::Known(self.0)
            }
        }

        let governor = Arc::new(
            crate::memory::MemoryGovernor::new(
                Arc::new(FixedMemory(4 * MEMORY_CHUNK)),
                None,
                Some(0),
            )
            .unwrap(),
        );
        let backend = VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(
            4,
            skeg_vector::QuantKind::F32,
        )));
        let mut idx = Vindex::new_with_governor(backend, 1, Arc::clone(&governor));
        idx.reserve_write_memory(&governor, MEMORY_CHUNK / 2, Some(MEMORY_CHUNK / 2))
            .unwrap();

        idx.reserve_write_memory(&governor, MEMORY_CHUNK + 1, Some(MEMORY_CHUNK + 1))
            .expect("the final four chunks fit exactly and must be admitted");
        assert_eq!(governor.reserved_bytes(), 4 * MEMORY_CHUNK);
    }

    /// The answer follows the hits, not the reads.
    ///
    /// One read is waiting while the rest finish, which is the only way the
    /// overlapped path ever assembles its answer out of order. The hits'
    /// order is the shard's contract here; what a search finally shows is
    /// sorted by score afterwards, so a merge would hide the difference and
    /// this asserts it where it exists.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_attach_answers_in_the_order_of_the_hits() {
        use super::*;
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };
        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let scope = BlobScope {
            tenant: 0,
            generation: IndexGeneration::LEGACY,
            name: "idx",
        };
        // Big enough that reading one is not a memory hit, so the reads
        // overlap rather than being made plainly one after another.
        let blob = |id: u64| {
            let mut b = vec![0u8; 128 * 1024];
            b[..8].copy_from_slice(&id.to_le_bytes());
            Bytes::from(b)
        };
        let hits: Vec<(u64, f32, u64)> = (0..12u64).map(|id| (id, 1.0 - id as f32, 1)).collect();
        for &(id, _, version) in &hits {
            vlog.tenant(0)
                .set(&scope.key(id, version), &blob(id), Durability::Relaxed)
                .await
                .expect("a blob to read back");
        }
        drop(vlog);
        // Reopened, so the blobs are on the disk and not in the cache: a
        // cached blob is handed back without a read, and a read is what the
        // gate below parks.
        let vlog = VLog::open(dir.path()).await.unwrap();

        arm_search_gate_at(SearchFailpoint::PayloadReadHolds, "5");
        // The attach itself stays on this task - it is not Send - so the
        // release runs beside it.
        let releasing = tokio::spawn(async {
            wait_search_reached(SearchFailpoint::PayloadReadHolds, "5").await;
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            release_search_gate_at(SearchFailpoint::PayloadReadHolds, "5");
        });
        let governor = crate::memory::MemoryGovernor::unlimited_for_tests();
        let (out, _overhead) = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            attach_payloads(&vlog, scope, hits, true, None, &governor),
        )
        .await
        .expect("the attach answered")
        .expect("every blob is there to read");
        releasing.await.expect("the release did not panic");

        for (at, (id, _, _, blob)) in out.iter().enumerate() {
            assert_eq!(
                *id as usize, at,
                "the answer is not in the order of the hits"
            );
            let blob = blob.as_ref().expect("every hit has a blob");
            assert_eq!(
                u64::from_le_bytes(blob[..8].try_into().unwrap()),
                *id,
                "a blob was attached to another hit"
            );
        }
    }

    #[tokio::test]
    async fn audit_payload_snapshot_retries_without_another_log_mutation() {
        use super::*;
        let dir = tempfile::TempDir::new().unwrap();
        let vlog = VLog::open(dir.path()).await.unwrap();
        let entry = Arc::new(index_lock::IndexLock::new(
            "idx",
            Vindex::new(
                VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(
                    4,
                    skeg_vector::QuantKind::F32,
                ))),
                0,
            )
            // The subject is the persisted file and its retry, so the
            // fixture says durable instead of taking flat's ephemeral
            // default and its scratch root.
            .with_persistence(Persistence::Durable),
        ));
        let indexes = RwLock::new(HashMap::from([("idx".to_owned(), entry)]));
        let vdir = dir.path().join("vindex-idx");
        std::fs::create_dir(&vdir).unwrap();
        // A directory at the destination makes the final rename fail.
        let payload = vdir.join("payload.idx");
        std::fs::create_dir(&payload).unwrap();
        let mut written = HashMap::new();
        snapshot_and_payload_indexes(&vlog, &indexes, dir.path(), 0, &mut written, false).await;
        assert!(
            skeg_core::snapshot::read(dir.path()).is_some(),
            "log snapshot must succeed first"
        );
        assert!(
            !written.contains_key("idx"),
            "payload persistence must have failed"
        );
        std::fs::remove_dir(&payload).unwrap();
        snapshot_and_payload_indexes(&vlog, &indexes, dir.path(), 0, &mut written, false).await;
        assert!(
            payload.is_file(),
            "an unchanged log suppressed retry of a failed payload snapshot"
        );
        assert!(written.contains_key("idx"));
    }

    #[tokio::test]
    async fn audit_explicit_snapshot_still_forces_a_write_on_idle_store() {
        use super::*;
        let dir = tempfile::TempDir::new().unwrap();
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 1, false, skeg_vector::QuantKind::Int8, 1)
                .unwrap();
        shards.write_snapshot_and_payload_indexes().await;
        let snapshot = dir.path().join("shard-0").join("index.snapshot");
        assert!(snapshot.is_file(), "first snapshot must exist");
        std::fs::remove_file(&snapshot).unwrap();
        shards.write_snapshot_and_payload_indexes().await;
        assert!(
            snapshot.is_file(),
            "explicit force became a no-op on an unchanged log"
        );
    }

    #[test]
    fn a_resolved_index_is_busy_for_eviction_before_it_takes_the_index_lock() {
        let entry = std::sync::Arc::new(super::index_lock::IndexLock::new(
            "resolved",
            super::Vindex::new(
                super::VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(
                    4,
                    skeg_vector::QuantKind::F32,
                ))),
                0,
            ),
        ));
        assert!(!super::index_is_busy_for_eviction(&entry));

        let request = std::sync::Arc::clone(&entry);
        assert!(
            super::index_is_busy_for_eviction(&entry),
            "a resolved request can make eviction refuse before it takes a guard"
        );

        drop(request);
        assert!(!super::index_is_busy_for_eviction(&entry));
    }

    mod placement_registry {
        use crate::shard::ShardSet;

        /// A point operation queued behind a drop must not recreate the
        /// dropped index's owner map when it resumes.
        #[tokio::test]
        async fn a_point_op_queued_behind_a_drop_does_not_recreate_the_index() {
            let dir = tempfile::tempdir().unwrap();
            let shards = std::sync::Arc::new(
                ShardSet::open_mode_with_workers(
                    dir.path(),
                    2,
                    false,
                    skeg_vector::QuantKind::Int8,
                    1,
                )
                .unwrap(),
            );
            shards.vindex_create("dp", 4, 1, 1).await.unwrap();
            shards
                .vset("dp", 1, vec![1.0, 0.0, 0.0, 0.0], 0, None, None)
                .await
                .unwrap();
            let exclusive = shards.placement_exclusive("dp").await;
            let s2 = std::sync::Arc::clone(&shards);
            let queued = tokio::spawn(async move { s2.vget("dp", 1).await });
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            assert!(
                !queued.is_finished(),
                "the read must queue behind the exclusive holder"
            );
            shards.drop_router_state_locked("dp").unwrap();
            drop(exclusive);
            let answer = queued.await.unwrap();
            assert!(
                answer.is_err(),
                "a read served after the drop must not succeed: {answer:?}"
            );
            assert!(
                !shards.inner.owners.read().contains_key("dp"),
                "the dropped index's owner map was recreated"
            );
            assert_eq!(
                shards.placement_registry_len(),
                0,
                "the orphan lock must be gone"
            );
        }

        /// Looking up names that do not exist must not retain placement locks.
        #[tokio::test]
        async fn unknown_names_leave_no_placement_entry_behind() {
            let dir = tempfile::tempdir().unwrap();
            let shards = ShardSet::open_mode_with_workers(
                dir.path(),
                2,
                false,
                skeg_vector::QuantKind::Int8,
                1,
            )
            .unwrap();
            for i in 0..200u32 {
                let _ = shards.vget(&format!("nope-{i}"), 1).await;
            }
            assert_eq!(shards.placement_registry_len(), 0);
        }
    }

    use std::collections::BTreeSet;
    use std::fs;
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    use super::*;
    use tempfile::TempDir;

    #[test]
    fn validate_vindex_name_blocks_path_traversal() {
        // The traversal vectors a client can send over the native protocol.
        for bad in [
            "..",
            ".",
            "../x",
            "../../../../tmp/pwned",
            "a/b",
            "a\\b",
            "with space",
            "nul\0byte",
            "",
        ] {
            assert!(
                validate_vindex_name(bad).is_err(),
                "expected reject: {bad:?}"
            );
        }
        // Legit names, including the `{tenant}::{name}` scoped form RESP3 builds.
        for ok in ["idx", "my-index_1", "v.2", "deadbeefcafe::user_idx"] {
            assert!(validate_vindex_name(ok).is_ok(), "expected accept: {ok:?}");
        }
        // Over-long is rejected.
        assert!(validate_vindex_name(&"a".repeat(256)).is_err());
    }

    /// The limit is the scoped name's, so a tenant's prefix counts.
    #[test]
    fn the_name_limit_counts_the_tenant_scope() {
        let scope = format!("{}::", "ab".repeat(16));
        for (name, ok) in [
            ("n".repeat(MAX_VINDEX_NAME), true),
            ("n".repeat(MAX_VINDEX_NAME + 1), false),
            (
                format!("{scope}{}", "n".repeat(MAX_VINDEX_NAME - scope.len())),
                true,
            ),
            (
                format!("{scope}{}", "n".repeat(MAX_VINDEX_NAME - scope.len() + 1)),
                false,
            ),
        ] {
            assert_eq!(
                validate_vindex_name(&name).is_ok(),
                ok,
                "{} bytes",
                name.len()
            );
        }
    }

    /// Every file a name becomes fits a file name: a name of the limit is
    /// created, resharded (the router's temporary file is the longest) and
    /// reopened on a real file system; one byte more is refused before
    /// anything of it exists.
    #[tokio::test]
    async fn a_name_of_the_limit_lives_on_disk_and_one_byte_more_is_refused_first() {
        let dir = tempfile::TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let name = "n".repeat(MAX_VINDEX_NAME);
        shards.vindex_create(&name, 4, 1, 1).await.unwrap();
        for id in 0..64u64 {
            shards
                .vset(&name, id, vec![id as f32, 1.0, 2.0, 3.0], 0, None, None)
                .await
                .unwrap();
        }
        shards.reshard(&name, 0.5, 4, 0).await.expect("reshard");
        assert!(crate::router::router_path(dir.path(), &name).exists());
        let long = "n".repeat(MAX_VINDEX_NAME + 1);
        assert!(
            shards.vindex_create(&long, 4, 1, 1).await.is_err(),
            "{} bytes created",
            long.len()
        );
        shards.shutdown().await.unwrap();
        for shard in 0..2 {
            assert!(
                !dir.path()
                    .join(format!("shard-{shard}/vindex-{long}"))
                    .exists(),
                "shard {shard}"
            );
        }
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert!(shards.router(&name).is_some(), "the router reopens");
        shards.shutdown().await.unwrap();
    }

    /// A search that ran and found nothing, for a pool job to answer.
    fn nothing_walked() -> Walked {
        let mut idx = Vindex::new(
            VectorBackend::Flat(Box::new(skeg_vector::FlatIndex::new(4, QuantKind::F32))),
            1,
        );
        search_vindex(&mut idx, "t", &[0.0; 4], 0, 0, &None, None).unwrap()
    }

    #[tokio::test]
    async fn vsearch_pool_rejects_work_when_its_queue_is_full() {
        let pool = VsearchPool::new(1).unwrap();
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let first = pool
            .submit(move || {
                started_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                Ok(nothing_walked())
            })
            .unwrap();
        started_rx.recv_timeout(Duration::from_secs(1)).unwrap();

        let second = pool.submit(|| Ok(nothing_walked())).unwrap();
        let err = pool.submit(|| Ok(nothing_walked())).unwrap_err();
        assert_eq!(err, "vsearch queue is full");

        release_tx.send(()).unwrap();
        first.await.unwrap().unwrap();
        second.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn vsearch_pool_runs_jobs_in_parallel() {
        let pool = VsearchPool::new(2).unwrap();
        let barrier = Arc::new(Barrier::new(3));
        let (entered_tx, entered_rx) = mpsc::channel();
        let mut replies = Vec::new();

        for _ in 0..2 {
            let barrier = barrier.clone();
            let entered_tx = entered_tx.clone();
            replies.push(
                pool.submit(move || {
                    entered_tx.send(()).unwrap();
                    barrier.wait();
                    Ok(nothing_walked())
                })
                .unwrap(),
            );
        }
        entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        barrier.wait();
        for reply in replies {
            reply.await.unwrap().unwrap();
        }
    }

    /// Helper: a one-shard set over `dir` with a disk-backed vindex.
    pub(super) async fn open_one(dir: &std::path::Path) -> ShardSet {
        ShardSet::open_mode_with_workers(dir, 1, false, skeg_vector::QuantKind::Int8, 1).unwrap()
    }

    pub(super) fn filt(s: &str) -> Option<Filter> {
        Some(crate::payload::parse_filter(s).unwrap())
    }

    /// Plain KV must behave the same as before the uncached read path existed:
    /// a normal get still caches, a delete still hides the key, and neither is
    /// confused by a scan having read the same key.
    #[tokio::test]
    async fn kv_semantics_are_unchanged_by_the_uncached_read_path() {
        let dir = TempDir::new().unwrap();
        let shards = open_one(dir.path()).await;
        shards.set(b"a", b"1", Durability::Kernel).await.unwrap();
        shards.set(b"b", b"2", Durability::Kernel).await.unwrap();
        assert_eq!(
            shards.get(b"a").await.unwrap().as_deref(),
            Some(b"1".as_slice())
        );
        shards.set(b"a", b"3", Durability::Kernel).await.unwrap();
        assert_eq!(
            shards.get(b"a").await.unwrap().as_deref(),
            Some(b"3".as_slice()),
            "an overwrite must be visible through the cache"
        );
        assert!(shards.del(b"a", Durability::Kernel).await.unwrap());
        assert_eq!(
            shards.get(b"a").await.unwrap(),
            None,
            "a deleted key must stay deleted"
        );
        assert_eq!(
            shards.get(b"b").await.unwrap().as_deref(),
            Some(b"2".as_slice())
        );
        assert_eq!(shards.get(b"missing").await.unwrap(), None);
    }

    #[test]
    fn test_shard_routing_deterministic() {
        for n in [1usize, 2, 4, 7, 16] {
            for key in [b"alpha".as_slice(), b"beta", b"", b"\x00\xFF\x01"] {
                let a = shard_for(key, n);
                let b = shard_for(key, n);
                assert_eq!(a, b, "same key must route to same shard");
                assert!(a < n, "shard index in range");
            }
        }
    }

    #[test]
    fn test_shard_routing_distribution() {
        let n = 4usize;
        let mut counts = vec![0usize; n];
        let total = 1_000_000usize;
        for i in 0..total {
            let key = format!("key_{i}");
            counts[shard_for(key.as_bytes(), n)] += 1;
        }
        let expected = total / n;
        for (s, &c) in counts.iter().enumerate() {
            let lo = expected * 9 / 10;
            let hi = expected * 11 / 10;
            assert!(
                c >= lo && c <= hi,
                "shard {s} got {c}, expected ~{expected} (±10%)"
            );
        }
    }

    /// A blob key names one COPY of one row of one incarnation of one name.
    /// Two of those differing must give two different keys, or a blob is
    /// served for a row that never wrote it.
    #[test]
    fn payload_key_is_injective_across_generations() {
        let g1 = IndexGeneration::new(0x1111_2222_3333_4444_5555_6666_7777_8888);
        let g2 = IndexGeneration::new(0x1111_2222_3333_4444_5555_6666_7777_8889);
        let keys = [
            ("generation", payload_blob_key(0, g1, "n", 7, 3)),
            ("other generation", payload_blob_key(0, g2, "n", 7, 3)),
            (
                "legacy generation",
                payload_blob_key(0, IndexGeneration::LEGACY, "n", 7, 3),
            ),
            ("row version", payload_blob_key(0, g1, "n", 7, 4)),
            ("id", payload_blob_key(0, g1, "n", 8, 3)),
            ("name", payload_blob_key(0, g1, "nn", 7, 3)),
            // The name is variable-length and everything after it is not, so
            // the two halves of a longer name must not be readable as a
            // shorter name plus a different id.
            ("name prefix", payload_blob_key(0, g1, "n\u{0}", 7, 3)),
            ("tenant", payload_blob_key(1, g1, "n", 7, 3)),
            ("pre-generation key", payload_key(0, "n", 7)),
        ];
        for (i, (what, a)) in keys.iter().enumerate() {
            for (other, b) in keys.iter().skip(i + 1) {
                assert_ne!(a, b, "{what} and {other} share a blob key");
            }
        }
    }

    /// A store written before the generation key existed keeps its blobs where
    /// it left them. The index reads as the legacy generation, and the legacy
    /// generation reads the legacy key.
    ///
    /// Not a red test: it is the compatibility half of the same commit, and it
    /// has to be green before AND after.
    #[tokio::test]
    async fn legacy_blobs_stay_readable_after_the_generation_key_lands() {
        let dir = TempDir::new().unwrap();
        {
            let shards = ShardSet::open(dir.path(), 1).unwrap();
            shards.vindex_create("lg", 64, 1, 1).await.unwrap();
            shards.vset("lg", 1, tvec(1), 0, None, None).await.unwrap();
            shards.shutdown().await.unwrap();
        }
        // The blob exactly where the previous version would have put it -
        // written past the KV path, which refuses that namespace.
        {
            let vlog = VLog::open(&dir.path().join("shard-0")).await.unwrap();
            vlog.set(&payload_key(0, "lg", 1), b"colour=red", Durability::Relaxed)
                .await
                .unwrap();
            vlog.flush().await.unwrap();
        }
        // Downgrade the catalogue to what the previous version wrote: same
        // entry, no generation. The index now predates generations.
        let sdir = dir.path().join("shard-0");
        let entry = read_registry(&sdir).unwrap().remove(0);
        let mut buf = b"SVI2".to_vec();
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(entry.name.len() as u16).to_le_bytes());
        buf.extend_from_slice(entry.name.as_bytes());
        buf.extend_from_slice(&(entry.dim as u32).to_le_bytes());
        buf.push(entry.kind.unwrap_or(1));
        fs::write(sdir.join(VINDEX_REGISTRY), &buf).unwrap();

        // A writable open refuses such a store; it is read read-only.
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            1,
            true,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            0,
        )
        .unwrap();
        let hits = shards
            .vsearch("lg", tvec(1), 8, 0, 0, true, None)
            .await
            .unwrap();
        let hit = hits.iter().find(|h| h.0 == 1).expect("the row is there");
        assert_eq!(
            hit.2.as_deref(),
            Some(&b"colour=red"[..]),
            "a legacy index stopped finding the blobs it already had"
        );
    }

    /// A flat vindex lives in the catalogue (so `SKEG.VINDEX.INFO` can see
    /// it) but must never reach the ON-DISK registry: `persist_registry`
    /// skips any entry whose `identity.disk` is false, which is the whole
    /// reason a flat vindex does not survive a restart. This is the
    /// Rust-internal path (`ShardSet::vindex_create` with `backend=0`
    /// directly) - the wire refuses flat outright now, but that refusal
    /// would say nothing about THIS invariant if the registry filter ever
    /// broke.
    #[tokio::test]
    async fn a_flat_vindex_never_reaches_the_on_disk_registry() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("flatty", 8, 0, 0).await.unwrap();
        // A disk create is what actually triggers a registry write; it also
        // rewrites the WHOLE catalogue, so if the filter above ever slipped,
        // "flatty" would appear here alongside it.
        shards.vindex_create("disky", 8, 1, 1).await.unwrap();
        let sdir = dir.path().join("shard-0");
        let names: Vec<String> = read_registry(&sdir)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(
            names,
            vec!["disky".to_string()],
            "the on-disk registry must never name a flat vindex"
        );
    }

    #[tokio::test]
    async fn corrupt_framed_vindex_wal_refuses_shard_open() {
        let dir = TempDir::new().unwrap();
        let base = dir.path().to_owned();
        {
            let shards = ShardSet::open(&base, 1).unwrap();
            shards.vindex_create("idx", 4, 1, 1).await.unwrap();
            shards
                .vset("idx", 7, vec![1.0; 4], 0, None, None)
                .await
                .unwrap();
        }
        let wal_path = base.join("shard-0/vindex-idx/delta.log");
        let mut wal = fs::read(&wal_path).unwrap();
        assert!(wal.starts_with(b"SKWL\x03"));
        *wal.last_mut().unwrap() ^= 0x01;
        fs::write(wal_path, wal).unwrap();

        assert!(
            ShardSet::open(&base, 1).is_err(),
            "a corrupt registered VINDEX must refuse startup"
        );
    }

    /// A tenant-scoped key, exactly as `resp3_handler::scope_key` builds it:
    /// the tenant's 16 bytes in little-endian order, then the raw key.
    pub(super) fn scoped(tenant: u128, key: &str) -> Vec<u8> {
        let mut k = tenant.to_le_bytes().to_vec();
        k.extend_from_slice(key.as_bytes());
        k
    }

    #[tokio::test]
    async fn erase_tenant_removes_only_that_tenants_keys() {
        const VICTIM: u128 = 1;
        const NEIGHBOUR: u128 = 2;
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();

        // Both tenants' keys hash across all four shards, and they collide on
        // the unscoped part: erasing one must not touch the other.
        for i in 0u32..30 {
            let k = format!("k{i}");
            for t in [VICTIM, NEIGHBOUR] {
                shards
                    .set_scoped(&scoped(t, &k), b"v", Durability::Kernel, t, None)
                    .await
                    .unwrap();
            }
        }

        let (vindexes, keys) = shards
            .erase_tenant(VICTIM, Durability::Kernel)
            .await
            .unwrap();
        assert_eq!(keys, 30, "every key of the victim tenant deleted");
        assert_eq!(vindexes, 0, "no vindexes existed to drop");

        for i in 0u32..30 {
            let k = format!("k{i}");
            assert_eq!(
                shards.get(&scoped(VICTIM, &k)).await.unwrap(),
                None,
                "victim key {k} survived the erasure"
            );
            assert_eq!(
                shards.get(&scoped(NEIGHBOUR, &k)).await.unwrap().as_deref(),
                Some(b"v".as_slice()),
                "neighbour key {k} was collateral damage"
            );
        }

        // Erasure is idempotent: nothing left to find the second time.
        let (_, keys) = shards
            .erase_tenant(VICTIM, Durability::Kernel)
            .await
            .unwrap();
        assert_eq!(keys, 0, "second erase is a no-op");
    }

    #[tokio::test]
    async fn erase_prefix_removes_one_subject_and_spares_the_others() {
        const TENANT: u128 = 5;
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();

        // Two subjects under the same tenant, keys namespaced `subject/i`.
        let key = |subject: &str, i: u32| {
            let mut k = TENANT.to_le_bytes().to_vec();
            k.extend_from_slice(format!("{subject}/{i}").as_bytes());
            k
        };
        for i in 0u32..25 {
            for subj in ["alice", "bob"] {
                shards
                    .set_scoped(&key(subj, i), b"v", Durability::Kernel, TENANT, None)
                    .await
                    .unwrap();
            }
        }

        let erased = shards
            .erase_prefix(TENANT, b"alice/", Durability::Kernel)
            .await
            .unwrap();
        assert_eq!(erased, 25, "every key of the named subject deleted");

        for i in 0u32..25 {
            assert_eq!(
                shards.get(&key("alice", i)).await.unwrap(),
                None,
                "alice key {i} survived"
            );
            assert_eq!(
                shards.get(&key("bob", i)).await.unwrap().as_deref(),
                Some(b"v".as_slice()),
                "bob key {i} was collateral damage"
            );
        }
    }

    #[tokio::test]
    async fn reclaim_makes_erased_values_unrecoverable_on_disk() {
        const TENANT: u128 = 9;
        let needle = b"pii-value-to-erase";
        // The TempDir must outlive the scan below: binding it to `_tmp` keeps
        // the directory alive. Taking `.path()` off a temporary would drop it
        // here and leave the recreated directory orphaned on disk.
        let _tmp = TempDir::new().unwrap();
        let base = _tmp.path().to_owned();

        {
            let shards = ShardSet::open(&base, 2).unwrap();
            let mut k = TENANT.to_le_bytes().to_vec();
            k.extend_from_slice(b"subject/doc");
            shards
                .set_scoped(&k, needle, Durability::Kernel, TENANT, None)
                .await
                .unwrap();
            // Filler so the secret's segment seals behind a rotation.
            for i in 0u32..50 {
                let mut fk = TENANT.to_le_bytes().to_vec();
                fk.extend_from_slice(format!("filler/{i}").as_bytes());
                shards
                    .set_scoped(&fk, b"x", Durability::Kernel, TENANT, None)
                    .await
                    .unwrap();
            }
            shards
                .erase_prefix(TENANT, b"subject/", Durability::Kernel)
                .await
                .unwrap();
            let freed = shards.reclaim().await.unwrap();
            assert!(freed > 0, "reclaim freed bytes");
            // Dropping ShardSet joins the worker threads and closes the files.
        }

        // Scan every segment file: the erased value must be gone from disk.
        let mut raw = Vec::new();
        for e in walk_seg_files(&base) {
            raw.extend(std::fs::read(&e).unwrap());
        }
        assert!(
            !raw.windows(needle.len()).any(|w| w == needle),
            "erased value must not survive reclaim on disk"
        );
    }

    /// Every `.seg` file under `root`, recursively (shards live in subdirs).
    fn walk_seg_files(root: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_owned()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|e| e == "seg") {
                    out.push(p);
                }
            }
        }
        out
    }

    #[tokio::test]
    async fn erase_tenant_refuses_the_anonymous_tenant() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards
            .set(b"plain", b"v", Durability::Kernel)
            .await
            .unwrap();

        // Tenant 0's keys are unscoped, so a prefix sweep cannot tell them from
        // anyone else's: erasing it would be a whole-store wipe. It must refuse.
        assert!(
            shards.erase_tenant(0, Durability::Kernel).await.is_err(),
            "erasing tenant 0 must be refused"
        );
        assert_eq!(
            shards.get(b"plain").await.unwrap().as_deref(),
            Some(b"v".as_slice()),
            "the refused erase must not have deleted anything"
        );
    }

    /// 40 keys written as one batch per shard - which is what a caller must
    /// do, since a spanning batch is refused. What is being pinned: every
    /// member of every batch is durable across a reopen.
    ///
    /// The refusal itself, and that a refused batch writes nothing on either
    /// shard, live in `tests/mset_cross_shard.rs`.
    #[tokio::test]
    async fn mset_per_shard_writes_every_key_and_survives_reopen() {
        let dir = TempDir::new().unwrap();
        let owned: Vec<(Vec<u8>, Vec<u8>)> = (0u32..40)
            .map(|i| (format!("mk{i}").into_bytes(), format!("v{i}").into_bytes()))
            .collect();
        {
            let shards = ShardSet::open(dir.path(), 4).unwrap();
            let spanning: Vec<(&[u8], &[u8])> = owned
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            assert!(
                matches!(
                    shards.mset(&spanning, Durability::Kernel).await,
                    Err(ShardError::Admission(
                        crate::admission::AdmissionError::CrossSlot
                    ))
                ),
                "40 keys over 4 shards span them: the batch is refused whole"
            );
            for shard in 0..4 {
                let pairs: Vec<(&[u8], &[u8])> = owned
                    .iter()
                    .filter(|(k, _)| shard_for(k, 4) == shard)
                    .map(|(k, v)| (k.as_slice(), v.as_slice()))
                    .collect();
                shards.mset(&pairs, Durability::Kernel).await.unwrap();
            }
            for (k, v) in &owned {
                assert_eq!(shards.get(k).await.unwrap().as_deref(), Some(v.as_slice()));
            }
            // Dropping ShardSet joins the worker threads (files closed).
        }
        // Each shard's batch is durable: every key survives a reopen.
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        for (k, v) in &owned {
            assert_eq!(
                shards.get(k).await.unwrap().as_deref(),
                Some(v.as_slice()),
                "key survived reopen"
            );
        }
    }

    #[tokio::test]
    async fn test_cross_shard_set_get() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();

        // Keys deliberately spread across shards.
        for i in 0u32..50 {
            let key = format!("ck{i}");
            shards
                .set(
                    key.as_bytes(),
                    format!("v{i}").as_bytes(),
                    Durability::Kernel,
                )
                .await
                .unwrap();
        }
        for i in 0u32..50 {
            let key = format!("ck{i}");
            let got = shards.get(key.as_bytes()).await.unwrap();
            assert_eq!(got.as_deref(), Some(format!("v{i}").as_bytes()));
        }
    }

    #[tokio::test]
    async fn test_shard_isolation() {
        let dir = TempDir::new().unwrap();
        let base = dir.path().to_owned();
        {
            let shards = ShardSet::open(&base, 2).unwrap();
            for i in 0u32..40 {
                let key = format!("iso{i}");
                shards
                    .set(key.as_bytes(), b"x", Durability::Kernel)
                    .await
                    .unwrap();
            }
            // Dropping ShardSet joins all worker threads (files closed).
        }

        // Re-open each shard's VLog directly: a key must live only in the
        // shard that `shard_for` selects, never the other.
        let s0 = VLog::open(&base.join("shard-0")).await.unwrap();
        let s1 = VLog::open(&base.join("shard-1")).await.unwrap();
        for i in 0u32..40 {
            let key = format!("iso{i}");
            let in0 = s0.get(key.as_bytes()).await.unwrap().is_some();
            let in1 = s1.get(key.as_bytes()).await.unwrap().is_some();
            let expect = shard_for(key.as_bytes(), 2);
            assert_eq!(in0, expect == 0, "key {key} shard-0 membership");
            assert_eq!(in1, expect == 1, "key {key} shard-1 membership");
            assert!(in0 ^ in1, "key {key} must live in exactly one shard");
        }
    }

    #[tokio::test]
    async fn test_shardset_tenant_isolated_accounting() {
        // Two tenants writing through the ShardSet have separate cache
        // accounting; neither charges the anonymous tenant 0.
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        shards
            .tenant(7)
            .set(b"ak", b"v", Durability::Kernel)
            .await
            .unwrap();
        shards
            .tenant(9)
            .set(b"bk", b"vv", Durability::Kernel)
            .await
            .unwrap();
        assert!(
            shards.tenant_cache_bytes(7).await.unwrap() > 0,
            "tenant 7 charged"
        );
        assert!(
            shards.tenant_cache_bytes(9).await.unwrap() > 0,
            "tenant 9 charged"
        );
        assert_eq!(
            shards.tenant_cache_bytes(0).await.unwrap(),
            0,
            "anon tenant uncharged"
        );
        assert_eq!(
            shards.tenant(7).get(b"ak").await.unwrap().as_deref(),
            Some(b"v".as_slice())
        );
    }

    #[tokio::test]
    async fn test_shardset_bare_set_is_tenant_zero() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.set(b"k", b"v", Durability::Kernel).await.unwrap();
        assert!(
            shards.tenant_cache_bytes(0).await.unwrap() > 0,
            "bare set charges tenant 0"
        );
        assert_eq!(shards.tenant_cache_bytes(7).await.unwrap(), 0);
    }

    // ── The vector quota has to survive a restart ────────────────────────
    //
    // `TenantVectorQuota` is process state: `ShardSet::open` builds it empty
    // and nothing puts back what the shards already hold. So a tenant sitting
    // at its limit gets its entire budget back by restarting the server - the
    // limit is not a limit, it is a limit per uptime - and the same restart
    // can also count a tenant's rows twice, because a routed index keeps a
    // second physical copy of a logical row on the boundary shard.
    //
    // These pin what the count must be immediately after an open, before a
    // single write is admitted. They are written against the SCOPED name the
    // RESP3 layer builds (`scope_key`), because that is the only place a
    // stored index records which tenant reaches it.

    /// Dimension of the quota fixtures. Sixteen so a per-row fingerprint has
    /// room to make every row its own nearest neighbour, which is what lets
    /// the balanced k-means split the two clusters cleanly.
    pub(super) const QUOTA_DIM: usize = 16;

    /// A row in one of two orthogonal clusters, unique within its cluster.
    /// The dominant component carries the cluster (so a reshard splits them
    /// across two shards); the rest is a discrete +/- 0.5 fingerprint.
    fn quota_vec(id: u64, cluster: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; QUOTA_DIM];
        v[cluster] = 1.0;
        let mut s = (id << 1) | 1;
        for slot in v.iter_mut().skip(2) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *slot = if s % 2 == 0 { 0.5 } else { -0.5 };
        }
        v
    }

    /// The cluster a row belongs to, so a fixture can spread ids over both.
    pub(super) fn quota_row(id: u64) -> Vec<f32> {
        quota_vec(id, (id % 2) as usize)
    }

    #[tokio::test]
    async fn test_quota_overwrite_same_id_counts_once() {
        const T: u128 = 11;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "ov");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for _ in 0..4 {
                shards
                    .vset(&name, 1, quota_row(1), T, Some(2), None)
                    .await
                    .unwrap();
            }
            assert_eq!(shards.tenant_vector_count(T), 1, "an overwrite is free");
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            1,
            "four writes to one id are one logical row, before and after a restart"
        );
    }

    /// A tenant is charged for its OWN indexes only. The rebuild reads the
    /// scoped registry key, which is what decides who can reach the index in
    /// the first place; an index in the unscoped namespace must not land on
    /// the tenant whose id another name happens to spell.
    #[tokio::test]
    async fn test_quota_rebuild_charges_each_index_to_its_own_tenant() {
        const A: u128 = 0x2a;
        const B: u128 = 0x2b;
        let dir = TempDir::new().unwrap();
        let a = scope_key(A, "own");
        let b = scope_key(B, "own");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&a, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            shards
                .vindex_create_scoped(&b, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            shards
                .vindex_create("plain", QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..5 {
                shards
                    .vset(&a, id, quota_row(id), A, Some(50), None)
                    .await
                    .unwrap();
            }
            for id in 0..2 {
                shards
                    .vset(&b, id, quota_row(id), B, Some(50), None)
                    .await
                    .unwrap();
            }
            for id in 0..9 {
                shards
                    .vset("plain", id, quota_row(id), 0, Some(50), None)
                    .await
                    .unwrap();
            }
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(shards.tenant_vector_count(A), 5, "tenant A's own rows");
        assert_eq!(shards.tenant_vector_count(B), 2, "tenant B's own rows");
        assert_eq!(
            shards.tenant_vector_count(0),
            9,
            "the unscoped namespace keeps its own rows and takes nobody else's"
        );
    }

    #[tokio::test]
    async fn test_quota_survives_restart_after_move() {
        const T: u128 = 13;
        const N: u64 = 60;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "mv");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..N {
                shards
                    .vset(&name, id, quota_row(id), T, Some(N), None)
                    .await
                    .unwrap();
            }
            let moved = shards.reshard(&name, 0.25, 10, T).await.expect("reshard");
            assert!(moved > 0, "fixture: the reshard has to move something");
            assert_eq!(
                shards.tenant_vector_count(T),
                N,
                "a move changes no cardinality"
            );
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            N,
            "a moved row is one row after a restart too"
        );
    }

    #[tokio::test]
    async fn test_quota_survives_restart_with_replica() {
        const T: u128 = 17;
        const N: u64 = 60;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "rp");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..N {
                shards
                    .vset(&name, id, quota_row(id), T, Some(N), None)
                    .await
                    .unwrap();
            }
            shards.reshard(&name, 0.25, 10, T).await.expect("reshard");
            let replicated = shards.overlap(&name, 4.0, T).await.expect("overlap");
            assert!(replicated > 0, "fixture: the overlap has to replicate");
            let physical: u64 = shards
                .vindex_list()
                .await
                .unwrap()
                .iter()
                .find(|r| r.name == name)
                .map(|r| r.n_vectors)
                .unwrap();
            assert!(
                physical > N,
                "fixture: replicas mean more physical rows than logical ones \
                 ({physical} vs {N})"
            );
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            N,
            "a replica is a second copy of one logical row, not a second row"
        );
    }

    #[tokio::test]
    async fn test_quota_drop_index_credits_then_restart() {
        const T: u128 = 23;
        let dir = TempDir::new().unwrap();
        let keep = scope_key(T, "keep");
        let go = scope_key(T, "go");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            for n in [&keep, &go] {
                shards
                    .vindex_create_scoped(n, QUOTA_DIM as u32, 1, 1)
                    .await
                    .unwrap();
            }
            for id in 0..3 {
                shards
                    .vset(&keep, id, quota_row(id), T, Some(50), None)
                    .await
                    .unwrap();
            }
            for id in 0..2 {
                shards
                    .vset(&go, id, quota_row(id), T, Some(50), None)
                    .await
                    .unwrap();
            }
            assert_eq!(shards.tenant_vector_count(T), 5);
            shards.vindex_drop(&go, T).await.unwrap();
            assert_eq!(shards.tenant_vector_count(T), 3, "the drop credits");
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            3,
            "a dropped index is not counted again at the next open"
        );
    }

    /// A vindex directory the catalogue no longer names is an orphan: a drop
    /// whose registry commit landed and whose directory removal did not.
    /// Recovery does not serve it, so the rebuild must not count it either -
    /// otherwise a tenant pays for rows nothing can read.
    #[tokio::test]
    async fn test_quota_orphan_records_not_double_counted() {
        const T: u128 = 29;
        let dir = TempDir::new().unwrap();
        let live = scope_key(T, "live");
        let orphan = scope_key(T, "orph");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            for n in [&live, &orphan] {
                shards
                    .vindex_create_scoped(n, QUOTA_DIM as u32, 1, 1)
                    .await
                    .unwrap();
            }
            for id in 0..4 {
                shards
                    .vset(&live, id, quota_row(id), T, Some(50), None)
                    .await
                    .unwrap();
            }
            for id in 0..6 {
                shards
                    .vset(&orphan, id, quota_row(id), T, Some(50), None)
                    .await
                    .unwrap();
            }
            shards.vindex_consolidate(&orphan).await.unwrap();
        }
        // The state a drop leaves when the registry commit lands and the
        // directory removal does not: entry gone, files still there.
        for shard in 0..2 {
            let sdir = dir.path().join(format!("shard-{shard}"));
            persist_registry_removing(&sdir, &RwLock::new(IdentityCatalogue::new()), Some(&orphan))
                .unwrap();
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            4,
            "an orphan directory the catalogue does not name is not the tenant's"
        );
    }

    /// The reopen guard for the drop above: whatever the drop credited, the
    /// next open counts what is on disk. Kept alongside
    /// `test_quota_drop_of_a_replicated_index_credits_only_what_it_charged`,
    /// which pins the credit itself - one of them would go green if the
    /// rebuild were removed and the other if the credit were, so both are
    /// needed to say the pair is right.
    #[tokio::test]
    async fn test_quota_drop_of_a_replicated_index_is_repaired_by_the_next_open() {
        const T: u128 = 37;
        const N: u64 = 60;
        let dir = TempDir::new().unwrap();
        let keep = scope_key(T, "keep");
        let rep = scope_key(T, "rep");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            for n in [&keep, &rep] {
                shards
                    .vindex_create_scoped(n, QUOTA_DIM as u32, 1, 1)
                    .await
                    .unwrap();
            }
            for id in 0..10 {
                shards
                    .vset(&keep, id, quota_row(id), T, Some(500), None)
                    .await
                    .unwrap();
            }
            for id in 0..N {
                shards
                    .vset(&rep, id, quota_row(id), T, Some(500), None)
                    .await
                    .unwrap();
            }
            shards.reshard(&rep, 0.25, 10, T).await.expect("reshard");
            let replicated = shards.overlap(&rep, 4.0, T).await.expect("overlap");
            assert!(replicated > 0, "fixture: the overlap has to replicate");
            shards.vindex_drop(&rep, T).await.unwrap();
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            10,
            "the open counts what is on disk, whatever the drop credited"
        );
    }

    /// A committed vindex that will not open is dropped as an ORPHAN: the
    /// registry entry goes, the files stay, and the quota is deliberately
    /// left alone because only the open index knew how many rows it held.
    /// The source says the count "stays high until it is rebuilt from the
    /// data"; this is that rebuild.
    #[tokio::test]
    async fn test_quota_orphan_drop_leaves_the_count_high_until_the_next_open() {
        const T: u128 = 41;
        let dir = TempDir::new().unwrap();
        let keep = scope_key(T, "keep");
        let gone = scope_key(T, "gone");
        let blocked: Vec<std::path::PathBuf> = (0..2)
            .map(|s| {
                dir.path()
                    .join(format!("shard-{s}"))
                    .join(format!("vindex-{gone}"))
            })
            .collect();
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            for n in [&keep, &gone] {
                shards
                    .vindex_create_scoped(n, QUOTA_DIM as u32, 1, 1)
                    .await
                    .unwrap();
            }
            for id in 0..4 {
                shards
                    .vset(&keep, id, quota_row(id), T, Some(500), None)
                    .await
                    .unwrap();
            }
            for id in 0..6 {
                shards
                    .vset(&gone, id, quota_row(id), T, Some(500), None)
                    .await
                    .unwrap();
            }
            assert_eq!(shards.tenant_vector_count(T), 10);
            // Out of the resident map, then out of reach: the drop has to
            // decide from the catalogue and find an index it cannot reopen.
            for shard in 0..2 {
                shards
                    .call(shard, ShardReq::Evict { name: gone.clone() })
                    .await
                    .unwrap();
            }
            // Each directory moved out of the store, a file in its place: no
            // user can reopen it.
            let aside = TempDir::new_in(dir.path().parent().unwrap()).unwrap();
            for (i, p) in blocked.iter().enumerate() {
                std::fs::rename(p, aside.path().join(i.to_string())).unwrap();
                std::fs::write(p, b"").unwrap();
            }
            shards.vindex_drop(&gone, T).await.unwrap();
            assert_eq!(
                shards.tenant_vector_count(T),
                10,
                "an orphan drop cannot credit what it never opened"
            );
            for (i, p) in blocked.iter().enumerate() {
                std::fs::remove_file(p).unwrap();
                std::fs::rename(aside.path().join(i.to_string()), p).unwrap();
            }
        }

        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(
            shards.tenant_vector_count(T),
            4,
            "and the next open is where the tenant gets those slots back"
        );
    }

    /// A corrupt semantic-router sidecar must not be a `warn!` and a skip: the
    /// index would come back UNROUTED, point ops would fall through to hash
    /// placement on a store whose rows have been physically re-partitioned,
    /// and the quota rebuild would count each shard's rows instead of
    /// deduplicating them - 119 against 60 logical rows on this fixture, after
    /// which the tenant is refused at half its limit.
    ///
    /// Nothing about that state is serviceable, and the only signal would be
    /// one warning line. Same stance as the registry that will not round-trip:
    /// an open that cannot know how the store is routed refuses, and names the
    /// file. A sidecar that is ABSENT is a different thing entirely - an index
    /// that was never resharded has none - and still opens.
    #[tokio::test]
    async fn test_a_corrupt_router_sidecar_fails_the_open() {
        const T: u128 = 61;
        const N: u64 = 60;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "cr");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..N {
                shards
                    .vset(&name, id, quota_row(id), T, Some(500), None)
                    .await
                    .unwrap();
            }
            shards.reshard(&name, 0.25, 10, T).await.expect("reshard");
            let replicated = shards.overlap(&name, 4.0, T).await.expect("overlap");
            assert!(replicated > 0, "fixture: the overlap has to replicate");
        }
        // A clean reopen agrees with the writes.
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            assert_eq!(shards.tenant_vector_count(T), N);
        }

        let sidecar = crate::router::router_path(dir.path(), &name);
        assert!(sidecar.exists(), "fixture: the reshard wrote a sidecar");
        std::fs::write(&sidecar, b"not a router").unwrap();
        let err = ShardSet::open(dir.path(), 2)
            .err()
            .expect("an open that cannot know how the store is routed must refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("router-") && msg.contains(&name),
            "the error must name the file: {msg}"
        );
    }

    /// The control for the refusal above: an index with NO sidecar is the
    /// normal state of one that was never resharded, and it opens.
    #[tokio::test]
    async fn test_a_vindex_without_a_router_sidecar_opens() {
        const T: u128 = 67;
        let dir = TempDir::new().unwrap();
        let name = scope_key(T, "ns");
        {
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped(&name, QUOTA_DIM as u32, 1, 1)
                .await
                .unwrap();
            for id in 0..5 {
                shards
                    .vset(&name, id, quota_row(id), T, Some(50), None)
                    .await
                    .unwrap();
            }
        }
        assert!(
            !crate::router::router_path(dir.path(), &name).exists(),
            "fixture: nothing resharded it, so there is no sidecar"
        );
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        assert_eq!(shards.tenant_vector_count(T), 5);
    }

    #[test]
    fn test_scope_key_roundtrip() {
        // Tenant 0 is the unscoped namespace (byte-identical to pre-tenancy).
        assert_eq!(scope_key(0, "idx"), "idx");
        assert_eq!(unscope_key("idx"), (0, "idx".to_owned()));
        // A non-zero tenant round-trips through the `<32 hex>::<index>` form.
        for t in [1u128, 42, 0x0123_4567_89ab_cdef, u128::MAX] {
            let key = scope_key(t, "myindex");
            assert!(key.contains("::"));
            assert_eq!(unscope_key(&key), (t, "myindex".to_owned()));
        }
    }

    /// A source whose headroom the test dictates.
    #[derive(Debug)]
    struct FixedHeadroom(u64);

    impl crate::memory::MemorySource for FixedHeadroom {
        fn headroom(&self) -> crate::memory::Headroom {
            crate::memory::Headroom::Known(self.0)
        }
    }

    fn shards_with_budget(dir: &std::path::Path, n: usize, headroom: u64) -> ShardSet {
        // Reserve 0: the test is about the budget being reached, not about the
        // margin held back, and a default reserve larger than the budget would
        // refuse the very first write for a different reason.
        let gov =
            crate::memory::MemoryGovernor::new(Arc::new(FixedHeadroom(headroom)), None, Some(0))
                .expect("a governor over a fixed headroom");
        ShardSet::open_full_with_memory(
            dir,
            n,
            false,
            QuantKind::TurboQuant { bits: 2 },
            0,
            false,
            false,
            Arc::new(gov),
        )
        .expect("a store")
    }

    /// The governor is built, tested, and asked by nobody: the write path never
    /// consults it. Measured in a 256 MiB container - 90,200 rows acknowledged,
    /// then `OOMKilled`, exit 137, not one write refused.
    ///
    /// A store whose whole budget is smaller than the vectors it is being sent
    /// must refuse, and say so, rather than accept until the kernel intervenes.
    #[tokio::test]
    async fn a_write_is_refused_once_the_memory_budget_is_gone() {
        let dir = TempDir::new().unwrap();
        // 4 MiB of headroom against 1 KiB rows: the budget is reached in a
        // few thousand rows, long before any test timeout. Room for both
        // shards making the index at once, each with its write buffer.
        let shards = shards_with_budget(dir.path(), 2, 4 * 1024 * 1024);
        shards.vindex_create("m", 256, 4, 1).await.unwrap();

        let mut accepted = 0u64;
        let mut refusal = None;
        for id in 0..20_000u64 {
            match shards.vset("m", id, vec![0.5f32; 256], 0, None, None).await {
                Ok(()) => accepted += 1,
                Err(e) => {
                    refusal = Some(e);
                    break;
                }
            }
        }
        let err = refusal.unwrap_or_else(|| {
            panic!("{accepted} rows went in under a 4 MiB budget and none was refused")
        });
        let msg = format!("{err}");
        assert!(
            msg.contains("memory"),
            "the refusal must name the budget, got: {msg}"
        );
        assert!(
            accepted > 0,
            "the budget refused the very first row: the test measures nothing"
        );
    }

    /// A flat index is the case admission most needs to cover, not the one it
    /// can skip: it holds every vector in RAM and nothing ever flushes it, so
    /// it only grows. Reporting it as costing nothing exempted the one backend
    /// that can never give anything back.
    #[tokio::test]
    async fn a_flat_index_is_admitted_against_the_budget_too() {
        let dir = TempDir::new().unwrap();
        let shards = shards_with_budget(dir.path(), 2, 8 * 1024 * 1024);
        // backend 0 = flat, entirely resident.
        shards.vindex_create("f", 256, 0, 0).await.unwrap();

        let mut accepted = 0u64;
        let mut refusal = None;
        for id in 0..20_000u64 {
            match shards.vset("f", id, vec![0.5f32; 256], 0, None, None).await {
                Ok(()) => accepted += 1,
                Err(e) => {
                    refusal = Some(e);
                    break;
                }
            }
        }
        assert!(
            refusal.is_some(),
            "{accepted} rows went into a flat index under the budget and none \
             was refused"
        );
        // Not just "refused": refused after holding a useful amount. The first
        // version of this test asserted only that something was refused, and
        // passed while admitting ONE row per shard - the flat index reported
        // no cost, so every insert asked for a whole chunk.
        assert!(
            accepted > 1_000,
            "only {accepted} rows fit in an 8 MiB budget: admission is not \
             tracking what the index actually holds"
        );
    }

    /// CHECK answered `Problems(vec![])` - "nothing wrong" - for any index it
    /// did not find in the resident map. An fsck that reports clean about a
    /// thing it never opened is the false green the command exists to prevent.
    #[tokio::test]
    async fn check_does_not_report_clean_on_an_index_it_never_opened() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("cold", 4, 1, 1).await.unwrap();
        for id in 1u64..=20 {
            shards
                .vset("cold", id, vec![id as f32, 0.0, 0.0, 0.0], 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate("cold").await.unwrap();
        assert!(
            shards.check("cold").await.unwrap().is_empty(),
            "fixture: clean while resident"
        );

        let ctl = shards.control_handle();
        assert!(ctl.evict(0, "cold").await.unwrap(), "fixture: was resident");

        let lines = shards.check("cold").await.unwrap();
        assert!(
            lines.iter().any(|l| l.contains("not resident")),
            "check reported clean on an index it never opened: {lines:?}"
        );
    }

    /// An integrity walk is O(rows + edges). It may hold the index read lock,
    /// but it must not occupy the shard runtime while it does so: unrelated KV
    /// and control traffic on that shard still has to make progress.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn check_does_not_block_the_shard_runtime() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };

        let dir = TempDir::new().unwrap();
        let shards = Arc::new(ShardSet::open(dir.path(), 1).unwrap());
        shards.vindex_create("check-gate", 4, 1, 1).await.unwrap();
        shards
            .set(b"still-live", b"yes", Durability::Kernel)
            .await
            .unwrap();

        arm_search_gate_at(SearchFailpoint::CheckHoldsTheIndexLock, "check-gate");
        let checking = {
            let shards = Arc::clone(&shards);
            tokio::spawn(async move { shards.check("check-gate").await })
        };
        wait_search_reached(SearchFailpoint::CheckHoldsTheIndexLock, "check-gate").await;

        let kv = tokio::time::timeout(Duration::from_secs(2), shards.get(b"still-live")).await;
        release_search_gate_at(SearchFailpoint::CheckHoldsTheIndexLock, "check-gate");
        let checked = checking.await.unwrap().unwrap();

        assert!(checked.is_empty(), "the fixture is healthy: {checked:?}");
        assert_eq!(
            kv.expect("KV answered while CHECK held the index lock")
                .unwrap()
                .as_deref(),
            Some(&b"yes"[..])
        );
    }

    /// Make the registry of `shard-N` unwritable, so any operation that must
    /// commit there fails while the other shards succeed. That is the fan-out
    /// partial failure. A directory where the registry's temporary file goes
    /// fails its creation for every user, root included.
    #[cfg(test)]
    pub(super) fn set_shard_writable(base: &std::path::Path, shard: usize, writable: bool) {
        let tmp = base
            .join(format!("shard-{shard}"))
            .join(format!("{VINDEX_REGISTRY}.tmp"));
        if writable {
            std::fs::remove_dir(&tmp).unwrap();
        } else {
            std::fs::create_dir(&tmp).unwrap();
        }
    }

    #[cfg(test)]
    pub(super) fn registry_dim(base: &std::path::Path, shard: usize, name: &str) -> Option<usize> {
        read_registry(&base.join(format!("shard-{shard}")))
            .unwrap()
            .into_iter()
            .find(|e| e.name == name)
            .map(|e| e.dim)
    }

    /// HEALTH answered "no such vindex" for an index that is committed on every
    /// shard and merely evicted from all of them - the exact false answer this
    /// command exists to refuse. It must say it could not assess it instead.
    #[tokio::test]
    async fn health_refuses_to_judge_an_index_it_could_not_read() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("cold", 4, 1, 1).await.unwrap();
        for id in 1u64..=20 {
            shards
                .vset("cold", id, vec![id as f32, 0.0, 0.0, 0.0], 0, None, None)
                .await
                .unwrap();
        }
        shards.vindex_consolidate("cold").await.unwrap();
        assert!(
            shards
                .health("cold")
                .await
                .unwrap()
                .iter()
                .any(|l| l == "state OK"),
            "fixture: healthy while resident"
        );

        let ctl = shards.control_handle();
        assert!(ctl.evict(0, "cold").await.unwrap(), "fixture: was resident");

        let lines = shards
            .health("cold")
            .await
            .expect("a committed index is not 'no such vindex'");
        assert!(
            !lines.iter().any(|l| l == "state OK"),
            "called an index OK on numbers it never read: {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.starts_with("not_assessed ")),
            "state must name what it could not read: {lines:?}"
        );
    }

    /// Scale-to-zero: a fleet of K disk-backed tenant indices, all resident,
    /// then evict the cold majority. Measures the RAM the eviction reclaims
    /// (`resident_bytes`, allocator-independent) and proves a cold tenant reloads
    /// with its data intact. This is the engine half of the BUSL overcommit story.
    #[tokio::test]
    async fn scale_to_zero_reclaims_fleet_ram() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        let k = 10usize; // tenants
        let m = 1000u64; // vectors each
        let dim = 128usize;
        let vec_for = |t: usize, id: u64| {
            let mut v = vec![0f32; dim];
            v[0] = id as f32;
            v[1 + (t % (dim - 1))] = 1.0; // a per-tenant component
            v
        };
        for t in 0..k {
            let name = format!("t{t}");
            // backend 1 = disk Vamana (evictable + lazily reopenable).
            shards.vindex_create(&name, dim as u32, 1, 1).await.unwrap();
            for id in 1..=m {
                shards
                    .vset(&name, id, vec_for(t, id), 0, None, None)
                    .await
                    .unwrap();
            }
            shards.vindex_consolidate(&name).await.unwrap();
        }

        let ctl = shards.control_handle();
        let resident = |ctl: ControlHandle| async move {
            ctl.open_indices()
                .await
                .unwrap()
                .iter()
                .map(|s| s.resident_bytes)
                .sum::<usize>()
        };

        let r_all = resident(ctl.clone()).await;
        // Scale-to-zero: keep 3 hot, evict the 7 cold tenants.
        for t in 3..k {
            assert!(ctl.evict(0, &format!("t{t}")).await.unwrap());
        }
        let r_hot = resident(ctl.clone()).await;
        let reclaimed = 100.0 * (r_all - r_hot) as f64 / r_all as f64;
        println!(
            "scale-to-zero: {k} tenants resident {r_all} B -> 3 hot {r_hot} B = {reclaimed:.0}% reclaimed"
        );
        assert!(r_hot < r_all, "eviction must reclaim resident RAM");
        assert!(
            reclaimed > 50.0,
            "evicting 7/10 idle tenants reclaims the majority"
        );

        // A cold (evicted) tenant reloads lazily on access, data intact.
        let q = vec_for(9, m); // closest to t9's id=m vector
        let hits = shards.vsearch("t9", q, 5, 0, 0, false, None).await.unwrap();
        assert!(
            !hits.is_empty(),
            "evicted tenant reopens and serves on next query"
        );
        assert!(
            ctl.open_indices()
                .await
                .unwrap()
                .iter()
                .any(|s| s.index == "t9"),
            "reopened tenant is resident again"
        );
    }

    /// A scoped key: 16-byte tenant prefix (LE) + raw, as the RESP3 handler
    /// builds them. The vLog derives the disk tenant from this prefix.
    fn scoped_key(tenant: u128, raw: &[u8]) -> Vec<u8> {
        let mut k = tenant.to_le_bytes().to_vec();
        k.extend_from_slice(raw);
        k
    }

    #[tokio::test]
    async fn test_disk_quota_global_per_tenant() {
        // max_disk_bytes is enforced GLOBALLY per tenant across shards,
        // not per shard. Each padded record here is 128 bytes; a 300-byte limit
        // admits exactly 2, regardless of how the 5 keys hash across the shards.
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();
        let lim = Some(300u64);
        let v = b"v";
        let mut ok = 0;
        let mut rejected = 0;
        for i in 0..5u8 {
            let k = scoped_key(7, &[b'a' + i]);
            match shards
                .tenant(7)
                .with_disk_limit(lim)
                .set(&k, v, Durability::Kernel)
                .await
            {
                Ok(()) => ok += 1,
                Err(_) => rejected += 1,
            }
        }
        assert_eq!(ok, 2, "global limit admits exactly 2 records across shards");
        assert_eq!(rejected, 3);
        assert!(shards.tenant_disk_bytes(7) <= 300);

        // A different tenant has its own independent global budget.
        let k9 = scoped_key(9, b"a");
        shards
            .tenant(9)
            .with_disk_limit(lim)
            .set(&k9, v, Durability::Kernel)
            .await
            .unwrap();
        assert!(shards.tenant_disk_bytes(9) > 0);
        assert!(
            shards.tenant_disk_bytes(7) <= 300,
            "tenant 9 did not affect 7"
        );
    }

    #[tokio::test]
    async fn test_vector_quota_counted_even_without_a_limit() {
        // Counted whether or not a ceiling exists. With "no limit means no
        // quota tracking", a ceiling set later would find the counter at
        // zero and give the tenant a second allowance on top of the rows it
        // already has, until a restart recounts the store. The counter is
        // cardinality; the limit is only what it is compared against.
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 4, 0, 0).await.unwrap();
        let v = vec![1.0f32, 0.0, 0.0, 0.0];
        for id in 0..50u64 {
            shards
                .vset("idx", id, v.clone(), 0, None, None)
                .await
                .unwrap();
        }
        assert_eq!(
            shards.tenant_vector_count(0),
            50,
            "rows written without a ceiling are still the tenant's rows"
        );
    }

    #[tokio::test]
    async fn test_mget_cross_shard() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();

        shards.set(b"a", b"va", Durability::Kernel).await.unwrap();
        shards.set(b"b", b"vb", Durability::Kernel).await.unwrap();
        shards.set(b"c", b"vc", Durability::Kernel).await.unwrap();

        let keys = [
            Bytes::from_static(b"a"),
            Bytes::from_static(b"missing"),
            Bytes::from_static(b"c"),
            Bytes::from_static(b"b"),
        ];
        let res = shards.mget(&keys).await.unwrap();
        assert_eq!(res[0].as_deref(), Some(b"va".as_slice()));
        assert!(res[1].is_none());
        assert_eq!(res[2].as_deref(), Some(b"vc".as_slice()));
        assert_eq!(res[3].as_deref(), Some(b"vb".as_slice()));
    }

    #[tokio::test]
    async fn test_n_clients_concurrent() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();

        let mut handles = Vec::new();
        for i in 0u32..100 {
            let shards = shards.clone();
            handles.push(tokio::spawn(async move {
                let key = format!("cc{i}");
                let val = format!("vv{i}");
                shards
                    .set(key.as_bytes(), val.as_bytes(), Durability::Kernel)
                    .await
                    .unwrap();
                let got = shards.get(key.as_bytes()).await.unwrap();
                assert_eq!(got.as_deref(), Some(val.as_bytes()));
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
    }

    #[tokio::test]
    async fn test_get_latency_flat_across_payload_size() {
        // Regression guard for the zero-copy invariant: `VLog::get` returns
        // `Bytes` (a refcount bump, not a memcpy) and `ShardSet` moves it
        // through a oneshot, so a large value must not cost meaningfully more
        // than a small one. Measured baseline: ~4.4-4.9 us flat for 4 KiB,
        // 64 KiB, 1 MiB. If this ratio blows up, a memcpy crept onto the read
        // path.
        use std::time::Instant;

        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards
            .set(b"small", &vec![1u8; 4096], Durability::Kernel)
            .await
            .unwrap();
        shards
            .set(b"large", &vec![1u8; 1024 * 1024], Durability::Kernel)
            .await
            .unwrap();

        for _ in 0..64 {
            let _ = shards.get(b"small").await.unwrap();
            let _ = shards.get(b"large").await.unwrap();
        }

        let n = 2000;
        let t0 = Instant::now();
        for _ in 0..n {
            let _ = shards.get(b"small").await.unwrap();
        }
        let small = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..n {
            let _ = shards.get(b"large").await.unwrap();
        }
        let large = t1.elapsed();

        // `large` carries 256x the bytes of `small`. A zero-copy path keeps the
        // time within a small band; a linear (memcpy) regression would make it
        // ~256x. The 8x ceiling tolerates measurement noise while still
        // catching a real copy.
        assert!(
            large < small * 8,
            "GET latency scales with payload size: small={small:?} large={large:?} \
             - the zero-copy read path regressed (a memcpy was introduced)"
        );
    }

    #[tokio::test]
    async fn test_del_routes_correctly() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 4).unwrap();

        shards.set(b"dk", b"v", Durability::Kernel).await.unwrap();
        assert!(shards.del(b"dk", Durability::Kernel).await.unwrap());
        assert!(!shards.del(b"dk", Durability::Kernel).await.unwrap());
        assert!(shards.get(b"dk").await.unwrap().is_none());
    }

    /// Every item of a VMSET succeeded, and how many there were - the shape
    /// the call had before it started answering per item.
    pub(super) fn all_ok(results: Vec<Result<(), ShardError>>) -> usize {
        for (i, r) in results.iter().enumerate() {
            r.as_ref().unwrap_or_else(|e| panic!("vmset item {i}: {e}"));
        }
        results.len()
    }

    /// Deterministic 64-dim test vector.
    #[allow(clippy::cast_precision_loss)]
    /// `tvec` at 16 dims: the same deterministic shape, a quarter of the
    /// graph work, for tests whose subject is the maintenance path and not the
    /// geometry.
    fn tvec16(seed: u64) -> Vec<f32> {
        let mut s = (seed << 1) | 1;
        (0..16)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 1000) as f32 / 1000.0
            })
            .collect()
    }

    pub(super) fn tvec(seed: u64) -> Vec<f32> {
        let mut s = (seed << 1) | 1;
        (0..64)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s & 0xFFFF) as f32 / 32768.0) - 1.0
            })
            .collect()
    }

    // ---- the ladder's decision, as a decision ----
    //
    // What matters about the ladder is WHICH rung it picks and in what order,
    // not the work the rung then schedules. Driving real maintenance to assert
    // that took half an hour before the threshold became an argument, and even
    // now it walks one trajectory through the state space. `ladder_plan` is
    // pure, so the space itself can be covered.

    fn st(delta: usize, runs: usize, run_rows: usize, tombs: usize, base: usize) -> LsmState {
        LsmState {
            wants_ivf: false,
            edges_outdated: false,
            delta,
            wal_records: delta,
            runs,
            run_rows,
            tombs,
            // These states are deleted base rows: each tombstone one of them.
            base_dead: tombs,
            base,
            flush_streak: 0,
            quiet: false,
        }
    }

    /// `owners_of` answers for a routed index from the map, and for an
    /// unrouted one from the id itself - so a benchmark can always report
    /// its placement, resharded or not.
    #[tokio::test]
    async fn owners_of_reports_placement_routed_and_unrouted() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            4,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("ow", 8, 4, 1).await.unwrap();
        for id in 0..400u64 {
            let mut v = vec![0.05f32; 8];
            v[(id % 4) as usize] = 1.0;
            shards.vset("ow", id, v, 0, None, None).await.unwrap();
        }
        let probe: Vec<u64> = (0..40).collect();

        // Unrouted: every id resolves, and to a shard in range.
        let before = shards.owners_of("ow", &probe).await.unwrap();
        assert_eq!(before.len(), probe.len());
        assert!(before.iter().all(|&(p, _)| (p as usize) < 4));

        shards.reshard("ow", 0.25, 10, 0).await.unwrap();
        let after = shards.owners_of("ow", &probe).await.unwrap();
        assert_eq!(after.len(), probe.len());
        assert!(
            after
                .iter()
                .all(|&(p, r)| (p as usize) < 4 && r.is_none_or(|s| (s as usize) < 4))
        );
        // The whole point: a semantic reshard MOVES rows, so the placement a
        // benchmark reports must change with it.
        assert_ne!(before, after, "reshard left every id on its hash shard");
    }

    /// HEALTH must never print OK over an index that is missing on some
    /// shards. A monitor reads `state` and nothing else, so an OK with a
    /// caveat below it is the false green this command exists to prevent.
    #[tokio::test]
    async fn health_state_is_partial_when_the_index_is_incomplete() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            4,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("hp", 8, 4, 1).await.unwrap();
        for id in 0..200u64 {
            let mut v = vec![0.05f32; 8];
            v[(id % 4) as usize] = 1.0;
            shards.vset("hp", id, v, 0, None, None).await.unwrap();
        }
        let ok = shards.health("hp").await.unwrap();
        assert!(
            ok.iter().any(|l| l == "state OK"),
            "a complete quiet index should read OK: {ok:?}"
        );

        // Drop the index on ONE shard only, as a partial failure would.
        shards
            .call(
                2,
                ShardReq::VindexDrop {
                    name: "hp".into(),
                    tenant: 0,
                    credit: DropCredit::Fragment,
                    require_present: true,
                },
            )
            .await
            .expect("drop on one shard");
        let partial = shards.health("hp").await.unwrap();
        assert!(
            partial.iter().any(|l| l == "state PARTIAL"),
            "an index missing on a shard must not read OK: {partial:?}"
        );
        assert!(
            partial.iter().any(|l| l.starts_with("present_on 3 of 4")),
            "the report must say where it is missing: {partial:?}"
        );
    }

    /// A healthy index checks clean through the coordinator, including the
    /// routed cross-checks; a missing index is not an error (nothing to
    /// disagree with) and an unknown one reports nothing rather than lying.
    #[tokio::test]
    async fn check_reports_clean_on_a_healthy_routed_index() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("ck", 8, 4, 1).await.unwrap();
        for id in 0..300u64 {
            let mut v = vec![0.05f32; 8];
            v[(id % 2) as usize] = 1.0;
            shards.vset("ck", id, v, 0, None, None).await.unwrap();
        }
        let clean = shards.check("ck").await.unwrap();
        assert!(clean.is_empty(), "healthy index reported: {clean:?}");

        // After a reshard the router cross-checks run too.
        shards.reshard("ck", 0.25, 10, 0).await.unwrap();
        let after = shards.check("ck").await.unwrap();
        assert!(after.is_empty(), "resharded index reported: {after:?}");

        // An unknown index is an error, not a clean bill of health.
        assert!(
            shards.check("nope").await.is_err(),
            "unknown index reported healthy"
        );
    }

    /// Training the router samples every shard, writes the sidecar, and a
    /// reopened shard set serves the same centroids (same epoch, bit-exact).
    #[tokio::test]
    async fn router_training_writes_a_sidecar_that_survives_reopen() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        shards.vindex_create("rt", 8, 4, 1).await.unwrap();
        // Two clear clusters so the trained centroids are meaningful.
        for id in 0..200u64 {
            let mut v = vec![0.05f32; 8];
            v[(id % 2) as usize] = 1.0;
            shards.vset("rt", id, v, 0, None, None).await.unwrap();
        }
        let epoch = shards.train_router("rt", 0.25, 10).await.expect("training");
        assert!(epoch >= 1);
        let r1 = shards.router("rt").expect("router loaded after training");
        assert_eq!(r1.k, 2, "one centroid per shard");
        assert_eq!(r1.dim, 8);
        drop(shards);

        let re = ShardSet::open_mode_with_workers(
            dir.path(),
            2,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            1,
        )
        .unwrap();
        let r2 = re.router("rt").expect("router reloaded at open");
        assert_eq!(r2.epoch, r1.epoch);
        assert_eq!(
            r2.centroids, r1.centroids,
            "centroids must reload bit-exact"
        );
        // The two natural clusters land on different owners.
        let mut a = vec![0.05f32; 8];
        a[0] = 1.0;
        let mut b = vec![0.05f32; 8];
        b[1] = 1.0;
        assert_ne!(
            r2.assign(&a),
            r2.assign(&b),
            "distinct clusters share an owner"
        );
    }

    // Find a hit's payload by id in a WITHPAYLOAD result.
    pub(super) fn payload_of(hits: &[(u64, f32, Option<Bytes>)], id: u64) -> Option<&[u8]> {
        hits.iter().find(|h| h.0 == id).and_then(|h| h.2.as_deref())
    }

    // Dropping an index reclaims its payload blobs, so a recreated index
    // reusing the same name and id does not resurface a stale payload.
    #[tokio::test]
    async fn test_payload_dropped_with_index() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 64, 0, 0).await.unwrap();
        shards
            .vset(
                "idx",
                1,
                tvec(2),
                0,
                None,
                Some(Bytes::from_static(b"stale")),
            )
            .await
            .unwrap();
        shards.vindex_drop("idx", 0).await.unwrap();

        // Recreate and re-insert the same id with NO payload.
        shards.vindex_create("idx", 64, 0, 0).await.unwrap();
        shards.vset("idx", 1, tvec(2), 0, None, None).await.unwrap();
        let hits = shards
            .vsearch("idx", tvec(2), 5, 0, 0, true, None)
            .await
            .unwrap();
        assert_eq!(
            payload_of(&hits, 1),
            None,
            "dropped payload must not resurface"
        );
    }

    pub(super) fn flt(s: &str) -> Option<crate::payload::Filter> {
        Some(crate::payload::parse_filter(s).unwrap())
    }

    pub(super) fn ids_of(hits: &[(u64, f32, Option<Bytes>)]) -> BTreeSet<u64> {
        hits.iter().map(|h| h.0).collect()
    }

    // Completeness: after a large concurrent VMSET, EVERY item's payload is
    // indexed - each even id finds itself under the matching filter. Guards the
    // ~10%-indexed bug seen when the bench queried mid-population.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn vmset_indexes_all_payloads() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 64, 1, 1).await.unwrap(); // int8, disk
        let n: u64 = 4000;
        let items: Vec<_> = (0..n)
            .map(|id| {
                let pl = if id % 2 == 0 {
                    b"p=yes".as_slice()
                } else {
                    b"p=no".as_slice()
                };
                (id, tvec(id), Some(Bytes::copy_from_slice(pl)))
            })
            .collect();
        let cnt = all_ok(shards.vmset("idx", items, 0, None).await);
        assert_eq!(cnt, n as usize, "all items inserted");

        // Every even id must find ITSELF (its exact vector) under `p = yes`.
        let probes: Vec<u64> = (0..n).step_by(40).collect(); // all even
        let mut found = 0;
        for &id in &probes {
            let got = shards
                .vsearch("idx", tvec(id), 5, 0, 0, false, flt("p = yes"))
                .await
                .unwrap();
            if ids_of(&got).contains(&id) {
                found += 1;
            }
        }
        assert_eq!(found, probes.len(), "every even id is indexed+self-matches");
    }

    // Same, but across SEVERAL geometric consolidates during the load (batched
    // VMSET, like the bench), to catch a payload/consolidate or Relaxed-blob
    // interaction that drops index entries.
    //
    // What this needs is the folds, not the row count. Waiting for them
    // would take 20k rows at 64 dims and eighty seconds, long enough for the
    // background maintenance loop to fire a few times, and a test that slow
    // would live behind `--ignored` and guard nothing. The folds are driven
    // explicitly here, so they are certain instead of merely likely, and the
    // test is fast.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn vmset_indexes_all_payloads_at_scale() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 2).unwrap();
        shards.vindex_create("idx", 16, 1, 1).await.unwrap(); // int8, disk
        let n: u64 = 12_000;
        let mut id = 0u64;
        let mut folds = 0u32;
        while id < n {
            let end = (id + 256).min(n);
            let items: Vec<_> = (id..end)
                .map(|i| {
                    let pl = if i % 2 == 0 {
                        b"p=yes".as_slice()
                    } else {
                        b"p=no".as_slice()
                    };
                    (i, tvec16(i), Some(Bytes::copy_from_slice(pl)))
                })
                .collect();
            all_ok(shards.vmset("idx", items, 0, None).await);
            id = end;
            // Fold mid-load, several times, with writes still arriving after
            // each one - that ordering is the whole point.
            if id >= u64::from(folds + 1) * 3_000 {
                shards.vindex_consolidate("idx").await.unwrap();
                folds += 1;
            }
        }
        assert!(
            folds >= 3,
            "only {folds} folds: the interaction is untested"
        );
        // The premise: this load really did fold several times. Without it a
        // future shrink would leave a test that never reaches the path it
        // exists to cover, and still passes.
        let based: u64 = shards
            .vindex_list()
            .await
            .unwrap()
            .iter()
            .filter(|r| r.name == "idx")
            .map(|r| r.base)
            .sum();
        assert!(
            based >= n / 2,
            "the folds must reach the base, only {based} of {n} rows there"
        );

        let probes: Vec<u64> = (0..n).step_by(400).collect(); // all even
        let mut found = 0;
        for &id in &probes {
            let got = shards
                .vsearch("idx", tvec16(id), 5, 0, 0, false, flt("p = yes"))
                .await
                .unwrap();
            if ids_of(&got).contains(&id) {
                found += 1;
            }
        }
        assert_eq!(
            found,
            probes.len(),
            "every even id indexed after consolidates"
        );
    }

    // Filtered search stays exactly correct across sustained churn + periodic
    // consolidation with the begin/build/finish maintenance protocol. After
    // each consolidate a filtered query must
    // return EXACTLY the live matching set: no dead id, no wrong-group leak,
    // none missing.
    #[tokio::test]
    #[allow(clippy::explicit_counter_loop)] // `next` is an id generator, not an index
    async fn filtered_search_correct_under_churn_and_consolidate() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("idx", 64, 4, 1).await.unwrap(); // tq2 disk
        let grp = |id: u64| id % 8;
        let put = |id: u64| {
            let s = &shards;
            async move {
                let g = grp(id);
                s.vset(
                    "idx",
                    id,
                    tvec(id + 1),
                    0,
                    None,
                    Some(Bytes::from(format!("g={g}"))),
                )
                .await
                .unwrap();
            }
        };
        let seed = 2000u64;
        let mut live: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
        for id in 0..seed {
            put(id).await;
            live.insert(id, grp(id));
        }
        shards.vindex_consolidate("idx").await.unwrap();

        let mut next = seed;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for step in 0..3000u64 {
            put(next).await;
            live.insert(next, grp(next));
            next += 1;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let keys: Vec<u64> = live.keys().copied().collect();
            let victim = keys[(rng as usize) % keys.len()];
            shards.vdel("idx", victim, 0).await.unwrap();
            live.remove(&victim);

            if step % 500 == 499 {
                // Fold delta + runs into base (exercises the refactored path).
                shards.vindex_consolidate("idx").await.unwrap();
                let want: BTreeSet<u64> = live
                    .iter()
                    .filter(|&(_, &g)| g == 3)
                    .map(|(&id, _)| id)
                    .collect();
                // k covers every match, so the exact-scan filter returns all of them.
                let got = shards
                    .vsearch("idx", tvec(3), want.len() + 50, 0, 0, false, flt("g = 3"))
                    .await
                    .unwrap();
                assert_eq!(
                    ids_of(&got),
                    want,
                    "filtered g=3 must equal the live g=3 set after churn+consolidate (step {step})"
                );
            }
        }
    }

    /// Two VSEARCH callers hitting **different** vindexes on the same
    /// shard must not serialize against each other.
    ///
    /// We measure two regimes back-to-back on one shard with two dedicated
    /// VSEARCH workers:
    /// - **baseline**  : both tasks search the same vindex (serialized
    ///   by the per-vindex write lock, intentionally).
    /// - **concurrent**: each task searches its own vindex (per-vindex
    ///   write locks are disjoint, so both can hold their lock at the
    ///   same time in the worker pool).
    ///
    /// `SoL` gate: `baseline / concurrent >= 1.2×`. The theoretical
    /// ceiling is 2.0× (perfect parallelism on two cores); a floor of
    /// 1.2× is enough to distinguish "the per-vindex locks
    /// parallelise the work" (always above the floor in practice)
    /// from "the searches still serialise" (a 1.0× or sub-1.0× ratio,
    /// which a single `RwLock` over the whole `VindexSet` would
    /// give). The gap below 2.0 absorbs worker scheduling, allocator
    /// noise from interleaved tests, and CI runners with fewer real
    /// cores than the developer M1.
    ///
    /// Measured locally on M1: 1.5×–2.0× depending on warm-up and
    /// concurrent system load; never below 1.4×.
    // Wall-clock ratio gate: inherently flaky on shared / low-core CI runners
    // (a contended ubuntu runner can't deliver the 1.2x parallel speedup even
    // though the locks parallelise correctly). Ignored by default like the other
    // perf gates; run locally with `--ignored`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "wall-clock perf gate, flaky on shared CI; run locally with --ignored"]
    async fn test_per_vindex_locks_concurrency_gate() {
        let dir = TempDir::new().unwrap();
        let shards =
            ShardSet::open_mode_with_workers(dir.path(), 1, false, skeg_vector::QuantKind::Int8, 2)
                .unwrap();

        // Two flat (in-RAM, no disk I/O contention) vindexes, 256-dim.
        // Flat search is brute-force cosine over the row buffer, so the
        // wall time scales linearly with `n` and is large enough to
        // dominate the lock-acquire overhead by ~3 orders of magnitude.
        shards.vindex_create("a", 256, 0, 0).await.unwrap();
        shards.vindex_create("b", 256, 0, 0).await.unwrap();

        let dim = 256;
        let n: u64 = 2_000;
        let make_vec = |seed: u64| -> Vec<f32> {
            (0..dim)
                .map(|d| (((seed.wrapping_mul(2654435761)) ^ d as u64) as f32) * 1e-9)
                .collect()
        };
        for id in 0..n {
            let v = make_vec(id);
            shards
                .vset("a", id, v.clone(), 0, None, None)
                .await
                .unwrap();
            shards.vset("b", id, v, 0, None, None).await.unwrap();
        }

        let query = make_vec(99_999);
        let iters = 60u64;

        // Baseline: two tasks racing on the same vindex (write lock).
        let s1 = shards.clone();
        let q1 = query.clone();
        let s2 = shards.clone();
        let q2 = query.clone();
        let t = std::time::Instant::now();
        let h1 = tokio::spawn(async move {
            for _ in 0..iters {
                let _ = s1
                    .vsearch("a", q1.clone(), 10, 0, 0, false, None)
                    .await
                    .unwrap();
            }
        });
        let h2 = tokio::spawn(async move {
            for _ in 0..iters {
                let _ = s2
                    .vsearch("a", q2.clone(), 10, 0, 0, false, None)
                    .await
                    .unwrap();
            }
        });
        h1.await.unwrap();
        h2.await.unwrap();
        let baseline = t.elapsed();

        // Concurrent: one task per vindex.
        let s1 = shards.clone();
        let q1 = query.clone();
        let s2 = shards.clone();
        let q2 = query.clone();
        let t = std::time::Instant::now();
        let h1 = tokio::spawn(async move {
            for _ in 0..iters {
                let _ = s1
                    .vsearch("a", q1.clone(), 10, 0, 0, false, None)
                    .await
                    .unwrap();
            }
        });
        let h2 = tokio::spawn(async move {
            for _ in 0..iters {
                let _ = s2
                    .vsearch("b", q2.clone(), 10, 0, 0, false, None)
                    .await
                    .unwrap();
            }
        });
        h1.await.unwrap();
        h2.await.unwrap();
        let concurrent = t.elapsed();

        let ratio = baseline.as_secs_f64() / concurrent.as_secs_f64();
        eprintln!(
            "per-vindex lock gate · baseline {baseline:?} concurrent {concurrent:?} ratio {ratio:.2}x"
        );
        assert!(
            ratio >= 1.2,
            "per-vindex locks did not parallelise (baseline {baseline:?}, concurrent {concurrent:?}, ratio {ratio:.2}x; expected >= 1.2x)"
        );
    }

    /// Every caller of the public shutdown barrier must observe the same
    /// completion. Seeing that another caller already took the worker handles
    /// is not completion: those workers may still be draining accepted work.
    #[tokio::test]
    async fn concurrent_shutdown_callers_wait_for_the_same_barrier() {
        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        // Keep the worker inbox alive after shutdown removes its owned sender,
        // making the join deterministically block until this fixture lets go.
        let held_sender = shards.sender(0).unwrap();

        let first_shards = shards.clone();
        let first = tokio::spawn(async move { first_shards.shutdown().await });
        tokio::time::timeout(Duration::from_secs(5), async {
            while shards.sender(0).is_ok() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("first caller did not start shutdown");

        let second_shards = shards.clone();
        let mut second = tokio::spawn(async move { second_shards.shutdown().await });
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut second)
                .await
                .is_err(),
            "a concurrent caller returned before the worker barrier completed"
        );
        first.abort();
        let _ = first.await;
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut second)
                .await
                .is_err(),
            "cancelling the initiating waiter cancelled the shared barrier"
        );

        drop(held_sender);
        second.await.unwrap().unwrap();
    }

    /// Shutdown must drain background persistence that has already started.
    /// In particular, the payload fold below has written and validated its
    /// candidate file but has not swapped it into the in-memory index yet.
    /// Stopping the worker by cancelling that task, or joining it only after
    /// the final `VLog` flush, leaves a lifecycle window that normal request
    /// tests cannot see.
    ///
    /// The gate is reached by the actual open-time persistence pass: recovery
    /// signals ready before that best-effort work starts, so `open` returns
    /// and a public `shutdown` can race it. There is no elapsed-time premise:
    /// the gate proves persistence is in flight, and the sender disappearing
    /// proves the shutdown coordinator has closed the worker inbox.
    #[tokio::test]
    async fn shutdown_waits_for_an_inflight_payload_fold_and_leaves_a_reopenable_store() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };

        let dir = TempDir::new().unwrap();
        {
            let seed = ShardSet::open(dir.path(), 1).unwrap();
            seed.vindex_create("shutdown-fold", 4, 1, 1).await.unwrap();
            seed.vset(
                "shutdown-fold",
                7,
                vec![1.0, 0.0, 0.0, 0.0],
                0,
                None,
                Some(Bytes::from_static(b"tag=kept")),
            )
            .await
            .unwrap();
            seed.shutdown().await.unwrap();
        }

        arm_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "shutdown-fold");
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        wait_search_reached(SearchFailpoint::PayloadFoldBeforeSwap, "shutdown-fold").await;

        let stopping = tokio::spawn({
            let shards = shards.clone();
            async move { shards.shutdown().await }
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while shards.sender(0).is_ok() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("shutdown never closed the worker inbox");
        tokio::task::yield_now().await;
        assert!(
            !stopping.is_finished(),
            "shutdown completed while the worker still had a gated payload fold"
        );

        release_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "shutdown-fold");
        stopping.await.unwrap().unwrap();
        drop(shards);

        let shard_dir = dir.path().join("shard-0");
        assert!(
            !shard_dir.join("index.snapshot.tmp").exists(),
            "shutdown returned with a half-published VLog snapshot"
        );
        assert!(
            !shard_dir
                .join("vindex-shutdown-fold")
                .join("payload.idx.tmp")
                .exists(),
            "shutdown returned with a half-published payload index"
        );

        let reopened = ShardSet::open(dir.path(), 1).unwrap();
        assert!(
            reopened.vget("shutdown-fold", 7).await.unwrap().is_some(),
            "shutdown during the fold left the durable vector unreadable after reopen"
        );
        let hits = reopened
            .vsearch(
                "shutdown-fold",
                vec![1.0, 0.0, 0.0, 0.0],
                10,
                0,
                0,
                false,
                Some(crate::payload::Filter::Eq(
                    "tag".into(),
                    crate::payload::Value::Keyword("kept".into()),
                )),
            )
            .await
            .unwrap();
        assert_eq!(
            hits.iter().map(|(id, _, _)| *id).collect::<Vec<_>>(),
            vec![7],
            "shutdown during the fold lost the persisted payload posting"
        );
        reopened.shutdown().await.unwrap();
    }

    /// The startup persistence pass is inline, before the `JoinSet` exists.
    /// This is the complementary lifecycle case: a REAL periodic snapshot task
    /// is already inside the `JoinSet`, blocked after its payload file has
    /// been persisted and validated but before the fold swap. Shutdown must
    /// drain it rather than aborting it or jumping to the final flush.
    #[tokio::test]
    async fn shutdown_drains_a_background_snapshot_fold_before_final_flush() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };

        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards
            .vindex_create("background-fold", 4, 1, 1)
            .await
            .unwrap();
        shards
            .vset(
                "background-fold",
                9,
                vec![1.0, 0.0, 0.0, 0.0],
                0,
                None,
                Some(Bytes::from_static(b"tag=background")),
            )
            .await
            .unwrap();

        arm_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "background-fold");
        shards.trigger_snapshot_tick_for_test();
        wait_search_reached(SearchFailpoint::PayloadFoldBeforeSwap, "background-fold").await;
        const SHUTDOWN_DRAIN: &str = "shutdown-background-drain";
        arm_search_gate_at(
            SearchFailpoint::ShutdownBeforeBackgroundDrain,
            SHUTDOWN_DRAIN,
        );

        let mut stopping = tokio::spawn({
            let shards = shards.clone();
            async move { shards.shutdown().await }
        });
        wait_search_reached(
            SearchFailpoint::ShutdownBeforeBackgroundDrain,
            SHUTDOWN_DRAIN,
        )
        .await;
        release_search_gate_at(
            SearchFailpoint::ShutdownBeforeBackgroundDrain,
            SHUTDOWN_DRAIN,
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut stopping)
                .await
                .is_err(),
            "shutdown completed after background drain began while its fold was still gated"
        );

        release_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "background-fold");
        stopping.await.unwrap().unwrap();
        drop(shards);

        let reopened = ShardSet::open(dir.path(), 1).unwrap();
        let hits = reopened
            .vsearch(
                "background-fold",
                vec![1.0, 0.0, 0.0, 0.0],
                10,
                0,
                0,
                false,
                Some(crate::payload::Filter::Eq(
                    "tag".into(),
                    crate::payload::Value::Keyword("background".into()),
                )),
            )
            .await
            .unwrap();
        assert_eq!(
            hits.iter().map(|(id, _, _)| *id).collect::<Vec<_>>(),
            vec![9],
            "the background fold was cancelled or lost its posting during shutdown"
        );
        reopened.shutdown().await.unwrap();
    }

    /// The real periodic tick, raced against a write on the same index -
    /// component coverage of the reservation-settling logic itself lives in
    /// `payload_memory_tests::skipped_fold_preserves_the_live_payload_
    /// reservation`; this is that same defect's shape reached through the
    /// production path a real epoch race actually takes.
    ///
    /// `PayloadFoldBeforeSwap` fires before the write lock is even taken, so
    /// the write below lands on it freely, moving the epoch
    /// `try_fold_payload` captured before the gate - the same race
    /// `try_fold_payload`'s own generation/epoch check exists to catch. The
    /// fold must then be a no-op, not a shrink of the live index's credit
    /// down to the size of a candidate that never replaced anything.
    #[tokio::test]
    async fn a_background_fold_raced_by_a_write_settles_the_live_reservation() {
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };

        let dir = TempDir::new().unwrap();
        let shards = ShardSet::open(dir.path(), 1).unwrap();
        shards.vindex_create("race-fold", 4, 1, 1).await.unwrap();
        shards
            .vset(
                "race-fold",
                1,
                vec![1.0, 0.0, 0.0, 0.0],
                0,
                None,
                Some(Bytes::from_static(b"tag=one")),
            )
            .await
            .unwrap();

        arm_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "race-fold");
        shards.trigger_snapshot_tick_for_test();
        wait_search_reached(SearchFailpoint::PayloadFoldBeforeSwap, "race-fold").await;

        // The background fold is paused before it takes the write lock,
        // which this write is therefore free to take first - moving the
        // epoch the paused fold captured before the persist it already did.
        // Large enough that the live index's credit (rows 1+2) and the
        // stale candidate's (row 1 alone, persisted before this write)
        // land in DIFFERENT chunk counts: a discriminating fixture, not
        // just a differently-worded one - `MEMORY_CHUNK` rounding would
        // hide the gap this test exists to catch at a smaller size.
        let big_tag = format!("tag=two{}", "x".repeat(3 * MEMORY_CHUNK as usize));
        shards
            .vset(
                "race-fold",
                2,
                vec![0.0, 1.0, 0.0, 0.0],
                0,
                None,
                Some(Bytes::from(big_tag)),
            )
            .await
            .unwrap();
        let after_second_write = shards.memory().reserved_bytes();

        release_search_gate_at(SearchFailpoint::PayloadFoldBeforeSwap, "race-fold");
        // The background task runs off this test's own runtime; give it a
        // moment past the gate to reach and finish the (refused) fold.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let after_raced_fold = shards.memory().reserved_bytes();

        assert!(
            after_raced_fold >= after_second_write,
            "a raced fold shrank the live index's credit: after the second \
             write reserved={after_second_write}, after the raced fold \
             reserved={after_raced_fold}"
        );

        let hits = shards
            .vsearch(
                "race-fold",
                vec![1.0, 0.0, 0.0, 0.0],
                10,
                0,
                0,
                false,
                Some(crate::payload::Filter::Eq(
                    "tag".into(),
                    crate::payload::Value::Keyword("one".into()),
                )),
            )
            .await
            .unwrap();
        assert_eq!(
            hits.iter()
                .map(|(hit_id, _, _)| *hit_id)
                .collect::<Vec<_>>(),
            vec![1u64],
            "row 1 not found by its own tag after the raced fold"
        );
        assert_eq!(
            shards.vget("race-fold", 2).await.unwrap(),
            Some(vec![0.0, 1.0, 0.0, 0.0]),
            "row 2 - the one the race landed on - lost its vector"
        );
        shards.shutdown().await.unwrap();
    }

    /// The on-disk vindex registry: magics, record layout, bounds.
    mod registry {
        use super::*;

        /// A V2 entry naming a wire kind this build does not know is an ERROR.
        ///
        /// A fallback through `kind.and_then(from_wire).unwrap_or(tier)` is
        /// the dangerous behaviour: an unreadable byte would open the index
        /// with the PROCESS DEFAULT quantiser, with no crash, no warning, and
        /// every distance computed against codes it cannot interpret.
        ///
        /// `None` still means "V1 format, no tier recorded", which is a real state
        /// and legitimately takes the default. Absent and unreadable are different
        /// things and only one of them has a safe default.
        #[test]
        fn registry_v2_refuses_an_unknown_kind() {
            let dir = TempDir::new().unwrap();
            let mut bytes = VINDEX_REGISTRY_V2_MAGIC.to_vec();
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&3u16.to_le_bytes());
            bytes.extend_from_slice(b"idx");
            bytes.extend_from_slice(&64u32.to_le_bytes());
            bytes.push(99); // not a supported VINDEX wire kind
            fs::write(dir.path().join(VINDEX_REGISTRY), bytes).unwrap();

            let err = read_registry(dir.path()).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            assert!(err.to_string().contains("99"), "must name the byte: {err}");
        }

        #[test]
        fn a_v1_registry_still_has_no_kind_and_that_is_fine() {
            // The old `[u32 count]` format records no tier. That is absence, not
            // corruption, and it keeps taking the caller's default.
            let dir = TempDir::new().unwrap();
            let mut bytes = 1u32.to_le_bytes().to_vec();
            bytes.extend_from_slice(&3u16.to_le_bytes());
            bytes.extend_from_slice(b"idx");
            bytes.extend_from_slice(&64u32.to_le_bytes());
            fs::write(dir.path().join(VINDEX_REGISTRY), bytes).unwrap();

            let entries = read_registry(dir.path()).unwrap();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].kind, None);
        }

        #[test]
        fn an_absent_registry_is_an_empty_store() {
            let dir = TempDir::new().unwrap();
            assert!(read_registry(dir.path()).unwrap().is_empty());
        }

        #[test]
        fn a_truncated_registry_refuses_instead_of_returning_what_it_got() {
            // "Whatever parsed cleanly" means indexes silently DISAPPEAR: three of
            // seven entries read back as three indexes, with full confidence and
            // no warning. That is the serve-mode failure in a different costume -
            // partial data accepted as complete.
            let dir = TempDir::new().unwrap();
            let mut bytes = VINDEX_REGISTRY_V2_MAGIC.to_vec();
            bytes.extend_from_slice(&2u32.to_le_bytes()); // claims two
            bytes.extend_from_slice(&3u16.to_le_bytes());
            bytes.extend_from_slice(b"one");
            bytes.extend_from_slice(&64u32.to_le_bytes());
            bytes.push(1);
            bytes.extend_from_slice(&3u16.to_le_bytes()); // second entry, cut off
            fs::write(dir.path().join(VINDEX_REGISTRY), bytes).unwrap();

            let err = read_registry(dir.path()).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            assert!(err.to_string().contains('2'), "must name the count: {err}");
        }

        #[test]
        fn trailing_bytes_after_the_last_entry_refuse() {
            // A count that under-reports leaves data nobody reads. Either the
            // writer or the file is wrong; both are worth stopping for.
            let dir = TempDir::new().unwrap();
            let mut bytes = VINDEX_REGISTRY_V2_MAGIC.to_vec();
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&3u16.to_le_bytes());
            bytes.extend_from_slice(b"one");
            bytes.extend_from_slice(&64u32.to_le_bytes());
            bytes.push(1);
            bytes.extend_from_slice(b"leftover");
            fs::write(dir.path().join(VINDEX_REGISTRY), bytes).unwrap();
            assert_eq!(
                read_registry(dir.path()).unwrap_err().kind(),
                std::io::ErrorKind::InvalidData
            );
        }

        #[test]
        fn an_invalid_name_refuses_instead_of_being_mangled() {
            // `from_utf8_lossy` turns corrupt bytes into U+FFFD and carries on, so
            // the name in the registry stops matching the directory on disk - and
            // the index quietly cannot be reopened.
            let dir = TempDir::new().unwrap();
            let mut bytes = VINDEX_REGISTRY_V2_MAGIC.to_vec();
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&3u16.to_le_bytes());
            bytes.extend_from_slice(&[0xFF, 0xFE, 0xFD]);
            bytes.extend_from_slice(&64u32.to_le_bytes());
            bytes.push(1);
            fs::write(dir.path().join(VINDEX_REGISTRY), bytes).unwrap();
            assert_eq!(
                read_registry(dir.path()).unwrap_err().kind(),
                std::io::ErrorKind::InvalidData
            );
        }

        #[test]
        fn an_enormous_registry_refuses_without_reading_it_all() {
            let dir = TempDir::new().unwrap();
            fs::write(dir.path().join(VINDEX_REGISTRY), vec![0u8; 8 * 1024 * 1024]).unwrap();
            assert_eq!(
                read_registry(dir.path()).unwrap_err().kind(),
                std::io::ErrorKind::InvalidData
            );
        }

        #[test]
        fn a_registry_name_that_would_escape_the_data_directory_refuses() {
            // Valid UTF-8 is not a valid name. This string is joined onto the data
            // directory to build a path, and it comes from a file.
            let dir = TempDir::new().unwrap();
            for evil in ["x/../../target", "..", "a/b", "", "n\u{0}m"] {
                let mut bytes = VINDEX_REGISTRY_V2_MAGIC.to_vec();
                bytes.extend_from_slice(&1u32.to_le_bytes());
                bytes.extend_from_slice(&(evil.len() as u16).to_le_bytes());
                bytes.extend_from_slice(evil.as_bytes());
                bytes.extend_from_slice(&64u32.to_le_bytes());
                bytes.push(2);
                fs::write(dir.path().join(VINDEX_REGISTRY), bytes).unwrap();
                assert_eq!(
                    read_registry(dir.path()).unwrap_err().kind(),
                    std::io::ErrorKind::InvalidData,
                    "must refuse {evil:?}"
                );
            }
        }

        #[test]
        fn seventeen_maximum_length_names_survive_a_round_trip() {
            // The exact shape that broke: the reader used the 4 KiB SIDECAR bound
            // on a file that grows with the number of indexes, while the writer had
            // no bound at all. At the name cap, 8 + 17 x (2 + 240 + 4 + 1) =
            // 4,207 - an index past 4 KiB writes, and the next open has to read
            // the catalogue back.
            let dir = TempDir::new().unwrap();
            let names: Vec<String> = (0..17)
                .map(|i| format!("{i:02}{}", "n".repeat(MAX_VINDEX_NAME - 2)))
                .collect();
            assert!(names.iter().all(|n| n.len() == MAX_VINDEX_NAME));
            let entries: Vec<crate::shard::registry::RegistryRecord<'_>> = names
                .iter()
                .map(|n| (n.as_str(), 1024usize, 2u8, IndexGeneration::LEGACY, None))
                .collect();

            write_registry(dir.path(), &entries).unwrap();
            let size = fs::metadata(dir.path().join(VINDEX_REGISTRY))
                .unwrap()
                .len();
            assert!(size > 4096, "the case only bites over 4 KiB, got {size}");

            let back = read_registry(dir.path()).unwrap();
            assert_eq!(back.len(), 17);
            assert_eq!(back[16].name, names[16]);
        }

        #[test]
        fn a_registry_over_the_shard_limit_refuses_to_be_written() {
            // Refused at write time, not discovered at read time. What the writer
            // is willing to publish and what the reader will accept have to be one
            // number.
            let dir = TempDir::new().unwrap();
            let names: Vec<String> = (0..=MAX_VINDEXES_PER_SHARD)
                .map(|i| format!("n{i}"))
                .collect();
            let entries: Vec<crate::shard::registry::RegistryRecord<'_>> = names
                .iter()
                .map(|n| (n.as_str(), 8usize, 2u8, IndexGeneration::LEGACY, None))
                .collect();
            let err = write_registry(dir.path(), &entries).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
            assert!(
                !dir.path().join(VINDEX_REGISTRY).exists(),
                "a refused write must not leave a file behind"
            );
        }

        #[test]
        fn the_writer_never_produces_what_the_reader_rejects() {
            // The two bounds are one number, checked here rather than trusted.
            let dir = TempDir::new().unwrap();
            let names: Vec<String> = (0..MAX_VINDEXES_PER_SHARD)
                .map(|i| format!("{i:04}{}", "x".repeat(MAX_VINDEX_NAME - 4)))
                .collect();
            let entries: Vec<crate::shard::registry::RegistryRecord<'_>> = names
                .iter()
                .map(|n| (n.as_str(), 1024usize, 2u8, IndexGeneration::LEGACY, None))
                .collect();
            write_registry(dir.path(), &entries).expect("the largest legal catalogue must write");
            assert_eq!(
                read_registry(dir.path()).expect("and must read back").len(),
                MAX_VINDEXES_PER_SHARD
            );
        }

        /// The registry carries the generation from now on, and a file written
        /// before it did reads as the legacy one - not as an error, and not as a
        /// generation some other index could also mint.
        #[test]
        fn registry_v2_reads_as_the_legacy_generation() {
            let dir = TempDir::new().unwrap();
            let g = IndexGeneration::new(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10);
            write_registry(dir.path(), &[("alpha", 64usize, 2u8, g, None)]).unwrap();
            let back = read_registry(dir.path()).unwrap();
            assert_eq!(back.len(), 1);
            assert_eq!(
                back[0].generation, g,
                "the registry must carry the generation it was given"
            );

            // A V2 file, byte for byte as the previous version wrote it.
            let mut buf = b"SVI2".to_vec();
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(5u16).to_le_bytes());
            buf.extend_from_slice(b"alpha");
            buf.extend_from_slice(&64u32.to_le_bytes());
            buf.push(2);
            fs::write(dir.path().join(VINDEX_REGISTRY), &buf).unwrap();
            let back = read_registry(dir.path()).unwrap();
            assert_eq!(back.len(), 1, "a V2 registry still reads");
            assert_eq!(back[0].name, "alpha");
            assert_eq!(back[0].dim, 64);
            assert_eq!(back[0].kind, Some(2));
            assert_eq!(
                back[0].generation,
                IndexGeneration::LEGACY,
                "an index recorded before generations existed has none"
            );
        }

        #[test]
        fn the_registry_round_trips_every_entry_it_was_given() {
            let dir = TempDir::new().unwrap();
            let g = IndexGeneration::LEGACY;
            let entries = [
                ("alpha", 64usize, 1u8, g, None),
                ("beta", 1024, 2, g, None),
                ("gamma", 8, 4, g, None),
            ];
            write_registry(dir.path(), &entries).unwrap();
            let back = read_registry(dir.path()).unwrap();
            assert_eq!(back.len(), 3);
            for (i, (name, dim, kind, _, _)) in entries.iter().enumerate() {
                assert_eq!(&back[i].name, name);
                assert_eq!(back[i].dim, *dim);
                assert_eq!(back[i].kind, Some(*kind));
            }
        }

        fn tq2(l: u32) -> skeg_vector::contract::IndexContract {
            skeg_vector::contract::IndexContract::legacy_cosine(
                QuantKind::TurboQuant { bits: 2 },
                l,
            )
        }

        fn wire(code: QuantKind) -> u8 {
            code.to_wire().unwrap()
        }

        const TQ2: QuantKind = QuantKind::TurboQuant { bits: 2 };
        const TQ4: QuantKind = QuantKind::TurboQuant { bits: 4 };

        /// One `SVI4` record for `name`, with the contract bytes given.
        fn svi4_with(name: &str, kind: u8, contract: &[u8]) -> Vec<u8> {
            let mut b = b"SVI4".to_vec();
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&(name.len() as u16).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&64u32.to_le_bytes());
            b.push(kind);
            b.extend_from_slice(&7u128.to_le_bytes());
            b.extend_from_slice(contract);
            b
        }

        #[test]
        fn the_registry_carries_each_contract_and_each_unwritten_one() {
            let dir = TempDir::new().unwrap();
            let c = tq2(120);
            let g = IndexGeneration::new(7);
            write_registry(
                dir.path(),
                &[
                    ("alpha", 64usize, wire(TQ2), g, Some(&c)),
                    ("beta", 8, wire(TQ4), g, None),
                ],
            )
            .unwrap();
            let bytes = fs::read(dir.path().join(VINDEX_REGISTRY)).unwrap();
            assert_eq!(&bytes[..4], b"SVI4");
            let back = read_registry(dir.path()).unwrap();
            assert_eq!(back[0].contract, Some(c));
            assert_eq!(back[0].kind, Some(wire(TQ2)));
            assert_eq!(
                back[1].contract, None,
                "an entry without a contract stays without one, not a guessed one"
            );
            assert_eq!(back[1].kind, Some(wire(TQ4)));
        }

        /// A 0.8.0/0.8.1 registry, byte for byte: every entry reads with no
        /// contract, to be resolved from its record and its graph header.
        #[test]
        fn an_svi3_registry_reads_with_no_contract() {
            let dir = TempDir::new().unwrap();
            let mut b = b"SVI3".to_vec();
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&5u16.to_le_bytes());
            b.extend_from_slice(b"alpha");
            b.extend_from_slice(&64u32.to_le_bytes());
            b.push(2);
            b.extend_from_slice(&9u128.to_le_bytes());
            fs::write(dir.path().join(VINDEX_REGISTRY), &b).unwrap();
            let back = read_registry(dir.path()).unwrap();
            assert_eq!(back.len(), 1);
            assert_eq!(back[0].kind, Some(2));
            assert_eq!(back[0].generation, IndexGeneration::new(9));
            assert_eq!(back[0].contract, None);
        }

        #[test]
        fn a_contract_with_a_wrong_crc_refuses_and_names_the_entry() {
            let dir = TempDir::new().unwrap();
            let mut c = tq2(120).encode().unwrap();
            let last = c.len() - 1;
            c[last] ^= 1;
            fs::write(
                dir.path().join(VINDEX_REGISTRY),
                svi4_with("alpha", wire(TQ2), &c),
            )
            .unwrap();
            let err = read_registry(dir.path()).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            assert!(
                err.to_string().contains("alpha"),
                "must name the entry: {err}"
            );
        }

        #[test]
        fn a_tier_byte_that_disagrees_with_the_contract_refuses() {
            let dir = TempDir::new().unwrap();
            let c = tq2(120).encode().unwrap();
            fs::write(
                dir.path().join(VINDEX_REGISTRY),
                svi4_with("alpha", wire(TQ4), &c),
            )
            .unwrap();
            let err = read_registry(dir.path()).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            assert!(
                err.to_string().contains("alpha"),
                "must name the entry: {err}"
            );
        }

        #[test]
        fn a_contract_cut_short_refuses() {
            let dir = TempDir::new().unwrap();
            let c = tq2(120).encode().unwrap();
            for cut in [1, c.len() / 2, c.len() - 1] {
                fs::write(
                    dir.path().join(VINDEX_REGISTRY),
                    svi4_with("alpha", wire(TQ2), &c[..cut]),
                )
                .unwrap();
                assert_eq!(
                    read_registry(dir.path()).unwrap_err().kind(),
                    std::io::ErrorKind::InvalidData,
                    "cut at {cut}"
                );
            }
        }

        #[test]
        fn the_writer_refuses_a_tier_that_disagrees_with_the_contract() {
            let dir = TempDir::new().unwrap();
            let c = tq2(120);
            let err = write_registry(
                dir.path(),
                &[(
                    "alpha",
                    64usize,
                    wire(TQ4),
                    IndexGeneration::LEGACY,
                    Some(&c),
                )],
            )
            .unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
            assert!(!dir.path().join(VINDEX_REGISTRY).exists());
        }

        /// A rewrite from the file alone, as recovery does when it removes an
        /// entry, keeps the others' contracts and invents none.
        #[test]
        fn a_rewrite_without_a_catalogue_keeps_every_contract_as_it_was() {
            let dir = TempDir::new().unwrap();
            let c = tq2(120);
            let g = IndexGeneration::new(3);
            for name in ["alpha", "beta", "gone"] {
                fs::create_dir_all(dir.path().join(format!("vindex-{name}"))).unwrap();
            }
            write_registry(
                dir.path(),
                &[
                    ("alpha", 64usize, wire(TQ2), g, Some(&c)),
                    ("beta", 8, wire(TQ4), g, None),
                    ("gone", 8, wire(TQ4), g, None),
                ],
            )
            .unwrap();
            persist_registry_removing(
                dir.path(),
                &RwLock::new(IdentityCatalogue::new()),
                Some("gone"),
            )
            .unwrap();
            let back = read_registry(dir.path()).unwrap();
            assert_eq!(back.len(), 2);
            assert_eq!(back[0].contract, Some(c));
            assert_eq!(back[1].contract, None);
        }

        /// A two-shard store holding one tq2 index, `docs`, closed.
        async fn store_with_docs() -> TempDir {
            let dir = TempDir::new().unwrap();
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards.vindex_create("docs", 8, wire(TQ2), 1).await.unwrap();
            shards.shutdown().await.unwrap();
            dir
        }

        /// Rewrite every shard's registry with `edit` applied to each entry's
        /// contract.
        fn rewrite_contracts(
            root: &std::path::Path,
            edit: impl Fn(
                Option<skeg_vector::contract::IndexContract>,
            ) -> Option<skeg_vector::contract::IndexContract>,
        ) {
            for shard in 0..2 {
                let sdir = root.join(format!("shard-{shard}"));
                let entries = read_registry(&sdir).unwrap();
                let contracts: Vec<_> = entries.iter().map(|e| edit(e.contract)).collect();
                let rows: Vec<crate::shard::registry::RegistryRecord<'_>> = entries
                    .iter()
                    .zip(&contracts)
                    .map(|(e, c)| {
                        (
                            e.name.as_str(),
                            e.dim,
                            e.kind.unwrap(),
                            e.generation,
                            c.as_ref(),
                        )
                    })
                    .collect();
                write_registry(&sdir, &rows).unwrap();
            }
        }

        #[tokio::test]
        async fn a_created_index_records_its_contract() {
            let dir = store_with_docs().await;
            for shard in 0..2 {
                let entry = read_registry(&dir.path().join(format!("shard-{shard}")))
                    .unwrap()
                    .remove(0);
                let c = entry
                    .contract
                    .expect("a created index records its contract");
                assert_eq!(c, tq2(c.search.l));
            }
            ShardSet::open(dir.path(), 2)
                .unwrap()
                .shutdown()
                .await
                .unwrap();
        }

        /// A 0.8.1 store, whose records carry no contract, opens; the next
        /// rewrite records the contract it opened under.
        #[tokio::test]
        async fn a_store_without_contracts_opens_and_records_them_on_the_next_rewrite() {
            let dir = store_with_docs().await;
            let recorded = read_registry(&dir.path().join("shard-0"))
                .unwrap()
                .remove(0)
                .contract
                .unwrap();
            rewrite_contracts(dir.path(), |_| None);
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards.vindex_create("more", 8, wire(TQ2), 1).await.unwrap();
            shards.shutdown().await.unwrap();
            for shard in 0..2 {
                let back = read_registry(&dir.path().join(format!("shard-{shard}"))).unwrap();
                let docs = back.iter().find(|e| e.name == "docs").unwrap();
                assert_eq!(docs.contract, Some(recorded));
            }
        }

        #[tokio::test]
        async fn the_recorded_l_wins_over_the_graph_header() {
            let dir = store_with_docs().await;
            rewrite_contracts(dir.path(), |c| {
                let mut c = c.unwrap();
                c.search.l += 1;
                Some(c)
            });
            let want = read_registry(&dir.path().join("shard-0"))
                .unwrap()
                .remove(0)
                .contract
                .unwrap();
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            let info = shards.vindex_info_scoped("docs").await.unwrap().unwrap();
            assert_eq!((info.l, info.contract), (want.search.l, Some(want)));
            shards.shutdown().await.unwrap();
        }

        /// A contract this build serves but did not create by default is
        /// what the index runs under after either reopen: at the open, and
        /// lazily after an eviction.
        #[tokio::test]
        async fn a_recorded_contract_is_kept_through_both_reopens() {
            let dir = store_with_docs().await;
            rewrite_contracts(dir.path(), |c| {
                let mut c = c.unwrap();
                c.rerank.mult += 1;
                Some(c)
            });
            let want = read_registry(&dir.path().join("shard-0"))
                .unwrap()
                .remove(0)
                .contract;

            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards.vindex_create("more", 8, wire(TQ2), 1).await.unwrap();
            let docs = read_registry(&dir.path().join("shard-0"))
                .unwrap()
                .into_iter()
                .find(|e| e.name == "docs")
                .unwrap();
            assert_eq!(docs.contract, want, "the open took another contract");

            assert!(shards.control_handle().evict(0, "docs").await.unwrap());
            let resp = shards
                .call(
                    0,
                    ShardReq::Vsearch {
                        name: scope_key(0, "docs"),
                        query: vec![1.0; 8],
                        k: 1,
                        l_search: 0,
                        tenant: 0,
                        want_payload: false,
                        filter: None,
                        explain: false,
                        authority: None,
                        #[cfg(feature = "diag-timing")]
                        diag: Default::default(),
                    },
                )
                .await
                .unwrap();
            let ShardResp::Vsearch(_, _, identity, _) = resp else {
                panic!("the search did not answer");
            };
            assert_eq!(
                identity.contract, want,
                "the lazy reopen took another contract"
            );
            shards.shutdown().await.unwrap();
        }

        /// The rerank budget a `k = 4` search of `docs` ran with, on every
        /// shard that walked.
        async fn rerank_budgets(shards: &ShardSet) -> Vec<u64> {
            let (_, explain) = shards
                .vsearch_explain("docs", vec![0.5; 8], 4, 0, 0, false, None)
                .await
                .unwrap();
            explain
                .shards
                .iter()
                .filter_map(|(_, s)| s.engine.as_ref())
                .map(|e| e.rerank_budget)
                .collect()
        }

        /// An index created under a contract builds and reranks with it,
        /// records it, and runs under it again after either reopen.
        #[tokio::test]
        async fn a_created_index_runs_under_its_contract_through_both_reopens() {
            let dir = TempDir::new().unwrap();
            let mut c = skeg_vector::contract::IndexContract::legacy_cosine(TQ2, 100);
            c.rerank.mult = 3;
            c.rerank.floor = 1;
            c.graph.l_build = 20;
            let shards = ShardSet::open(dir.path(), 1).unwrap();
            shards
                .vindex_create_scoped_with_contract("docs", 8, c)
                .await
                .unwrap();
            for id in 0..300u64 {
                let v: Vec<f32> = (0..8).map(|d| ((id * 31 + d) % 17) as f32 - 8.0).collect();
                shards.vset("docs", id, v, 0, None, None).await.unwrap();
            }
            shards.vindex_consolidate("docs").await.unwrap();
            assert_eq!(rerank_budgets(&shards).await, vec![12], "at the create");
            assert_eq!(
                read_registry(&dir.path().join("shard-0")).unwrap()[0].contract,
                Some(c)
            );
            shards.shutdown().await.unwrap();

            let shards = ShardSet::open(dir.path(), 1).unwrap();
            assert_eq!(rerank_budgets(&shards).await, vec![12], "after the open");
            assert!(shards.control_handle().evict(0, "docs").await.unwrap());
            assert_eq!(
                rerank_budgets(&shards).await,
                vec![12],
                "after the lazy reopen"
            );
            shards.shutdown().await.unwrap();
        }

        /// A dot index answers with raw inner products, and keeps doing so
        /// once the shard reopens it from its registry and after an evict.
        #[tokio::test]
        async fn a_dot_index_stays_dot_through_both_reopens() {
            stays_through_both_reopens(skeg_vector::Space::Dot, skeg_vector::Space::Dot).await;
        }

        /// L2 over its own graph: exact distances, the row itself first.
        #[tokio::test]
        async fn an_l2_index_stays_l2_through_both_reopens() {
            stays_through_both_reopens(skeg_vector::Space::L2, skeg_vector::Space::L2).await;
        }

        /// The same over a cosine graph, whose files say nothing of dot.
        #[tokio::test]
        async fn a_dot_index_over_a_cosine_graph_stays_dot_through_both_reopens() {
            stays_through_both_reopens(skeg_vector::Space::Dot, skeg_vector::Space::Cosine).await;
        }

        async fn stays_through_both_reopens(
            space: skeg_vector::Space,
            graph_space: skeg_vector::Space,
        ) {
            let dir = TempDir::new().unwrap();
            let c = skeg_vector::contract::IndexContract::with_defaults(
                space,
                skeg_vector::contract::GraphKind::Vamana,
                graph_space,
                TQ2,
                100,
            );
            let row = |id: u64| -> Vec<f32> {
                let scale = 1.0 + (id % 13) as f32;
                (0..16)
                    .map(|d| (((id * 31 + d) % 17) as f32 / 17.0 + 0.5) * scale)
                    .collect()
            };
            let shards = ShardSet::open(dir.path(), 2).unwrap();
            shards
                .vindex_create_scoped_with_contract("docs", 16, c)
                .await
                .unwrap();
            for id in 0..400u64 {
                shards
                    .vset("docs", id, row(id), 0, None, None)
                    .await
                    .unwrap();
            }
            shards.vindex_consolidate("docs").await.unwrap();
            let q = row(7);
            let mut exact: Vec<(f32, u64)> = (0..400u64)
                .map(|id| (space.similarity(&q, &row(id)), id))
                .collect();
            exact.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let check = |answer: PayloadAnswer, when: &str| {
                let hits: Vec<(u64, f32)> = answer.iter().map(|h| (h.0, h.1)).collect();
                assert_eq!(hits.len(), 5, "{when}");
                for (id, score) in &hits {
                    assert_eq!(*score, space.similarity(&q, &row(*id)), "{when}");
                }
                assert!(
                    hits.windows(2).all(|w| w[0].1 >= w[1].1),
                    "{when}: {hits:?}"
                );
                // A cosine graph finds rows by direction, so only a dot one
                // promises the largest inner product.
                if graph_space == space {
                    assert_eq!(hits[0].1, exact[0].0, "{when}: the best row first");
                }
            };
            check(
                shards
                    .vsearch("docs", q.clone(), 5, 0, 0, false, None)
                    .await
                    .unwrap(),
                "at the create",
            );
            shards.shutdown().await.unwrap();

            let shards = ShardSet::open(dir.path(), 2).unwrap();
            check(
                shards
                    .vsearch("docs", q.clone(), 5, 0, 0, false, None)
                    .await
                    .unwrap(),
                "after the open",
            );
            for shard in 0..2 {
                shards.control_handle().evict(shard, "docs").await.unwrap();
            }
            check(
                shards
                    .vsearch("docs", q.clone(), 5, 0, 0, false, None)
                    .await
                    .unwrap(),
                "after the lazy reopen",
            );
            shards.shutdown().await.unwrap();
        }

        #[tokio::test]
        async fn a_create_under_a_contract_that_does_not_match_is_refused() {
            let dir = TempDir::new().unwrap();
            let shards = ShardSet::open(dir.path(), 1).unwrap();
            let mut c = skeg_vector::contract::IndexContract::legacy_cosine(TQ2, 100);
            c.graph.degree = 32;
            let err = shards
                .vindex_create_scoped_with_contract("docs", 8, c)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("degree"), "{err}");
            assert!(
                read_registry(&dir.path().join("shard-0"))
                    .unwrap()
                    .is_empty()
            );
            let made: Vec<_> = std::fs::read_dir(dir.path().join("shard-0"))
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .filter(|n| n.to_string_lossy().starts_with("vindex-"))
                .collect();
            assert!(
                made.is_empty(),
                "refused before any shard made it: {made:?}"
            );
            shards.shutdown().await.unwrap();
        }

        #[tokio::test]
        async fn a_contract_this_build_does_not_serve_refuses_the_open() {
            let dir = store_with_docs().await;
            rewrite_contracts(dir.path(), |c| {
                let mut c = c.unwrap();
                c.graph.degree /= 2;
                Some(c)
            });
            let Err(e) = ShardSet::open(dir.path(), 2) else {
                panic!("an index under a contract this build does not serve opened");
            };
            assert!(e.to_string().contains("docs"), "{e}");
        }
    }

    /// The LSM ladder and the budgets that gate it.
    mod maintenance {
        use super::*;

        /// The fold budget gates heavy builds and never gates a flush.
        ///
        /// This is the guard against the measured incident: an explicit
        /// consolidate broadcasts to every shard, and eight capped folds still
        /// took 947% of a 10-core machine. With the budget exhausted a
        /// consolidate must park; a flush must not, because gating the ingest
        /// path behind a waiting fold would stall writes.
        #[tokio::test]
        async fn fold_budget_parks_heavy_builds_and_exempts_the_flush() {
            assert!(is_budgeted("consolidate"));
            assert!(is_budgeted("runs-merge"));
            assert!(is_budgeted("delete-patch"));
            assert!(!is_budgeted("flush"));

            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-b");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                64,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            for id in 0u64..(FLUSH_ROWS as u64 + 64) {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            // Use a private budget: draining the process-wide semaphore here made
            // unrelated maintenance tests observe BudgetBusy in parallel suites.
            static TEST_BUDGET: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
            let budget = &TEST_BUDGET;
            let held = budget.acquire().await.unwrap();

            // A flush must complete regardless.
            let d = vdir.clone();
            let ran = try_off_thread_maintenance_with_abort_and_budget(
                &arc,
                "flush",
                true,
                super::super::VectorBackend::flush_begin,
                move |job| job.build(&d),
                super::super::VectorBackend::flush_finish,
                |_| {},
                budget,
            )
            .await
            .unwrap();
            assert_eq!(
                ran,
                MaintenanceOutcome::Ran,
                "the flush must run with the budget exhausted"
            );

            // A consolidate must park until a permit frees.
            let arc2 = arc.clone();
            let d2 = vdir.clone();
            let fold = tokio::spawn(async move {
                try_off_thread_maintenance_with_abort_and_budget(
                    &arc2,
                    "consolidate",
                    true,
                    super::super::VectorBackend::consolidate_begin,
                    move |job| job.build(&d2),
                    super::super::VectorBackend::consolidate_finish,
                    |_| {},
                    budget,
                )
                .await
            });
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            assert!(
                !fold.is_finished(),
                "the consolidate ran past an exhausted fold budget"
            );
            drop(held);
            let ran = fold.await.unwrap().unwrap();
            assert_eq!(
                ran,
                MaintenanceOutcome::Ran,
                "the waiting consolidate must complete once a permit frees"
            );
        }

        /// Writes stop while a part of the delta can still be flushed, and
        /// only where that keeps the room a flush needs.
        #[test]
        fn a_write_leaves_the_room_a_flush_needs() {
            #[derive(Debug)]
            struct FixedMemory(u64);
            impl crate::memory::MemorySource for FixedMemory {
                fn headroom(&self) -> crate::memory::Headroom {
                    crate::memory::Headroom::Known(self.0)
                }
            }
            const DIM: usize = 1024;
            let row = |id: u64| vec![(id % 97) as f32 + 1.0; DIM];
            let made = |rows: usize, limit: &dyn Fn(u64, u64) -> u64| {
                let dir = TempDir::new().unwrap();
                let tier = QuantKind::TurboQuant { bits: 2 };
                let mut idx =
                    DiskVamanaIndex::create_empty_with_tier(dir.path(), DIM, 64, tier).unwrap();
                idx.set_auto_flush(false);
                for id in 0..rows as u64 {
                    idx.insert(id, &row(id)).unwrap();
                }
                let backend = VectorBackend::Disk(Box::new(idx));
                let held = Vindex::chunked_memory(backend.resident_bytes());
                let room = backend.maintenance_working_set_bytes("part-flush");
                let source = Arc::new(FixedMemory(limit(held, room)));
                let governor =
                    Arc::new(crate::memory::MemoryGovernor::new(source, None, Some(0)).unwrap());
                let mut vindex = Vindex::new_with_governor(backend, 1, Arc::clone(&governor));
                vindex.settle_memory();
                (dir, vindex, governor)
            };
            let next = |v: &Vindex| v.backend.resident_bytes() + 2 * MEMORY_CHUNK;

            // Room for a flush and some rows: the rows go in, the room stays.
            let (_dir, mut v, governor) =
                made(FLUSH_ROWS + 1, &|held, room| held + room + (8 << 20));
            assert!(v.leaves_room_to_flush(&governor, next(&v), None).is_ok());
            assert!(
                v.leaves_room_to_flush(&governor, next(&v), Some(16 << 20))
                    .is_err(),
                "what the write itself takes is not counted"
            );
            let mut id = FLUSH_ROWS as u64 + 1;
            loop {
                let want = v.backend.resident_bytes() + (DIM * 4) as u64;
                if v.leaves_room_to_flush(&governor, want, None).is_err() {
                    break;
                }
                v.reserve_write_memory(&governor, want, None)
                    .expect("refused for want of memory, not for the room of a flush");
                let VectorBackend::Disk(idx) = &mut v.backend else {
                    unreachable!()
                };
                idx.insert(id, &row(id)).unwrap();
                v.settle_memory();
                id += 1;
            }
            assert!(id > FLUSH_ROWS as u64 + 256, "only {id} rows went in");
            let part = v.backend.maintenance_working_set_bytes("part-flush");
            assert!(
                governor.try_reserve(part).is_ok(),
                "no room to flush a part"
            );
            // The payload of the same write counts too.
            assert!(
                v.leaves_room_to_flush(&governor, 0, Some(16 << 20))
                    .is_err()
            );
            // A job of this index gives its own room back.
            let VectorBackend::Disk(idx) = &mut v.backend else {
                unreachable!()
            };
            let job = idx.flush_begin_at_most(64).unwrap().unwrap();
            assert!(idx.delta_len() >= FLUSH_ROWS);
            assert!(v.leaves_room_to_flush(&governor, next(&v), None).is_ok());
            drop(job);
            assert!(v.leaves_room_to_flush(&governor, next(&v), None).is_err());

            // Fewer rows than the smallest part keep the room to flush them
            // all, and so does an index with none yet: many of them fill the
            // memory as one large index does.
            for rows in [0, 1, SMALL_FLUSH_ROWS] {
                let (_dir, v, governor) = made(rows, &|held, _| held + (14 << 20));
                let other = governor.try_reserve(4 << 20).unwrap();
                assert!(
                    v.leaves_room_to_flush(&governor, next(&v), None).is_err(),
                    "{rows} rows"
                );
                drop(other);
                let (_dir, v, governor) = made(rows, &|held, _| held + (64 << 20));
                assert!(
                    v.leaves_room_to_flush(&governor, next(&v), None).is_ok(),
                    "{rows} rows"
                );
            }
            // One more, and the room is that of a part of them.
            let (_dir, v, governor) = made(SMALL_FLUSH_ROWS + 1, &|held, _| held + (10 << 20));
            assert!(v.leaves_room_to_flush(&governor, next(&v), None).is_err());
            // Not where no flush fits even with nothing else in memory.
            let (_dir, v, governor) = made(1, &|held, _| held + (4 << 20));
            assert!(v.leaves_room_to_flush(&governor, next(&v), None).is_ok());

            // A part out of reach even with the delta on disk: the room of a
            // smaller one is kept. That one out of reach too: writes go on.
            let reach = |v: &Vindex, governor: &crate::memory::MemoryGovernor| {
                let VectorBackend::Disk(idx) = &v.backend else {
                    unreachable!()
                };
                PART_FLUSHES.map(|(part, _)| {
                    let room = v.backend.maintenance_working_set_bytes(part) + MEMORY_CHUNK;
                    governor.excess(room).unwrap() <= idx.delta_vector_bytes()
                })
            };
            let (_dir, v, governor) = made(FLUSH_ROWS + 1, &|held, _| held + (2 << 20));
            assert_eq!(reach(&v, &governor), [false, true]);
            assert!(v.leaves_room_to_flush(&governor, next(&v), None).is_err());
            let (_dir, v, governor) = made(FLUSH_ROWS + 1, &|held, _| held / 8);
            assert_eq!(reach(&v, &governor), [false, false]);
            assert!(v.leaves_room_to_flush(&governor, next(&v), None).is_ok());
        }

        /// A few rows gone quiet leave memory with the room the writes keep,
        /// which is less than a whole flush asks for.
        #[tokio::test]
        async fn a_small_quiet_delta_is_flushed_in_the_room_writes_leave() {
            #[derive(Debug)]
            struct FixedMemory(u64);
            impl crate::memory::MemorySource for FixedMemory {
                fn headroom(&self) -> crate::memory::Headroom {
                    crate::memory::Headroom::Known(self.0)
                }
            }
            for rows in [1, SMALL_FLUSH_ROWS] {
                let dir = TempDir::new().unwrap();
                let vdir = dir.path().join("vindex-t");
                let mut idx = DiskVamanaIndex::create_empty(&vdir, 8, 64).unwrap();
                idx.set_auto_flush(false);
                for id in 0..rows as u64 {
                    idx.insert(id, &[id as f32 + 1.0; 8]).unwrap();
                }
                let room = idx.flush_working_set_bytes_of(SMALL_FLUSH_ROWS)
                    + ((SMALL_FLUSH_ROWS as u64) << 11);
                let backend = VectorBackend::Disk(Box::new(idx));
                assert!(room < backend.maintenance_working_set_bytes("flush"));
                let held = Vindex::chunked_memory(backend.resident_bytes());
                let memory = Arc::new(FixedMemory(held + room));
                let governor =
                    Arc::new(crate::memory::MemoryGovernor::new(memory, None, Some(0)).unwrap());
                let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                    "t",
                    Vindex::new_with_governor(backend, 1, governor),
                ));
                let ran = maintenance_tick_of(&arc, &vdir, 0, true, FLUSH_ROWS, false).await;
                assert_eq!(ran, Some(maintenance::Rung::Flush), "{rows} rows");
                assert_eq!(arc.read().backend.delta_len(), 0);
            }
        }

        /// An index whose writes are refused is flushed from the smallest part
        /// up. Only one that has a part to flush and no memory for it says that
        /// asking again is useless.
        #[tokio::test]
        async fn a_refused_index_is_flushed_from_the_smallest_part_up() {
            #[derive(Debug)]
            struct FixedMemory(u64);
            impl crate::memory::MemorySource for FixedMemory {
                fn headroom(&self) -> crate::memory::Headroom {
                    crate::memory::Headroom::Known(self.0)
                }
            }
            for (rows, limit, useful, left) in [
                (SMALL_FLUSH_ROWS, 1 << 40, true, SMALL_FLUSH_ROWS),
                (SMALL_FLUSH_ROWS + 1, 1 << 40, true, 0),
                (SMALL_FLUSH_ROWS + 1, 1024, false, SMALL_FLUSH_ROWS + 1),
            ] {
                let dir = TempDir::new().unwrap();
                let mut idx =
                    DiskVamanaIndex::create_empty(&dir.path().join("vindex-t"), 8, 64).unwrap();
                idx.set_auto_flush(false);
                for id in 0..rows as u64 {
                    idx.insert(id, &[id as f32 + 1.0; 8]).unwrap();
                }
                let memory = Arc::new(FixedMemory(limit));
                let governor =
                    Arc::new(crate::memory::MemoryGovernor::new(memory, None, Some(0)).unwrap());
                let backend = VectorBackend::Disk(Box::new(idx));
                let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                    "t",
                    Vindex::new_with_governor(backend, 1, governor),
                ));
                let mut set = VindexSet::default();
                set.insert("t".to_owned(), Arc::clone(&arc));
                let set = RwLock::new(set);
                let pressure = worker::Pressure::default();
                pressure.press("t");
                pressure.press("gone");
                let answer = pressure.relieve(&set, dir.path(), 0).await;
                assert_eq!(answer, useful, "{rows} rows, limit {limit}");
                assert_eq!(arc.read().backend.delta_len(), left);
            }
        }

        /// A consolidate whose rows cannot stay cached starts too, with codes of
        /// them. A flush of a part may take half of the reserve, a whole one
        /// none of it, and one that could go in parts needs its room twice.
        #[tokio::test]
        async fn a_job_starts_only_where_its_heap_fits() {
            #[derive(Debug)]
            struct Container {
                headroom: u64,
                file_room: u64,
            }
            impl crate::memory::MemorySource for Container {
                fn headroom(&self) -> crate::memory::Headroom {
                    crate::memory::Headroom::Known(self.headroom)
                }
                fn sees_usage(&self) -> bool {
                    true
                }
                fn file_room(&self) -> Option<u64> {
                    Some(self.file_room)
                }
            }

            const ROWS: usize = 8;
            let dir = TempDir::new().unwrap();
            let open = |name: &str, rows: usize| {
                let at = dir.path().join(name);
                let mut idx = DiskVamanaIndex::create_empty(&at, 4, 64).unwrap();
                idx.set_auto_flush(false);
                for id in 0..rows as u64 {
                    idx.insert(id, &[1.0, id as f32, 0.0, 0.0]).unwrap();
                }
                VectorBackend::Disk(Box::new(idx))
            };
            let heap = open("sized", ROWS).maintenance_working_set_bytes("consolidate");
            let part = open("part", ROWS).maintenance_working_set_bytes("part-flush");
            let whole = open("whole", ROWS).maintenance_working_set_bytes("flush");
            const LONG: usize = FLUSH_ROWS + 1;
            let long = open("long", LONG).maintenance_working_set_bytes("flush");
            const RESERVE: u64 = 2 << 20;
            const AMPLE: u64 = 1 << 40;
            use MaintenanceOutcome::{BudgetBusy, Ran};
            for (n, (held, headroom, file_room, label, want)) in [
                (ROWS, heap + RESERVE, 0, "consolidate", Ran),
                (ROWS, heap + RESERVE - 1, 0, "consolidate", BudgetBusy),
                (ROWS, AMPLE, 0, "flush", Ran),
                (ROWS, part + RESERVE / 2, 0, "part-flush", Ran),
                (ROWS, part + RESERVE / 2 - 1, 0, "part-flush", BudgetBusy),
                (ROWS, whole + RESERVE, 0, "flush", Ran),
                (ROWS, whole + RESERVE - 1, 0, "flush", BudgetBusy),
                (LONG, 2 * long + RESERVE, 0, "flush", Ran),
                (LONG, 2 * long + RESERVE - 1, 0, "flush", BudgetBusy),
            ]
            .into_iter()
            .enumerate()
            {
                let backend = open(&format!("case-{n}"), held);
                let VectorBackend::Disk(idx) = &backend else {
                    unreachable!()
                };
                // Too small to be told from a promise not in use yet.
                let standing = idx.resident_bytes() as u64;
                let source = Arc::new(Container {
                    headroom: headroom + standing,
                    file_room,
                });
                let governor = Arc::new(
                    crate::memory::MemoryGovernor::new(source, None, Some(RESERVE)).unwrap(),
                );
                let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                    "t",
                    Vindex::new_with_governor(backend, 1, governor),
                ));
                let outcome = off_thread_maintenance(
                    &arc,
                    label,
                    0,
                    |_| Ok(Some(())),
                    |()| Ok(()),
                    |_, ()| Ok(skeg_vector::FinishOutcome::Committed),
                )
                .await;
                assert_eq!(outcome, want, "case {n}: {label}");
            }
        }

        /// A consolidate that keeps the base's edges reads its rows while they
        /// stay cached beside its heap; without that room it takes codes of
        /// them and reserves those. The next one is judged afresh.
        #[test]
        fn a_consolidate_whose_rows_cannot_stay_cached_reserves_their_codes() {
            const DIM: usize = 2048;
            const ROWS: usize = 64;
            let dir = TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(&dir.path().join("t"), DIM, 64).unwrap();
            idx.set_auto_flush(false);
            for id in 0..ROWS {
                let mut v = vec![0.0; DIM];
                v[id] = 1.0;
                idx.insert(id as u64, &v).unwrap();
            }
            let mut backend = VectorBackend::Disk(Box::new(idx));
            // The heap planned, what was asked about it, and the rows read.
            let plan = |backend: &mut VectorBackend, label: &str, room: bool| {
                let asked = std::cell::RefCell::new(Vec::new());
                let heap = backend.plan_maintenance(label, |heap, files| {
                    asked.borrow_mut().push((heap, files));
                    room
                });
                let VectorBackend::Disk(i) = backend else {
                    unreachable!()
                };
                (heap, asked.into_inner(), i.consolidate_read_bytes())
            };
            let all = (ROWS * DIM * 4) as u64;
            // Nothing to keep yet: a graph from nothing, always from codes.
            assert_eq!(plan(&mut backend, "consolidate", false).1, []);
            let VectorBackend::Disk(i) = &mut backend else {
                unreachable!()
            };
            i.consolidate().unwrap().expect_clean();
            let (cached, question, read) = plan(&mut backend, "consolidate", true);
            assert_eq!((question, read), (vec![(cached, all)], all));
            let (coded, question, read) = plan(&mut backend, "consolidate", false);
            assert_eq!((question, read), (vec![(cached, all)], 0));
            assert!(coded >= cached);
            assert_eq!(plan(&mut backend, "consolidate", true).2, all);
            assert_eq!(plan(&mut backend, "flush", false).1, []);
        }

        /// Room that a new reading finds is taken at once, and a job refused
        /// asks for one reading, not more.
        #[tokio::test]
        async fn a_job_refused_for_memory_is_judged_again_on_a_new_reading() {
            #[derive(Debug, Default)]
            struct Cached {
                readings: std::sync::atomic::AtomicU64,
                freed: bool,
            }
            impl crate::memory::MemorySource for Cached {
                fn headroom(&self) -> crate::memory::Headroom {
                    let read = self.readings.load(Ordering::Acquire) > 0;
                    crate::memory::Headroom::Known(if read && self.freed { 1 << 40 } else { 1024 })
                }
                fn refresh(&self) {
                    self.readings.fetch_add(1, Ordering::AcqRel);
                }
            }

            for freed in [true, false] {
                let source = Arc::new(Cached {
                    freed,
                    ..Cached::default()
                });
                let governor = Arc::new(
                    crate::memory::MemoryGovernor::new(Arc::clone(&source) as _, None, Some(0))
                        .unwrap(),
                );
                let dir = TempDir::new().unwrap();
                let mut idx = DiskVamanaIndex::create_empty(dir.path(), 4, 64).unwrap();
                idx.set_auto_flush(false);
                idx.insert(1, &[1.0; 4]).unwrap();
                let backend = VectorBackend::Disk(Box::new(idx));
                let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                    "t",
                    Vindex::new_with_governor(backend, 1, governor),
                ));
                let before = source.readings.load(Ordering::Acquire);
                let outcome = off_thread_maintenance(
                    &arc,
                    "consolidate",
                    0,
                    |_| Ok(Some(())),
                    |()| Ok(()),
                    |_, ()| Ok(skeg_vector::FinishOutcome::Committed),
                )
                .await;
                let want = if freed {
                    MaintenanceOutcome::Ran
                } else {
                    MaintenanceOutcome::BudgetBusy
                };
                assert_eq!(outcome, want);
                if !freed {
                    assert_eq!(source.readings.load(Ordering::Acquire) - before, 1);
                }
            }
        }

        #[tokio::test]
        async fn maintenance_reserves_bytes_before_begin_and_releases_on_refusal() {
            #[derive(Debug)]
            struct FixedMemory(u64);
            impl crate::memory::MemorySource for FixedMemory {
                fn headroom(&self) -> crate::memory::Headroom {
                    crate::memory::Headroom::Known(self.0)
                }
            }

            let governor = Arc::new(
                crate::memory::MemoryGovernor::new(Arc::new(FixedMemory(1024)), None, Some(0))
                    .unwrap(),
            );
            let dir = TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(dir.path(), 4, 64).unwrap();
            idx.set_auto_flush(false);
            idx.insert(1, &[1.0; 4]).unwrap();
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new_with_governor(
                    VectorBackend::Disk(Box::new(idx)),
                    1,
                    Arc::clone(&governor),
                ),
            ));
            let began = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let mark = Arc::clone(&began);
            let outcome = off_thread_maintenance(
                &arc,
                "consolidate",
                0,
                move |_| {
                    mark.store(true, Ordering::Release);
                    Ok(Some(()))
                },
                |()| Ok(()),
                |_, ()| Ok(skeg_vector::FinishOutcome::Committed),
            )
            .await;

            assert_eq!(outcome, MaintenanceOutcome::BudgetBusy);
            assert!(
                !began.load(Ordering::Acquire),
                "begin allocated before admission"
            );
            let vector = arc.with_read(vector_share).await;
            assert_eq!(
                governor.reserved_bytes(),
                vector,
                "a refusal leaked a permit"
            );
        }

        #[tokio::test]
        async fn maintenance_byte_permit_survives_cancellation_and_is_raii_on_failure() {
            #[derive(Debug)]
            struct FixedMemory(u64);
            impl crate::memory::MemorySource for FixedMemory {
                fn headroom(&self) -> crate::memory::Headroom {
                    crate::memory::Headroom::Known(self.0)
                }
            }
            let governor = Arc::new(
                crate::memory::MemoryGovernor::new(
                    Arc::new(FixedMemory(256 * 1024 * 1024)),
                    None,
                    Some(0),
                )
                .unwrap(),
            );
            let dir = TempDir::new().unwrap();
            let mut idx = DiskVamanaIndex::create_empty(dir.path(), 4, 64).unwrap();
            idx.set_auto_flush(false);
            idx.insert(1, &[1.0; 4]).unwrap();
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new_with_governor(
                    VectorBackend::Disk(Box::new(idx)),
                    1,
                    Arc::clone(&governor),
                ),
            ));

            let vector = arc.with_read(vector_share).await;
            let in_build = Arc::clone(&governor);
            let failed = try_off_thread_maintenance(
                &arc,
                "consolidate",
                true,
                |_| Ok(Some(())),
                move |()| -> std::io::Result<()> {
                    assert!(
                        in_build.reserved_bytes() > vector,
                        "build ran without its byte permit"
                    );
                    Err(std::io::Error::other("injected failure"))
                },
                |_, ()| Ok(skeg_vector::FinishOutcome::Committed),
            )
            .await;
            assert!(failed.unwrap_err().contains("injected failure"));
            assert_eq!(
                governor.reserved_bytes(),
                vector,
                "failure leaked the byte permit"
            );

            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let task_arc = Arc::clone(&arc);
            let task = tokio::spawn(async move {
                try_off_thread_maintenance(
                    &task_arc,
                    "consolidate",
                    true,
                    |_| Ok(Some(())),
                    move |()| {
                        started_tx.send(()).unwrap();
                        release_rx
                            .recv_timeout(Duration::from_secs(5))
                            .map_err(std::io::Error::other)?;
                        Ok(())
                    },
                    |_, ()| Ok(skeg_vector::FinishOutcome::Committed),
                )
                .await
            });
            tokio::time::timeout(Duration::from_secs(5), started_rx)
                .await
                .expect("blocking build start deadline")
                .expect("blocking build started");
            task.abort();
            let _ = task.await;
            assert!(
                governor.reserved_bytes() > vector,
                "aborting the async waiter released a permit while spawn_blocking still ran"
            );
            release_tx.send(()).unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                while governor.reserved_bytes() != vector {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("blocking task released its byte permit");
        }

        #[tokio::test]
        async fn byte_busy_merge_does_not_consume_the_flush_turn() {
            #[derive(Debug)]
            struct FixedMemory(u64);
            impl crate::memory::MemorySource for FixedMemory {
                fn headroom(&self) -> crate::memory::Headroom {
                    crate::memory::Headroom::Known(self.0)
                }
            }

            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-byte-ladder");
            let mut idx = DiskVamanaIndex::create_empty(&vdir, 4, 64).unwrap();
            idx.set_auto_flush(false);
            for run in 0..RUNS_MERGE_TRIGGER {
                for row in 0..64_u64 {
                    let id = run as u64 * 64 + row;
                    idx.insert(id, &[id as f32; 4]).unwrap();
                }
                let job = idx.flush_begin().unwrap().unwrap();
                let built = job.build(&vdir).unwrap();
                idx.flush_finish(built).unwrap().expect_clean();
            }
            idx.insert(99_999, &[1.0; 4]).unwrap();
            let merge = idx.maintenance_working_set_bytes(MaintenanceKind::RunsMerge);
            let flush = idx.maintenance_working_set_bytes(MaintenanceKind::Flush);
            assert!(merge > flush, "test shape must separate the two estimates");
            // The index's own heap is charged when its lock is made; the
            // room past it is what the two jobs are judged by.
            let resident = idx.resident_bytes() as u64;
            let governor = Arc::new(
                crate::memory::MemoryGovernor::new(
                    Arc::new(FixedMemory(resident + flush + (merge - flush) / 2)),
                    None,
                    Some(0),
                )
                .unwrap(),
            );
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new_with_governor(
                    VectorBackend::Disk(Box::new(idx)),
                    1,
                    Arc::clone(&governor),
                ),
            ));

            maintenance_tick_at(&arc, &vdir, 0, false, 1).await;

            let g = arc.read();
            assert_eq!(
                g.backend.delta_len(),
                0,
                "flush never got its lower-rung turn"
            );
            assert_eq!(g.backend.run_count(), RUNS_MERGE_TRIGGER + 1);
            assert_eq!(governor.reserved_bytes(), vector_share(&g));
        }

        /// Rows whose flush does not fit whole leave a part at a time, and the
        /// round stops at the runs a merge takes.
        #[tokio::test]
        async fn a_flush_too_big_for_the_budget_goes_in_parts() {
            #[derive(Debug)]
            struct FixedMemory(u64);
            impl crate::memory::MemorySource for FixedMemory {
                fn headroom(&self) -> crate::memory::Headroom {
                    crate::memory::Headroom::Known(self.0)
                }
            }

            const ROWS: usize = 8 * FLUSH_ROWS;
            const DIM: usize = 64;
            let index = |vdir: &std::path::Path| {
                let mut idx = DiskVamanaIndex::create_empty(vdir, DIM, 64).unwrap();
                idx.set_auto_flush(false);
                for id in 0..ROWS as u64 {
                    let x = id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let v: Vec<f32> = (0..DIM)
                        .map(|d| (x.rotate_left(d as u32) >> 40) as f32 - 8e6)
                        .collect();
                    idx.insert(id, &v).unwrap();
                }
                idx
            };
            let entry = |idx: DiskVamanaIndex, room: u64| -> VectorEntry {
                let resident = idx.resident_bytes() as u64;
                let memory = Arc::new(FixedMemory(resident + room));
                let governor =
                    Arc::new(crate::memory::MemoryGovernor::new(memory, None, Some(0)).unwrap());
                let backend = VectorBackend::Disk(Box::new(idx));
                Arc::new(index_lock::IndexLock::new(
                    "t",
                    Vindex::new_with_governor(backend, 1, governor),
                ))
            };

            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-parts");
            let idx = index(&vdir);
            let backend = VectorBackend::Disk(Box::new(idx));
            let part = backend.maintenance_working_set_bytes("part-flush");
            let whole = backend.maintenance_working_set_bytes("flush");
            let small = backend.maintenance_working_set_bytes("small-flush");
            assert!(
                small < part && part < whole,
                "test shape must separate the estimates"
            );
            let VectorBackend::Disk(idx) = backend else {
                unreachable!()
            };
            let holds = idx.flush_working_set_bytes(FLUSH_ROWS, ROWS, 0);
            assert!(part >= holds + (8 << 20), "{part} for {holds}");

            // One byte short of the smallest part: nothing moves.
            let arc = entry(*idx, small - 1);
            assert_eq!(maintenance_tick(&arc, &vdir, 0, false).await, None);
            assert_eq!(arc.read().backend.delta_len(), ROWS);
            drop(arc);

            // One byte short of a part: smaller ones go, until a part fits.
            let mut idx = DiskVamanaIndex::open(&vdir).unwrap();
            idx.set_auto_flush(false);
            let arc = entry(idx, part - 1);
            assert_eq!(
                maintenance_tick(&arc, &vdir, 0, false).await,
                Some(Rung::Flush)
            );
            let left = arc.read().backend.delta_len();
            assert!(
                left < ROWS && (ROWS - left) % (FLUSH_ROWS / 4) == 0,
                "{left}"
            );
            assert!(left > ROWS - 4 * FLUSH_ROWS, "no small part among {left}");
            drop(arc);
            std::fs::remove_dir_all(&vdir).unwrap();
            drop(index(&vdir));

            // Room for a part and never for more: a merge's worth of parts.
            let mut idx = DiskVamanaIndex::open(&vdir).unwrap();
            idx.set_auto_flush(false);
            let room = part + part / 8;
            let arc = entry(idx, room);
            assert_eq!(
                maintenance_tick(&arc, &vdir, 0, false).await,
                Some(Rung::Flush)
            );
            let g = arc.read();
            let rest = g.backend.maintenance_working_set_bytes("flush");
            assert!(rest > room, "the rest fits whole: {rest} in {room}");
            assert_eq!(g.backend.run_count(), RUNS_MERGE_TRIGGER);
            assert_eq!(g.backend.run_rows(), RUNS_MERGE_TRIGGER * FLUSH_ROWS);
            assert_eq!(g.backend.run_rows() + g.backend.delta_len(), ROWS);
        }

        #[tokio::test]
        async fn a_failed_flush_build_does_not_block_every_later_flush() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-failed-flush");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                16,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            for id in 0u64..64 {
                idx.insert(id, &[id as f32; 16]).unwrap();
            }
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            let failed = try_off_thread_maintenance_with_abort(
                &arc,
                "flush",
                true,
                super::super::VectorBackend::flush_begin,
                |_job| -> std::io::Result<FlushBuilt> {
                    Err(std::io::Error::other("injected build failure"))
                },
                super::super::VectorBackend::flush_finish,
                |_| {},
            )
            .await;
            assert!(
                failed.unwrap_err().contains("injected build failure"),
                "the injected failure must reach the caller"
            );

            let retry = arc.write().backend.flush_begin().unwrap();
            assert!(
                retry.is_some(),
                "a build failure must return the staged delta so the next tick can retry"
            );
        }

        #[tokio::test]
        async fn a_failed_flush_finish_is_precommit_and_retryable() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-failed-finish");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                16,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            for id in 0u64..64 {
                idx.insert(id, &[id as f32; 16]).unwrap();
            }
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            // `compact_wal` creates this path as a file. A directory is an
            // inexpensive deterministic I/O failure after the run build, inside
            // finish, with no environment-specific failpoint machinery.
            std::fs::create_dir(vdir.join("delta.log.compact")).unwrap();
            let build_dir = vdir.clone();
            let failed = try_off_thread_maintenance_with_abort(
                &arc,
                "flush",
                true,
                super::super::VectorBackend::flush_begin,
                move |job| job.build(&build_dir),
                super::super::VectorBackend::flush_finish,
                |_| {},
            )
            .await;
            assert!(
                failed.unwrap_err().contains("finish failed"),
                "the injected finish failure must reach the caller"
            );

            let retry = arc.write().backend.flush_begin().unwrap();
            assert!(
                retry.is_some(),
                "a pre-commit finish failure must restore staging for a retry"
            );
        }

        /// A merge that COMMITS and then cannot unlink what it replaced is a
        /// merge that happened.
        ///
        /// `merge_runs_finish` marks the merged run durable and splices it in -
        /// that is the commit - and only then removes the old run directories.
        /// Propagating a failed removal with `?` would return an error, the
        /// caller would run the abort callback, and the ladder would count a
        /// failure: all of it over a merge that is already serving queries.
        ///
        /// The fault is targeted at the post-commit step alone: an old run's
        /// marker that is a directory cannot be unlinked, while everything
        /// before the commit touches other paths entirely.
        #[tokio::test]
        async fn a_merge_that_cannot_unlink_its_old_runs_still_counts_as_done() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-m");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                16,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            // Two runs, so there is a merge to do and an old directory to remove.
            for round in 0..2u64 {
                for id in 0..64u64 {
                    idx.insert(round * 1000 + id, &[id as f32; 16]).unwrap();
                }
                let built = idx.flush_begin().unwrap().unwrap().build(&vdir).unwrap();
                idx.flush_finish(built).unwrap().expect_clean();
            }
            assert_eq!(
                idx.run_count(),
                2,
                "the fixture must give the merge something"
            );
            let live_before = idx.len();

            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            let old_run = vdir.join("run-0");
            assert!(
                old_run.exists(),
                "the fixture must have an old run to unlink"
            );
            // Its marker swapped for a directory: the unlink fails for every
            // user, root included.
            let marker = old_run.join("run.ok");
            let saved = std::fs::read(&marker).unwrap();
            std::fs::remove_file(&marker).unwrap();
            std::fs::create_dir(&marker).unwrap();

            let build_dir = vdir.clone();
            let outcome = off_thread_maintenance(
                &arc,
                "runs-merge",
                0,
                super::super::VectorBackend::merge_runs_begin,
                move |job| job.build(&build_dir),
                super::super::VectorBackend::merge_runs_finish,
            )
            .await;
            std::fs::remove_dir(&marker).unwrap();
            std::fs::write(&marker, saved).unwrap();

            assert_eq!(
                outcome,
                MaintenanceOutcome::Ran,
                "a committed merge whose cleanup failed is not a failed merge"
            );
            let g = arc.read();
            assert_eq!(
                g.backend.run_count(),
                1,
                "and the merge really did take effect"
            );
            assert_eq!(g.backend.len(), live_before, "with every row still live");
        }

        /// The same rule for the fold, whose commit is the atomic CURRENT flip.
        ///
        /// Everything after `install_base_generation` used `?`, so a run directory
        /// that would not unlink turned a published generation into a reported
        /// failure - and `discard_runs` returned early, leaving those runs still
        /// listed in memory beside a base that had just folded them in.
        #[tokio::test]
        async fn a_fold_that_cannot_unlink_its_runs_still_counts_as_done() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-c");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                16,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            for id in 0..128u64 {
                idx.insert(id, &[id as f32; 16]).unwrap();
            }
            let built = idx.flush_begin().unwrap().unwrap().build(&vdir).unwrap();
            idx.flush_finish(built).unwrap().expect_clean();
            assert_eq!(idx.run_count(), 1);
            let live_before = idx.len();

            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            let marker = vdir.join("run-0").join("run.ok");
            let saved = std::fs::read(&marker).unwrap();
            std::fs::remove_file(&marker).unwrap();
            std::fs::create_dir(&marker).unwrap();

            let build_dir = vdir.clone();
            let outcome = off_thread_maintenance(
                &arc,
                "consolidate",
                0,
                super::super::VectorBackend::consolidate_begin,
                move |job| job.build(&build_dir),
                super::super::VectorBackend::consolidate_finish,
            )
            .await;
            std::fs::remove_dir(&marker).unwrap();
            std::fs::write(&marker, saved).unwrap();

            assert_eq!(
                outcome,
                MaintenanceOutcome::Ran,
                "a published generation whose cleanup failed is not a failed fold"
            );
            let g = arc.read();
            assert_eq!(
                g.backend.run_count(),
                0,
                "the run must be gone from the layer set even though its directory \
                 would not unlink: leaving it listed puts the pre-fold rows on top \
                 of the base that just folded them in"
            );
            assert_eq!(g.backend.len(), live_before, "with every row still live");
        }

        /// Two heavy jobs must not run on the same vindex at once. The engine's
        /// comments assumed it; nothing enforced it, so an explicit command could
        /// overlap the automatic loop on the same runs.
        #[tokio::test]
        async fn one_heavy_job_per_vindex() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-t");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                64,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            for id in 0u64..4000 {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));
            // Hold the vindex's heavy gate, as an in-flight job would.
            // Clone the handle, DROP the read lock, then acquire: exactly the
            // discipline the production path follows.
            let gate = Arc::clone(&arc.read().heavy);
            let held = gate.acquire_owned().await.unwrap();
            let d = vdir.clone();
            let outcome = off_thread_maintenance(
                &arc,
                "consolidate",
                0,
                super::super::VectorBackend::consolidate_begin,
                move |job| job.build(&d),
                super::super::VectorBackend::consolidate_finish,
            )
            .await;
            assert_eq!(
                outcome,
                MaintenanceOutcome::BudgetBusy,
                "a second heavy job started while one was in flight"
            );
            // A flush is NOT gated: it must still run alongside.
            {
                let mut g = arc.write();
                for id in 100_000u64..(100_000 + FLUSH_ROWS as u64 + 50) {
                    let v = tvec(id);
                    g.backend
                        .insert(id, &v, VectorVersion::LEGACY, PayloadRef::Unchanged)
                        .unwrap();
                }
            }
            let d = vdir.clone();
            let flushed = off_thread_maintenance(
                &arc,
                "flush",
                0,
                super::super::VectorBackend::flush_begin,
                move |job| job.build(&d),
                super::super::VectorBackend::flush_finish,
            )
            .await;
            assert_eq!(
                flushed,
                MaintenanceOutcome::Ran,
                "the flush queued behind a heavy job it is meant to coexist with"
            );
            drop(held);
        }

        #[test]
        fn a_quiet_index_schedules_nothing() {
            assert!(ladder_plan(&st(0, 0, 0, 0, 10_000), 4096).is_empty());
        }

        #[test]
        fn a_full_delta_flushes() {
            assert_eq!(
                ladder_plan(&st(5000, 0, 0, 0, 10_000), 4096),
                vec![Rung::Flush]
            );
        }

        #[test]
        fn wal_pressure_without_a_delta_does_not_plan_an_impossible_flush() {
            let mut s = st(0, 0, 0, 0, 10_000);
            s.wal_records = 5000;
            assert!(!ladder_plan(&s, 4096).contains(&Rung::Flush));
        }

        #[test]
        fn a_wal_past_what_a_reopen_needs_by_flush_rows_is_compacted() {
            for (wal, tombs, due) in [
                (4096, 0, true),
                (4095, 0, false),
                (5096, 1000, true),
                (5095, 1000, false),
                (5000, 5000, false),
            ] {
                let mut s = st(0, 0, 0, tombs, 10_000);
                s.wal_records = wal;
                assert_eq!(
                    ladder_plan(&s, 4096).contains(&Rung::CompactWal),
                    due,
                    "wal {wal}, tombs {tombs}"
                );
            }
        }

        #[test]
        fn a_delta_leaves_the_wal_to_the_flush() {
            let mut s = st(10, 0, 0, 0, 10_000);
            s.wal_records = 9000;
            assert_eq!(ladder_plan(&s, 4096), vec![Rung::Flush]);
        }

        #[test]
        fn the_flush_wins_the_tick_when_both_are_due() {
            // The flush is the cheapest rung and it bounds the RAM delta, so it
            // goes first - once.
            let plan = ladder_plan(&st(5000, 4, 4000, 0, 10_000), 4096);
            assert_eq!(plan.first(), Some(&Rung::Flush));
        }

        #[test]
        fn the_merge_goes_first_once_the_flush_has_already_won_a_tick() {
            // The anti-starvation rule: a permanently hot flush cannot hold the
            // tick forever while runs pile up. Measured cost of getting this
            // wrong: 0 -> 33 runs over ten turnovers, with recall falling
            // 0.9925 -> 0.7180 alongside (mechanism never isolated - see
            // `ladder_plan`).
            let mut s = st(5000, 4, 4000, 0, 10_000);
            s.flush_streak = 1;
            assert_eq!(ladder_plan(&s, 4096).first(), Some(&Rung::RunsMerge));
        }

        #[test]
        fn a_declined_merge_falls_through_to_the_flush() {
            // `NotNeeded` means the exact check found nothing worth rewriting.
            // The tick must not be consumed by a refusal - the flush is still due.
            let mut s = st(5000, 4, 4000, 0, 10_000);
            s.flush_streak = 1;
            assert_eq!(ladder_plan(&s, 4096), vec![Rung::RunsMerge, Rung::Flush]);
        }

        #[test]
        fn the_merge_is_never_planned_twice() {
            // A ladder with two runs-merge rungs would plan it twice. With a
            // due merge and a quiet delta it would try the merge, take the
            // refusal, fall past a flush that is not due, and reach a SECOND
            // runs-merge rung where `runs >= RUNS_MERGE_TRIGGER` is still
            // true - attempting the identical operation for the identical
            // refusal. That refusal is not cheap: `merge_runs_begin` builds the
            // whole survivor set, one hash insert per row of every run, before
            // it can decide there is nothing to do, holding the write lock
            // readers contend for.
            //
            // Swept, not spot-checked: no reachable state may plan it twice.
            for delta in [0, 100, 4095, 4096, 100_000] {
                for runs in 0..8 {
                    for tombs in [0, 1, 5000, 60_000] {
                        for base in [0, 4096, 100_000] {
                            for streak in [0u64, 1, 7] {
                                let mut s = st(delta, runs, runs * 4096, tombs, base);
                                s.flush_streak = streak;
                                let plan = ladder_plan(&s, 4096);
                                let n = plan.iter().filter(|r| **r == Rung::RunsMerge).count();
                                assert!(n <= 1, "{s:?} plans {n} merges: {plan:?}");
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn every_plan_is_free_of_repeats() {
            // The same argument as above, for every rung: a plan is an ordered set
            // of things to try, and trying one twice in a tick is always waste.
            for delta in [0, 4096, 50_000] {
                for runs in 0..6 {
                    for tombs in [0, 100, 30_000, 90_000] {
                        for base in [0, 4096, 100_000] {
                            let s = st(delta, runs, runs * 4096, tombs, base);
                            let plan = ladder_plan(&s, 4096);
                            let mut seen = plan.clone();
                            seen.sort_by_key(|r| format!("{r:?}"));
                            seen.dedup();
                            assert_eq!(seen.len(), plan.len(), "{s:?} repeats a rung: {plan:?}");
                        }
                    }
                }
            }
        }

        #[test]
        fn a_heavily_tombstoned_base_goes_to_the_fold_not_the_patch() {
            // Past roughly a quarter dead, delete-patch is in its measured losing
            // regime (0.3x at 40%). It fired at 61% during the demo repair before
            // this guard existed.
            let s = st(0, 0, 0, 70_000, 100_000);
            let plan = ladder_plan(&s, 4096);
            assert!(plan.contains(&Rung::Consolidate), "{plan:?}");
            assert!(!plan.contains(&Rung::DeletePatch), "{plan:?}");
        }

        #[test]
        fn a_lightly_tombstoned_base_takes_the_patch() {
            // The regime where reuse wins - measured 10.6x at 1% dead and 4.5x
            // at 3%, and the trigger sits at base/16 (6.25%), well inside it,
            // with the 25% ceiling above.
            //
            // Both edges pinned: 6% is BELOW the trigger, not above it.
            assert_eq!(
                ladder_plan(&st(0, 0, 0, 10_000, 100_000), 4096),
                vec![Rung::DeletePatch]
            );
            assert!(
                ladder_plan(&st(0, 0, 0, 6_000, 100_000), 4096).is_empty(),
                "6% dead is under the base/16 trigger: nothing is due"
            );
        }

        #[test]
        fn a_lone_dirty_run_is_still_offered_to_the_merge() {
            // Count OR mass: one run is not "four runs" however much garbage it
            // holds, and a lone fat dirty run sat untouched forever. Whether it is
            // dirty enough to rewrite is decided from the survivor set, not here.
            let s = st(0, 1, 4096, 10, 100_000);
            assert_eq!(ladder_plan(&s, 4096).first(), Some(&Rung::RunsMerge));
        }

        /// Sustained writes must not starve the runs-merge. Every rung of the
        /// ladder ends in `return`, so a permanently-hot flush would hold the
        /// tick forever while each flush quietly adds another run - measured on
        /// the churn gate as 0 -> 33 runs over ten turnovers, with recall
        /// falling from 0.9925 to 0.7180 alongside. (The MECHANISM of that fall
        /// is not isolated; stale-vector scoring explains it at least as well
        /// as a short beam. See `ladder_plan`.)
        ///
        /// Driven at a SMALL flush threshold. What matters is the sequence of
        /// decisions the ladder makes when both rungs are due, not the size of
        /// the work it schedules; at the production threshold the same test
        /// takes thirty-two minutes, and behind `#[ignore]` it would protect
        /// nothing at all.
        #[tokio::test]
        async fn sustained_writes_do_not_starve_the_runs_merge() {
            const SMALL_FLUSH: usize = 200;
            const DIM: usize = 16;
            // A cheap deterministic vector at the small dim this test uses: the
            // ladder's decision does not depend on the geometry, and the full
            // 64-dim `tvec` makes every round build a real graph.
            fn small(seed: u64) -> Vec<f32> {
                let mut s = (seed << 1) | 1;
                (0..DIM)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        (s % 1000) as f32 / 1000.0
                    })
                    .collect()
            }
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-t");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                DIM,
                32,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));
            // The churn shape: refill the delta past the threshold before every
            // tick, so the flush rung is permanently hot.
            let mut worst_runs = 0usize;
            let mut next_id = 0u64;
            for _ in 0..14 {
                {
                    let mut g = arc.write();
                    for _ in 0..(SMALL_FLUSH + 20) {
                        let v = small(next_id + 1);
                        g.backend
                            .insert(next_id, &v, VectorVersion::LEGACY, PayloadRef::Unchanged)
                            .unwrap();
                        next_id += 1;
                    }
                }
                maintenance_tick_at(&arc, &vdir, 0, false, SMALL_FLUSH).await;
                worst_runs = worst_runs.max(arc.read().backend.run_count());
            }
            // The bar is the ORDINARY trigger, not an emergency ceiling: the
            // damage measured on the churn gate happened at four runs per shard,
            // which is the trigger itself. A fix that only acts at a higher
            // ceiling would pass a test and fail the workload.
            assert!(
                worst_runs <= RUNS_MERGE_TRIGGER + 2,
                "runs reached {worst_runs}: the flush starved the merge again"
            );
        }

        /// A bounded key set can receive an unbounded number of updates.  The
        /// mutable-map cardinality then stops changing even though every update
        /// appends another full vector to `delta.log`.  Maintenance must be driven
        /// by that write debt as well as by the number of distinct rows.
        #[tokio::test]
        async fn bounded_cardinality_updates_are_flushed_by_wal_pressure() {
            const SMALL_FLUSH: usize = 20;
            const IDS: u64 = 10;
            const DIM: usize = 16;

            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-t");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                DIM,
                32,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            for mutation in 0u64..(SMALL_FLUSH as u64 * 2) {
                let id = mutation % IDS;
                idx.insert(id, &[mutation as f32; DIM]).unwrap();
            }
            assert_eq!(idx.delta_len(), IDS as usize, "setup is not bounded");
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            maintenance_tick_at(&arc, &vdir, 0, false, SMALL_FLUSH).await;

            assert_eq!(arc.read().backend.delta_len(), 0, "write debt was ignored");
            assert_eq!(
                arc.read().backend.run_count(),
                1,
                "flush did not publish a run"
            );
            assert_eq!(
                arc.read().backend.wal_records(),
                0,
                "flush did not compact the superseded WAL records"
            );

            // The bound is cyclic, not a one-shot cleanup: another wave over the
            // same ids must trip the same trigger and leave no append-only debt.
            {
                let mut index = arc.write();
                for mutation in 0u64..(SMALL_FLUSH as u64 * 2) {
                    let id = mutation % IDS;
                    index
                        .backend
                        .insert(
                            id,
                            &[(mutation + 100) as f32; DIM],
                            VectorVersion::LEGACY,
                            PayloadRef::Unchanged,
                        )
                        .unwrap();
                }
            }
            maintenance_tick_at(&arc, &vdir, 0, false, SMALL_FLUSH).await;
            assert_eq!(arc.read().backend.delta_len(), 0);
            assert_eq!(arc.read().backend.wal_records(), 0);
            assert_eq!(arc.read().backend.run_count(), 2);
        }

        #[tokio::test]
        async fn maintenance_tick_prefers_flush_then_consolidate() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-t");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                64,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            // The server drives the flush from its maintenance loop, so it turns
            // the inline auto-flush off; without this the delta drains itself and
            // the flush branch is never reached through `maintenance_tick`.
            idx.set_auto_flush(false);
            // Past FLUSH_ROWS, so flush outranks everything else this tick.
            for id in 0u64..(FLUSH_ROWS as u64 + 100) {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            // Flush wins even with `idle` set: it is first in the chain, and it
            // does not consolidate, so the tick reports false.
            let delta_before = arc.read().backend.delta_len();
            assert!(delta_before >= FLUSH_ROWS, "setup did not fill the delta");
            assert_eq!(
                maintenance_tick(&arc, &vdir, 0, true).await,
                Some(Rung::Flush),
                "the first tick over a full delta is a flush, and says so",
            );
            assert!(
                arc.read().backend.delta_len() < delta_before,
                "flush did not drain the delta",
            );

            // The flushed rows are now a run of 4196 against an empty base, so the
            // geometric trigger fires: run_rows >= base.max(IDLE_CONSOLIDATE_MIN).
            // It is the run size that decides, not idleness.
            //
            // Asserted as a DECISION first, which is what this test is named
            // for and the only part that is deterministic. Driving it through
            // `maintenance_tick` is not: the tick deliberately refuses to park
            // on the process-wide fold budget, so a concurrent test holding it
            // makes the tick skip. Retrying would be mitigation, not
            // determinism: a hundred retries over five seconds still fail about
            // one full-suite run in four.
            let state = {
                let g = arc.read();
                LsmState::of(&g.backend, g.flush_streak.load(Ordering::Relaxed), true)
            };
            assert_eq!(
                ladder_plan(&state, FLUSH_ROWS),
                vec![Rung::Consolidate],
                "a run past the geometric threshold must plan the fold: {state:?}"
            );

            // Then that the planned fold actually completes - WAITING for the
            // budget rather than skipping, since here there is no request path to
            // protect and no next tick to retry on.
            let d = vdir.clone();
            let ran = try_off_thread_maintenance(
                &arc,
                "consolidate",
                true,
                super::super::VectorBackend::consolidate_begin,
                move |job| job.build(&d),
                super::super::VectorBackend::consolidate_finish,
            )
            .await
            .expect("the fold must not fail");
            assert_eq!(ran, MaintenanceOutcome::Ran);
            assert_eq!(arc.read().backend.run_count(), 0, "runs did not fold");

            // Nothing left to do: quiet tick, no consolidate reported.
            assert_eq!(
                maintenance_tick(&arc, &vdir, 0, true).await,
                None,
                "a quiet tick must not report work",
            );
        }

        /// A quiet store with a little pending work must not rebuild itself.
        ///
        /// Folding whenever `idle && delta + run_rows >= 4096` would make a
        /// store that goes quiet with one flush behind it rebuild its whole
        /// base.
        /// The router's rung: only on a quiet store, and only with nothing else to do.
        #[test]
        fn the_ladder_builds_a_missing_router_last_and_only_when_quiet() {
            let state = |delta: usize, quiet: bool, wants_ivf: bool| maintenance::LsmState {
                delta,
                wal_records: delta,
                runs: 0,
                run_rows: 0,
                tombs: 0,
                base_dead: 0,
                base: 100_000,
                flush_streak: 0,
                quiet,
                wants_ivf,
                edges_outdated: false,
            };
            let plan = |s: &maintenance::LsmState| maintenance::ladder_plan(s, FLUSH_ROWS);
            assert_eq!(
                plan(&state(0, true, true)),
                vec![Rung::Ivf],
                "quiet, nothing else"
            );
            assert_eq!(plan(&state(0, false, true)), vec![], "still being written");
            assert_eq!(
                plan(&state(5, true, true)),
                vec![Rung::Flush],
                "a flush first"
            );
            assert_eq!(plan(&state(0, true, false)), vec![], "it has its router");
        }

        /// A router refused at open leaves the index serving without one, and
        /// a quiet store folds nothing: the ladder rebuilds it on its own, and
        /// the rebuilt sidecar replaces the refused one on disk.
        #[tokio::test]
        async fn a_quiet_store_rebuilds_a_router_it_refused_at_open() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-t");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                64,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            // At least the base size a router pays for itself at.
            for id in 0u64..50_000 {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
            idx.build_ivf(0, 2).unwrap().expect_clean();
            assert!(!idx.wants_ivf(), "the fixture has its router");
            drop(idx);
            // A centroid no kernel can score, its checksum right: header of 24
            // bytes, then the body's three counts, then the centroids.
            let path = match std::fs::read_to_string(vdir.join("CURRENT")) {
                Ok(slot) => vdir.join(format!("g{}", slot.trim())).join("ivf.bin"),
                Err(_) => vdir.join("ivf.bin"),
            };
            let mut bytes = std::fs::read(&path).unwrap();
            bytes[36..40].copy_from_slice(&f32::NAN.to_le_bytes());
            let end = bytes.len() - 4;
            let crc = crc32c::crc32c(&bytes[..end]);
            bytes[end..].copy_from_slice(&crc.to_le_bytes());
            std::fs::write(&path, &bytes).unwrap();
            let idx =
                DiskVamanaIndex::open_with_tier(&vdir, QuantKind::TurboQuant { bits: 2 }).unwrap();
            assert!(idx.wants_ivf(), "refused, so wanted");
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));
            let mut rebuilt = false;
            for _ in 0..4 {
                if maintenance_tick(&arc, &vdir, 0, true).await == Some(Rung::Ivf) {
                    rebuilt = true;
                    break;
                }
            }
            assert!(rebuilt, "a quiet store kept its fallback");
            assert!(
                !arc.with_read(|idx| idx.backend.wants_ivf()).await,
                "the router is not installed"
            );
            assert_ne!(
                std::fs::read(&path).unwrap(),
                bytes,
                "the refused sidecar is still on disk"
            );
            assert_eq!(
                maintenance_tick(&arc, &vdir, 0, true).await,
                None,
                "a quiet store with its router does work"
            );
        }

        /// That is O(live) work to tidy up a run, and on a large index it is
        /// minutes of it, triggered by nothing more than traffic stopping. A quiet
        /// store needs its runs not to pile up, which is what runs-merge is for.
        #[tokio::test]
        async fn an_idle_tick_does_not_rebuild_a_base_that_dwarfs_its_runs() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-t");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                64,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            // A base far larger than what follows it, so the geometric trigger
            // cannot fire and only an idle clause could.
            for id in 0u64..20_000 {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
            let base = idx.main_len();
            assert!(base >= 20_000, "base did not build: {base}");
            idx.set_auto_flush(false);
            // One flush worth of new rows: enough for an idle clause, nowhere
            // near the base.
            for id in 20_000u64..(20_000 + FLUSH_ROWS as u64 + 100) {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            // Flush first, as always.
            assert_eq!(
                maintenance_tick(&arc, &vdir, 0, true).await,
                Some(Rung::Flush)
            );
            // Then ticks until the store settles. None of them may fold. Read
            // from the tick itself: a process-wide counter would also count a
            // fold some other test ran meanwhile.
            for _ in 0..6 {
                assert_ne!(
                    maintenance_tick(&arc, &vdir, 0, true).await,
                    Some(Rung::Consolidate),
                    "an idle tick folded a base {} rows against {} run rows",
                    arc.read().backend.main_len(),
                    arc.read().backend.run_rows(),
                );
            }
        }

        /// Past a quarter of the base dead, the tick folds instead of patching.
        ///
        /// Delete-patch loses in that regime (0,3x at 40% in the L3 verdict) and
        /// during the demo repair it fired on a base 61% dead, which is how this
        /// guard was found missing. The geometric trigger only watches run growth,
        /// so without the heavy-dead arm nothing would ever reclaim such a base.
        #[tokio::test]
        async fn a_heavily_dead_base_folds_instead_of_patching() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-t");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                64,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            for id in 0u64..6_000 {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
            // Kill 40% of the base: well past the crossover, squarely in the
            // regime where patching loses.
            for id in 0u64..2_400 {
                idx.delete(id).unwrap();
            }
            idx.set_auto_flush(false);
            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            // The budget can make a single tick skip; retry as the shard loop
            // does, and keep every rung that ran. The verdict is read from
            // those, not from process-wide counters that a concurrent test's
            // fold or patch would move as well.
            let mut ran = Vec::new();
            for _ in 0..50 {
                if let Some(rung) = maintenance_tick(&arc, &vdir, 0, true).await {
                    ran.push(rung);
                    if rung == Rung::Consolidate {
                        break;
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            assert!(
                !ran.contains(&Rung::DeletePatch),
                "delete-patch ran on a 40%-dead base, its measured losing regime: {ran:?}"
            );
            assert!(
                ran.contains(&Rung::Consolidate),
                "nothing reclaimed the heavily-dead base: {ran:?}"
            );
        }

        #[tokio::test]
        async fn off_thread_maintenance_runs_merge_and_delete_patch() {
            let dir = TempDir::new().unwrap();
            let vdir = dir.path().join("vindex-t");
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                64,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            // A base of 5000 (one flush + consolidate), then 9000 more -> two runs.
            for id in 0u64..5000 {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            idx.consolidate().unwrap().expect_clean();
            let base_before = idx.main_len();
            for id in 5000u64..14000 {
                idx.insert(id, &tvec(id + 1)).unwrap();
            }
            assert!(
                idx.run_count() >= 2,
                "need >=2 runs, got {}",
                idx.run_count()
            );

            let arc: VectorEntry = Arc::new(index_lock::IndexLock::new(
                "t",
                Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
            ));

            // L2: runs fold into one.
            let mut ran = false;
            for _ in 0..100 {
                let d = vdir.clone();
                if off_thread_maintenance(
                    &arc,
                    "runs-merge",
                    0,
                    super::super::VectorBackend::merge_runs_begin,
                    move |job| job.build(&d),
                    super::super::VectorBackend::merge_runs_finish,
                )
                .await
                    == MaintenanceOutcome::Ran
                {
                    ran = true;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
            assert!(ran, "runs-merge ran");
            assert_eq!(arc.read().backend.run_count(), 1, "runs folded to one");
            assert!(
                arc.read().backend.get(42).unwrap().is_some(),
                "base id live"
            );

            // Delete a fifth of the base, then L3: dead base rows reclaimed in place.
            for id in 0u64..1000 {
                assert!(
                    arc.write()
                        .backend
                        .delete(id, VectorVersion::LEGACY)
                        .unwrap(),
                    "deleting a live base id"
                );
            }
            assert_eq!(arc.read().backend.tombstone_count(), 1000);
            let mut ran = false;
            for _ in 0..100 {
                let d = vdir.clone();
                if off_thread_maintenance(
                    &arc,
                    "delete-patch",
                    0,
                    super::super::VectorBackend::delete_patch_begin,
                    move |job| job.build(&d),
                    super::super::VectorBackend::delete_patch_finish,
                )
                .await
                    == MaintenanceOutcome::Ran
                {
                    ran = true;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
            assert!(ran, "delete-patch ran");
            assert_eq!(
                arc.read().backend.main_len(),
                base_before - 1000,
                "base shrank by the deletes"
            );
            assert!(
                arc.read().backend.get(0).unwrap().is_none(),
                "deleted id stays gone"
            );
            assert!(
                arc.read().backend.get(4999).unwrap().is_some(),
                "surviving base id live"
            );
            assert!(
                arc.read().backend.get(9000).unwrap().is_some(),
                "a run id still live"
            );
        }
    }
    // ── The fan-out verdicts, on the outcome model ──────────────────────

    fn dim() -> ShardError {
        ShardError::DimMismatch {
            index: "docs".into(),
            expected: 4,
            got: 3,
        }
    }

    fn absent() -> ShardError {
        ShardError::NotFound {
            index: "docs".into(),
        }
    }

    fn fan(outcomes: Vec<ShardOutcome>) -> FanOut {
        FanOut {
            index: "docs".into(),
            outcomes,
            identities: Vec::new(),
        }
    }

    fn identity(generation: u128, dim: u32) -> IndexIdentity {
        IndexIdentity {
            dim,
            kind: 2,
            disk: true,
            persistence: Persistence::Durable,
            l_search: 100,
            contract: None,
            incarnation: Incarnation::of(IndexGeneration::new(generation), LegacyForm::Of07),
        }
    }

    #[test]
    fn copies_whose_contracts_differ_are_not_one_index() {
        let code = QuantKind::TurboQuant { bits: 2 };
        let a = IndexIdentity {
            contract: Some(skeg_vector::contract::IndexContract::legacy_cosine(
                code, 100,
            )),
            ..identity(7, 8)
        };
        let mut c = a.contract.unwrap();
        c.rerank.mult += 1;
        let b = IndexIdentity {
            contract: Some(c),
            ..a
        };
        assert_eq!(a.agreement(&a), Agreement::Same);
        assert_eq!(a.agreement(&b), Agreement::Different);
    }

    /// A disk index with `rows` rows in its delta, in `vdir`, wrapped as an
    /// entry named `name`.
    fn disk_entry(vdir: &std::path::Path, name: &str, rows: u64) -> VectorEntry {
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            vdir,
            16,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        idx.set_auto_flush(false);
        for id in 0..rows {
            idx.insert(id, &[id as f32; 16]).unwrap();
        }
        Arc::new(index_lock::IndexLock::new(
            name,
            Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
        ))
    }

    /// A converted row or tombstone waits while the conversion's flush works
    /// on its index, and goes on once it is done; a flag left by a flush
    /// whose caller went is cleared by the next write, which then goes on.
    #[tokio::test]
    async fn a_converted_write_waits_out_the_conversion_s_flush_of_its_index() {
        let dir = tempfile::TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-cw");
        let arc = disk_entry(&vdir, "cw", 8);
        for row in [false, true] {
            let permit = crate::shard::maintenance::converted_flushes()
                .acquire()
                .await
                .unwrap();
            arc.read_async()
                .await
                .converted_flushing
                .store(true, Ordering::Release);
            let gate = {
                let (arc, vdir) = (Arc::clone(&arc), vdir.clone());
                tokio::spawn(async move {
                    crate::shard::maintenance::converted_write_gate(
                        &arc,
                        vdir.parent().unwrap(),
                        "cw",
                        0,
                        row,
                    )
                    .await
                })
            };
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            assert!(
                !gate.is_finished(),
                "row={row}: written while the flush works"
            );
            arc.read_async()
                .await
                .converted_flushing
                .store(false, Ordering::Release);
            drop(permit);
            gate.await.unwrap().unwrap();
        }
        arc.read_async()
            .await
            .converted_flushing
            .store(true, Ordering::Release);
        crate::shard::maintenance::converted_write_gate(
            &arc,
            vdir.parent().unwrap(),
            "cw",
            0,
            false,
        )
        .await
        .unwrap();
        assert!(
            !arc.read_async()
                .await
                .converted_flushing
                .load(Ordering::Acquire),
            "the stale flag is cleared"
        );
    }

    /// A VINDEX.DROP racing a maintenance job of the same index, through the
    /// server's real drop and the real off-thread maintenance path. The job is
    /// held at the start of its build with a stage hook of the engine.
    mod drop_during_maintenance {
        use super::*;
        use skeg_vector::failpoint::{BuildStage, stages};
        use std::path::PathBuf;
        use std::sync::mpsc;
        use std::time::Duration;

        const WAIT: Duration = Duration::from_secs(60);

        /// Hold the first build that starts under `vdir` until released.
        fn hold_build(vdir: &Path) -> (stages::Registered, mpsc::Receiver<()>, mpsc::Sender<()>) {
            let (reached_tx, reached_rx) = mpsc::channel();
            let (go_tx, go_rx) = mpsc::channel::<()>();
            let reached_tx = std::sync::Mutex::new(Some(reached_tx));
            let go_rx = std::sync::Mutex::new(go_rx);
            let hook = stages::on(vdir, move |stage, _| {
                if stage != BuildStage::StagingPrepared {
                    return;
                }
                let Some(tx) = reached_tx.lock().unwrap().take() else {
                    return;
                };
                tx.send(()).unwrap();
                go_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(WAIT)
                    .expect("the test never released the build");
            });
            (hook, reached_rx, go_tx)
        }

        fn files(dir: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
            let mut out = std::collections::BTreeMap::new();
            let mut stack = vec![dir.to_path_buf()];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(&d).unwrap() {
                    let p = e.unwrap().path();
                    if p.is_dir() {
                        stack.push(p);
                    } else {
                        out.insert(
                            p.strip_prefix(dir).unwrap().to_path_buf(),
                            std::fs::read(&p).unwrap(),
                        );
                    }
                }
            }
            out
        }

        struct Shard {
            dir: TempDir,
            vlog: VLog,
            vindexes: RwLock<VindexSet>,
            catalogue: RwLock<IdentityCatalogue>,
            quota: Arc<crate::quota::TenantVectorQuota>,
            governor: Arc<crate::memory::MemoryGovernor>,
        }

        impl Shard {
            async fn with(name: &str, rows: u64) -> (Self, VectorEntry) {
                let dir = TempDir::new().unwrap();
                let vlog = VLog::open(dir.path()).await.unwrap();
                let entry = disk_entry(&dir.path().join(format!("vindex-{name}")), name, rows);
                let catalogue: RwLock<IdentityCatalogue> = RwLock::new(HashMap::new());
                catalogue.write().insert(
                    name.to_owned(),
                    Cataloged::recovered(
                        name,
                        entry.read().identity(),
                        &crate::memory::MemoryGovernor::unlimited_for_tests(),
                    ),
                );
                persist_registry(dir.path(), &catalogue).unwrap();
                let vindexes: RwLock<VindexSet> =
                    RwLock::new(HashMap::from([(name.to_owned(), Arc::clone(&entry))]));
                let shard = Self {
                    dir,
                    vlog,
                    vindexes,
                    catalogue,
                    quota: Arc::new(crate::quota::TenantVectorQuota::new()),
                    governor: crate::memory::MemoryGovernor::unlimited_for_tests(),
                };
                (shard, entry)
            }

            fn vdir(&self, name: &str) -> PathBuf {
                self.dir.path().join(format!("vindex-{name}"))
            }

            async fn drop_index(&self, name: &str) -> Result<bool, String> {
                drop_vindex(
                    &self.vlog,
                    &self.vindexes,
                    &self.catalogue,
                    self.dir.path(),
                    &self.quota,
                    name,
                    0,
                    DropCredit::Fragment,
                    QuantKind::TurboQuant { bits: 2 },
                    false,
                    false,
                    false,
                    &self.governor,
                )
                .await
            }
        }

        /// A consolidate of `entry`, started now; its build is held by the
        /// caller's hook until released.
        fn consolidate(
            entry: &VectorEntry,
            vdir: PathBuf,
        ) -> tokio::task::JoinHandle<MaintenanceOutcome> {
            let entry = Arc::clone(entry);
            tokio::spawn(async move {
                off_thread_maintenance(
                    &entry,
                    "consolidate",
                    0,
                    super::super::VectorBackend::consolidate_begin,
                    move |job| job.build(&vdir),
                    super::super::VectorBackend::consolidate_finish,
                )
                .await
            })
        }

        async fn reached(rx: mpsc::Receiver<()>) {
            tokio::task::spawn_blocking(move || rx.recv_timeout(WAIT))
                .await
                .unwrap()
                .expect("the build never started");
        }

        /// The conversion's one flush lasts as long as its work: its caller
        /// cancelled while the build is held, no other conversion flush
        /// begins and no converted write of the index goes on until that
        /// build is done; then both do.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_cancelled_conversion_flush_keeps_the_one_flush_until_its_build_is_done() {
            let dir = tempfile::TempDir::new().unwrap();
            let (va, vb) = (dir.path().join("vindex-ca"), dir.path().join("vindex-cb"));
            let (a, b) = (disk_entry(&va, "ca", 64), disk_entry(&vb, "cb", 64));
            let (_hook, at_build, go) = hold_build(&va);
            let first = {
                let (a, va) = (Arc::clone(&a), va.clone());
                tokio::spawn(async move {
                    crate::shard::maintenance::converted_flush(&a, &va, 0, true, 1).await
                })
            };
            reached(at_build).await;
            first.abort();
            assert!(
                first.await.unwrap_err().is_cancelled(),
                "the caller was cancelled"
            );
            assert_eq!(
                crate::shard::maintenance::converted_flush(&b, &vb, 0, false, 1).await,
                MaintenanceOutcome::BudgetBusy,
                "a second conversion flush began beside a build still running"
            );
            let gate = {
                let (a, va) = (Arc::clone(&a), va.clone());
                tokio::spawn(async move {
                    crate::shard::maintenance::converted_write_gate(
                        &a,
                        va.parent().unwrap(),
                        "ca",
                        0,
                        false,
                    )
                    .await
                })
            };
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert!(
                !gate.is_finished(),
                "a converted write went on beside the running build"
            );
            go.send(()).unwrap();
            gate.await.unwrap().unwrap();
            assert_eq!(
                crate::shard::maintenance::converted_flush(&b, &vb, 0, true, 1).await,
                MaintenanceOutcome::Ran,
                "the next conversion flush runs once the build is done"
            );
        }

        /// DROP, then CREATE under the same name, while a consolidate of the
        /// dropped index is in its build. The old job must publish nothing:
        /// the new index's files stay as they are and it serves its own rows.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_job_of_a_dropped_index_publishes_nothing_into_the_recreated_one() {
            let (shard, old) = Shard::with("dc", 200).await;
            let vdir = shard.vdir("dc");
            let (_hook, at_build, go) = hold_build(&vdir);
            let job = consolidate(&old, vdir.clone());
            reached(at_build).await;

            assert!(
                shard.drop_index("dc").await.unwrap(),
                "the drop did not commit"
            );
            drop(old);
            let new = disk_entry(&vdir, "dc", 50);
            let recreated = files(&vdir);

            go.send(()).unwrap();
            let outcome = job.await.unwrap();
            assert_ne!(
                outcome,
                MaintenanceOutcome::Ran,
                "a job of the dropped index was installed"
            );
            assert_eq!(
                files(&vdir),
                recreated,
                "the old job changed the recreated index's files"
            );
            drop(new);
            let reopened = DiskVamanaIndex::open(&vdir).unwrap();
            let mut ids = reopened.live_ids();
            ids.sort_unstable();
            assert_eq!(
                ids,
                (0..50).collect::<Vec<u64>>(),
                "the recreated index serves other rows"
            );
        }

        /// A DROP whose registry commit fails changes nothing: the index stays
        /// resident and usable, and the job in flight completes normally.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_refused_drop_leaves_the_job_in_flight_to_complete() {
            let (shard, entry) = Shard::with("rf", 200).await;
            let vdir = shard.vdir("rf");
            let (_hook, at_build, go) = hold_build(&vdir);
            let job = consolidate(&entry, vdir.clone());
            reached(at_build).await;

            std::fs::write(
                shard
                    .dir
                    .path()
                    .join(super::super::registry::VINDEX_REGISTRY),
                b"not a registry",
            )
            .unwrap();
            assert!(
                shard.drop_index("rf").await.is_err(),
                "a drop whose commit failed reported success"
            );
            assert!(
                shard.vindexes.read().contains_key("rf"),
                "the refused drop took the index out"
            );

            go.send(()).unwrap();
            assert_eq!(
                job.await.unwrap(),
                MaintenanceOutcome::Ran,
                "the refused drop stopped the job"
            );
            assert_eq!(entry.read().backend.len(), 200);
        }

        /// The caller of a flush is cancelled while the flush builds - a
        /// request that timed out, a shard shutting down. The build still
        /// finishes on its blocking thread, and nobody is left to finish or
        /// abort it. The next flush must still run, and every write be served.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_cancelled_flush_does_not_block_the_next_one() {
            let (shard, entry) = Shard::with("cf", 200).await;
            let vdir = shard.vdir("cf");
            let flush = |entry: &VectorEntry, vdir: PathBuf| {
                let entry = Arc::clone(entry);
                tokio::spawn(async move {
                    try_off_thread_maintenance_with_abort(
                        &entry,
                        "flush",
                        false,
                        super::super::VectorBackend::flush_begin,
                        move |job| job.build(&vdir),
                        super::super::VectorBackend::flush_finish,
                        |_| {},
                    )
                    .await
                    .unwrap_or(MaintenanceOutcome::Failed)
                })
            };
            let (hook, at_build, go) = hold_build(&vdir);
            let first = flush(&entry, vdir.clone());
            reached(at_build).await;
            first.abort();
            assert!(first.await.unwrap_err().is_cancelled());
            go.send(()).unwrap();
            drop(hook);

            {
                let mut g = entry.write_async().await;
                let VectorBackend::Disk(idx) = &mut g.backend else {
                    unreachable!("a disk entry")
                };
                for id in 1000..1010u64 {
                    idx.insert(id, &[id as f32; 16]).unwrap();
                }
            }
            // The cancelled build finishes on its own thread; wait for the next
            // flush to run, with a deadline only so a stuck flush fails the test.
            let deadline = std::time::Instant::now() + WAIT;
            let mut outcome = MaintenanceOutcome::NotNeeded;
            while std::time::Instant::now() < deadline {
                outcome = flush(&entry, vdir.clone()).await.unwrap();
                if outcome == MaintenanceOutcome::Ran {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(
                outcome,
                MaintenanceOutcome::Ran,
                "the cancelled flush still holds the flush"
            );
            let mut ids = entry.read().backend.live_ids();
            ids.sort_unstable();
            let want: Vec<u64> = (0..200).chain(1000..1010).collect();
            assert_eq!(ids, want);
        }

        /// A committed DROP refuses the old job even when the directory could
        /// not be removed and still holds the old files.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_committed_drop_refuses_the_old_job_even_if_its_files_remain() {
            let (shard, old) = Shard::with("rm", 200).await;
            let vdir = shard.vdir("rm");
            let (_hook, at_build, go) = hold_build(&vdir);
            let job = consolidate(&old, vdir.clone());
            reached(at_build).await;

            crate::failpoint::arm_at(crate::failpoint::WriteFailpoint::DropDirRemove, "rm");
            assert!(
                shard.drop_index("rm").await.unwrap(),
                "the drop did not commit"
            );
            assert!(crate::failpoint::fired_at(
                crate::failpoint::WriteFailpoint::DropDirRemove,
                "rm"
            ));
            crate::failpoint::disarm_at(crate::failpoint::WriteFailpoint::DropDirRemove, "rm");
            let left = files(&vdir);

            go.send(()).unwrap();
            assert_ne!(
                job.await.unwrap(),
                MaintenanceOutcome::Ran,
                "a job of the dropped index was installed"
            );
            assert_eq!(
                files(&vdir),
                left,
                "the old job changed the orphaned directory"
            );
        }
    }

    /// A thread that takes the entry's write lock, blocking, the way a
    /// search walk on the pool does, and holds it until told to let go.
    /// Returns once the lock is held.
    fn hold_the_lock(arc: &VectorEntry) -> std::sync::mpsc::Sender<()> {
        let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let arc = Arc::clone(arc);
        std::thread::spawn(move || {
            let guard = arc.write();
            held_tx.send(()).unwrap();
            let _ = release_rx.recv();
            drop(guard);
        });
        held_rx.recv().unwrap();
        release_tx
    }

    /// A job on a shard-like runtime: single-threaded and driven by its own
    /// thread, like the worker's. A job that blocks that thread is seen
    /// from the outside as a runtime that no longer runs anything, which is
    /// the failure these tests exist to catch, reported as a failure rather
    /// than as a hang. (`Runtime::block_on` on the owning thread, not
    /// `Handle::block_on` from elsewhere: only the former drives the timers
    /// a current-thread runtime's asynchronous acquisitions wait on.)
    struct ShardLikeJob<T> {
        handle: tokio::runtime::Handle,
        done: std::sync::mpsc::Receiver<T>,
    }

    impl<T: Send + 'static> ShardLikeJob<T> {
        fn run<F>(job: F) -> Self
        where
            F: std::future::Future<Output = T> + Send + 'static,
        {
            let (tx, done) = std::sync::mpsc::channel();
            let (handle_tx, handle_rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                handle_tx.send(rt.handle().clone()).unwrap();
                let _ = tx.send(rt.block_on(job));
            });
            Self {
                handle: handle_rx.recv().unwrap(),
                done,
            }
        }

        /// Proof that the runtime is free while the job waits: a task
        /// spawned on it runs, and the job has not finished.
        ///
        /// The wait is generous on purpose. A blocked runtime never runs
        /// the task, whatever the bound, so a long one costs nothing in
        /// the failing case and keeps the passing case from turning red
        /// on a loaded machine (a 500 ms bound failed under the full
        /// suite).
        fn runtime_is_free(&self) {
            let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let flag = Arc::clone(&ran);
            self.handle.spawn(async move {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while !ran.load(std::sync::atomic::Ordering::Relaxed) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the runtime ran nothing while the job waited on the lock: it is blocked"
                );
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(
                self.done
                    .recv_timeout(std::time::Duration::from_millis(50))
                    .is_err(),
                "the job waited for the lock"
            );
        }

        /// The job's result, or a failure if it does not arrive: a job
        /// that blocked the runtime it was given must report as a failing
        /// test and not as a suite that never ends.
        fn finish(self) -> T {
            self.done
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the job finished; a timeout here means its runtime was blocked")
        }
    }

    #[test]
    fn maintenance_waits_for_a_held_lock_without_stopping_the_runtime() {
        // Every lock the off-thread maintenance takes on the runtime -
        // begin, finish, abort - is taken asynchronously. A blocking
        // acquisition, with a search walk holding the index's write lock
        // on the pool, would park the shard's single thread behind it and
        // every request on the shard with it. A thread holding the lock
        // the way a walk does keeps only the job waiting, and the runtime
        // keeps running.
        let dir = TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-mw");
        let arc = disk_entry(&vdir, "mw", 64);
        static BUDGET: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);

        // begin: the lock is held before the job starts.
        let release = hold_the_lock(&arc);
        let job = {
            let arc = Arc::clone(&arc);
            let d = vdir.clone();
            ShardLikeJob::run(async move {
                try_off_thread_maintenance_with_abort_and_budget(
                    &arc,
                    "flush",
                    true,
                    super::VectorBackend::flush_begin,
                    move |job| job.build(&d),
                    super::VectorBackend::flush_finish,
                    |_| {},
                    &BUDGET,
                )
                .await
            })
        };
        job.runtime_is_free();
        release.send(()).unwrap();
        assert_eq!(job.finish().unwrap(), MaintenanceOutcome::Ran);

        // finish: the lock is taken while the build runs off-thread, so
        // the swap at the end has to wait for it.
        {
            let mut g = arc.write();
            for id in 0..64 {
                g.backend
                    .insert(
                        10_000 + id,
                        &[id as f32; 16],
                        VectorVersion::LEGACY,
                        PayloadRef::Unchanged,
                    )
                    .unwrap();
            }
        }
        let (building_tx, building_rx) = std::sync::mpsc::channel::<()>();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let job = {
            let arc = Arc::clone(&arc);
            let d = vdir.clone();
            ShardLikeJob::run(async move {
                try_off_thread_maintenance_with_abort_and_budget(
                    &arc,
                    "flush",
                    true,
                    super::VectorBackend::flush_begin,
                    move |job| {
                        building_tx.send(()).unwrap();
                        let _ = go_rx.recv();
                        job.build(&d)
                    },
                    super::VectorBackend::flush_finish,
                    |_| {},
                    &BUDGET,
                )
                .await
            })
        };
        building_rx.recv().unwrap();
        let release = hold_the_lock(&arc);
        go_tx.send(()).unwrap();
        job.runtime_is_free();
        release.send(()).unwrap();
        assert_eq!(job.finish().unwrap(), MaintenanceOutcome::Ran);

        // abort: the build fails while the lock is held; the undo waits.
        {
            let mut g = arc.write();
            for id in 0..64 {
                g.backend
                    .insert(
                        20_000 + id,
                        &[id as f32; 16],
                        VectorVersion::LEGACY,
                        PayloadRef::Unchanged,
                    )
                    .unwrap();
            }
        }
        let (building_tx, building_rx) = std::sync::mpsc::channel::<()>();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let aborted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let job = {
            let arc = Arc::clone(&arc);
            let aborted = Arc::clone(&aborted);
            ShardLikeJob::run(async move {
                try_off_thread_maintenance_with_abort_and_budget(
                    &arc,
                    "flush",
                    true,
                    super::VectorBackend::flush_begin,
                    move |_job| {
                        building_tx.send(()).unwrap();
                        let _ = go_rx.recv();
                        Err::<skeg_vector::FlushBuilt, _>(std::io::Error::other("no disk"))
                    },
                    super::VectorBackend::flush_finish,
                    move |_| aborted.store(true, std::sync::atomic::Ordering::Relaxed),
                    &BUDGET,
                )
                .await
            })
        };
        building_rx.recv().unwrap();
        let release = hold_the_lock(&arc);
        go_tx.send(()).unwrap();
        job.runtime_is_free();
        release.send(()).unwrap();
        let outcome = job.finish();
        assert!(outcome.is_err(), "{outcome:?}");
        assert!(
            aborted.load(std::sync::atomic::Ordering::Relaxed),
            "the abort ran once the lock was free"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn the_sweep_waits_for_a_walk_taken_after_its_delta_read() {
        // The sweep reads the delta length and then ticks; a walk can take
        // the lock in between. The tick's acquisitions are asynchronous, so
        // the sweep waits for the walk and the runtime goes on serving.
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };
        let dir = TempDir::new().unwrap();
        let vindexes: Arc<RwLock<VindexSet>> = Arc::new(RwLock::new(HashMap::new()));
        // Few rows: the tick this sweep runs must be short, or the test
        // measures a flush competing with the rest of the suite for the
        // CPU rather than the wait it is about. The first acquisition the
        // tick makes - the one this test is for - happens whatever the
        // delta holds.
        let arc = disk_entry(&dir.path().join("vindex-sw"), "sw", 64);
        vindexes.write().insert("sw".to_owned(), Arc::clone(&arc));
        arm_search_gate_at(SearchFailpoint::SweepBeforeTheTick, "sw");
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let sweeping = {
                    let vindexes = Arc::clone(&vindexes);
                    let dir = dir.path().to_path_buf();
                    tokio::task::spawn_local(async move {
                        let mut prev = HashMap::new();
                        worker::idle_maintenance_sweep(&vindexes, &dir, 0, &mut prev).await;
                    })
                };
                wait_search_reached(SearchFailpoint::SweepBeforeTheTick, "sw").await;
                let release = hold_the_lock(&arc);
                release_search_gate_at(SearchFailpoint::SweepBeforeTheTick, "sw");
                // The sweep is now in its tick, waiting for the lock; the
                // runtime is not. The bound is generous: a blocked runtime
                // never runs the task, whatever the bound, and a tight one
                // goes red on a loaded machine instead of on a defect.
                let other = tokio::task::spawn_local(async { 7 });
                let got = tokio::time::timeout(std::time::Duration::from_secs(30), other)
                    .await
                    .expect("the runtime ran another task while the sweep waited")
                    .unwrap();
                assert_eq!(got, 7);
                assert!(!sweeping.is_finished(), "the sweep waited for the walk");
                release.send(()).unwrap();
                tokio::time::timeout(std::time::Duration::from_secs(120), sweeping)
                    .await
                    .expect("the sweep completed once the walk let go")
                    .unwrap();
            })
            .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_mirror_is_read_as_one_release_never_a_mix() {
        // The mirror is two numbers. A reader must never take the bytes of
        // one release with the rows of another, and must never wait to be
        // sure of it: the publish fills the cell that is not live and names
        // it last, so a reader caught in between takes the previous
        // complete pair and goes on.
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };
        let dir = TempDir::new().unwrap();
        let arc = disk_entry(&dir.path().join("vindex-mx"), "mx", 8);
        let before = arc.snapshot();
        arm_search_gate_at(SearchFailpoint::PublishHoldsHalfTheMirror, "mx");
        let writer = {
            let arc = Arc::clone(&arc);
            std::thread::spawn(move || {
                let mut g = arc.write();
                for id in 100..140u64 {
                    g.backend
                        .insert(
                            id,
                            &[id as f32; 16],
                            VectorVersion::LEGACY,
                            PayloadRef::Unchanged,
                        )
                        .unwrap();
                }
                drop(g); // publishes, and parks with the new cell filled
            })
        };
        wait_search_reached(SearchFailpoint::PublishHoldsHalfTheMirror, "mx").await;
        let during = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            tokio::task::spawn_blocking({
                let arc = Arc::clone(&arc);
                move || arc.snapshot()
            }),
        )
        .await
        .expect("a reader inside the publish window answers without waiting")
        .unwrap();
        assert_eq!(during, before, "and what it answers is the previous pair");
        release_search_gate_at(SearchFailpoint::PublishHoldsHalfTheMirror, "mx");
        writer.join().unwrap();
        let after = arc.snapshot();
        assert_eq!(after.vectors, before.vectors + 40);
        assert!(after.resident_bytes > before.resident_bytes);
    }

    #[tokio::test]
    async fn the_idle_sweep_holds_one_entry_at_a_time() {
        // An eviction succeeds only when no clone of the entry is held, so
        // a sweep holding every entry for its whole duration - a
        // consolidate on one index is minutes - would make every index on
        // the shard unevictable meanwhile. Waiting on index "a", the sweep
        // holds a clone of "a" and of nothing else.
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };
        let dir = TempDir::new().unwrap();
        let vindexes: Arc<RwLock<VindexSet>> = Arc::new(RwLock::new(HashMap::new()));
        for name in ["sweep-a", "sweep-b"] {
            let vdir = dir.path().join(format!("vindex-{name}"));
            let mut idx = DiskVamanaIndex::create_empty_with_tier(
                &vdir,
                16,
                64,
                QuantKind::TurboQuant { bits: 2 },
            )
            .unwrap();
            idx.set_auto_flush(false);
            for id in 0..8u64 {
                idx.insert(id, &[id as f32; 16]).unwrap();
            }
            vindexes.write().insert(
                name.to_owned(),
                Arc::new(index_lock::IndexLock::new(
                    "t",
                    Vindex::new(VectorBackend::Disk(Box::new(idx)), 4),
                )),
            );
        }
        let entry = |name: &str| vindexes.read().get(name).cloned().unwrap();
        let (a, b) = (entry("sweep-a"), entry("sweep-b"));
        // The map's reference and this test's: two each, before the sweep.
        assert_eq!(Arc::strong_count(&a), 2);
        assert_eq!(Arc::strong_count(&b), 2);
        arm_search_gate_at(SearchFailpoint::SweepHoldsTheEntry, "sweep-a");
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let sweeping = {
                    let vindexes = Arc::clone(&vindexes);
                    let dir = dir.path().to_path_buf();
                    tokio::task::spawn_local(async move {
                        let mut prev = HashMap::new();
                        worker::idle_maintenance_sweep(&vindexes, &dir, 0, &mut prev).await;
                    })
                };
                wait_search_reached(SearchFailpoint::SweepHoldsTheEntry, "sweep-a").await;
                assert_eq!(
                    Arc::strong_count(&a),
                    3,
                    "the sweep holds the entry it is on"
                );
                assert_eq!(
                    Arc::strong_count(&b),
                    2,
                    "and no other: an eviction of it would succeed"
                );
                release_search_gate_at(SearchFailpoint::SweepHoldsTheEntry, "sweep-a");
                sweeping.await.unwrap();
            })
            .await;
        assert_eq!(Arc::strong_count(&a), 2, "the sweep let go of everything");
        assert_eq!(Arc::strong_count(&b), 2);
    }

    #[test]
    fn many_waiters_wait_to_be_woken_rather_than_poll() {
        // An asynchronous acquisition waits to be told of the release; it
        // does not poll for it. The difference is invisible in a test that
        // only checks the lock is eventually taken, and very visible in
        // production: with a thousand requests in flight on a contended
        // index, a one-millisecond poll is a million timers a second. Each
        // waiter here should go round its loop about once - it registers
        // for the notification before it tries, so the release cannot slip
        // between the two - and the runtime must stay responsive while
        // they wait.
        const WAITERS: usize = 64;
        let dir = TempDir::new().unwrap();
        let arc = disk_entry(&dir.path().join("vindex-wt"), "wt", 8);
        let release = hold_the_lock(&arc);
        let heartbeats = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let job = ShardLikeJob::run({
            let arc = Arc::clone(&arc);
            let heartbeats = Arc::clone(&heartbeats);
            async move {
                let beating = tokio::spawn(async move {
                    loop {
                        heartbeats.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    }
                });
                let mut waiters = tokio::task::JoinSet::new();
                for _ in 0..WAITERS {
                    let arc = Arc::clone(&arc);
                    waiters.spawn(async move {
                        let g = arc.read_async().await;
                        g.backend.len()
                    });
                }
                let mut got = 0;
                while let Some(done) = waiters.join_next().await {
                    assert_eq!(done.unwrap(), 8);
                    got += 1;
                }
                beating.abort();
                (got, arc.contended_rounds())
            }
        });
        // Let them pile up on the lock, then let go.
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(
            heartbeats.load(std::sync::atomic::Ordering::Relaxed) > 5,
            "the runtime kept running while its tasks waited for the lock"
        );
        release.send(()).unwrap();
        let (got, rounds) = job.finish();
        assert_eq!(got, WAITERS, "every waiter got the lock");
        // One round each is the wait working. A poll over those 300 ms
        // would be ~300 rounds per waiter.
        assert!(
            rounds <= (WAITERS * 3) as u64,
            "waiters polled instead of waiting: {rounds} rounds for {WAITERS} waiters"
        );
    }

    #[test]
    fn a_registry_rewrite_does_not_wait_on_a_walk() {
        // CREATE and DROP rewrite the registry, which names every index the
        // shard holds. Reading those names off the indexes themselves would
        // take each one's lock, on the shard's runtime, under the resident
        // map's lock: a walk on ANY index would stop the shard, including
        // its KV. The registry is written from the identity catalogue,
        // which carries the same fields and no lock.
        let dir = TempDir::new().unwrap();
        let held = disk_entry(&dir.path().join("vindex-held"), "held", 8);
        let catalogue: Arc<RwLock<IdentityCatalogue>> = Arc::new(RwLock::new(HashMap::new()));
        catalogue.write().insert(
            "held".to_owned(),
            Cataloged::recovered(
                "held",
                held.read().identity(),
                &crate::memory::MemoryGovernor::unlimited_for_tests(),
            ),
        );
        // A walk on "held" keeps its lock for its whole duration.
        let release = hold_the_lock(&held);
        let writing = ShardLikeJob::run({
            let catalogue = Arc::clone(&catalogue);
            let dir = dir.path().to_path_buf();
            async move {
                let wrote = persist_registry(&dir, &catalogue);
                let kv = tokio::spawn(async { 7 }).await.unwrap();
                (wrote.is_ok(), kv)
            }
        });
        let (wrote, kv) = writing.finish();
        assert!(wrote, "the rewrite completed while the index was in use");
        assert_eq!(kv, 7, "and the runtime went on serving");
        release.send(()).unwrap();
        let listed = read_registry(dir.path()).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "held");
        assert_eq!(listed[0].dim, 16);
    }

    #[test]
    fn a_cell_refilled_under_a_reader_is_never_read_as_a_pair() {
        // The mirror's cells are reused. A reader that took one field of a
        // cell, was suspended, and came back after that cell had been
        // filled again would return the bytes of one release with the rows
        // of another - a pair that never existed. The reader is waiting
        // here between its two fields while the ring turns all the way
        // round, refilling the very cell it chose.
        use crate::failpoint::{SearchFailpoint, arm_search_gate_at, release_search_gate_at};
        let dir = TempDir::new().unwrap();
        let arc = disk_entry(&dir.path().join("vindex-aba"), "aba", 8);
        let first = arc.snapshot();
        assert_eq!(first.vectors, 8);
        arm_search_gate_at(SearchFailpoint::ReaderHoldsHalfTheMirror, "aba");
        let reading = {
            let arc = Arc::clone(&arc);
            std::thread::spawn(move || arc.snapshot())
        };
        crate::failpoint::wait_search_reached_blocking(
            SearchFailpoint::ReaderHoldsHalfTheMirror,
            "aba",
        );
        // Enough publishes to bring the ring round to the reader's cell
        // and past it, each one a real mutation of the index.
        for id in 100..108u64 {
            let mut g = arc.write();
            g.backend
                .insert(
                    id,
                    &[id as f32; 16],
                    VectorVersion::LEGACY,
                    PayloadRef::Unchanged,
                )
                .unwrap();
        }
        release_search_gate_at(SearchFailpoint::ReaderHoldsHalfTheMirror, "aba");
        let got = reading.join().unwrap();
        let after = arc.snapshot();
        assert_eq!(after.vectors, 16, "eight publishes landed");
        // Whatever it returns is a pair that was published together: the
        // one it started on, or one of the ones that landed meanwhile.
        assert!(
            got == first || got == after,
            "a pair that was never published: {got:?} (before {first:?}, after {after:?})"
        );
        let mixed = |bytes: &index_lock::ResidentSnapshot, rows: &index_lock::ResidentSnapshot| {
            got.resident_bytes == bytes.resident_bytes && got.vectors == rows.vectors
        };
        assert!(
            !mixed(&after, &first) && !mixed(&first, &after),
            "the bytes of one release with the rows of another: {got:?}"
        );
    }

    #[test]
    fn a_publish_in_flight_does_not_stop_the_shards_runtime() {
        // The index stats and SKEG.STATS read the mirror synchronously, on
        // the shard's single-threaded runtime. A reader that waited for a
        // publish in flight would hold that thread for as long as the
        // publishing thread stays descheduled, taking KV down with it.
        use crate::failpoint::{
            SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
        };
        let dir = TempDir::new().unwrap();
        let arc = disk_entry(&dir.path().join("vindex-rt"), "rt", 8);
        arm_search_gate_at(SearchFailpoint::PublishHoldsHalfTheMirror, "rt");
        let writer = {
            let arc = Arc::clone(&arc);
            std::thread::spawn(move || {
                let mut g = arc.write();
                g.backend
                    .insert(
                        999,
                        &[1.0f32; 16],
                        VectorVersion::LEGACY,
                        PayloadRef::Unchanged,
                    )
                    .unwrap();
                drop(g);
            })
        };
        // Everything below runs on one shard-like runtime: the read of the
        // mirror while the publish is waiting, then a task standing in for a
        // KV request. Both must complete.
        let reading = ShardLikeJob::run({
            let arc = Arc::clone(&arc);
            async move {
                wait_search_reached(SearchFailpoint::PublishHoldsHalfTheMirror, "rt").await;
                let snapshot = arc.snapshot();
                let kv = tokio::spawn(async { 7 }).await.unwrap();
                (snapshot, kv)
            }
        });
        let (snapshot, kv) = reading.finish();
        assert_eq!(
            kv, 7,
            "the runtime went on serving while the publish was waiting"
        );
        assert_eq!(
            snapshot.vectors, 8,
            "the reader took the pair from before the publish"
        );
        release_search_gate_at(SearchFailpoint::PublishHoldsHalfTheMirror, "rt");
        writer.join().unwrap();
        assert_eq!(arc.snapshot().vectors, 9);
    }

    #[test]
    fn the_index_verdict_compares_the_copies_identities() {
        // The identities the shards answer with are
        // compared whether the search was routed or not, and a copy taken
        // on trust that names no incarnation cannot be certified.
        let mut same = FanOut::new("docs");
        same.served_as(identity(7, 8));
        same.serviceable(identity(7, 8));
        assert!(same.verdict_index_op().is_ok());

        let mut generations = FanOut::new("docs");
        generations.served_as(identity(7, 8));
        generations.served_as(identity(8, 8));
        assert!(matches!(
            generations.verdict_index_op(),
            Err(ShardError::IndexInconsistent { .. })
        ));

        let mut dims = FanOut::new("docs");
        dims.served_as(identity(7, 8));
        dims.serviceable(identity(7, 16));
        assert!(matches!(
            dims.verdict_index_op(),
            Err(ShardError::IndexInconsistent { .. })
        ));

        // Legacy on both, all searched: nothing certifies them as one
        // index, so they are not merged as one.
        let mut legacy_fan_out = FanOut::new("docs");
        legacy_fan_out.served_as(identity(0, 8));
        legacy_fan_out.served_as(identity(0, 8));
        assert!(matches!(
            legacy_fan_out.verdict_index_op(),
            Err(ShardError::IndexPredatesGenerations { .. })
        ));

        // One legacy copy alone: nothing to compare it with.
        let mut legacy_alone = FanOut::new("docs");
        legacy_alone.served_as(identity(0, 8));
        assert!(legacy_alone.verdict_index_op().is_ok());

        // Legacy on both, one taken on trust: refused.
        let mut legacy_routed = FanOut::new("docs");
        legacy_routed.served_as(identity(0, 8));
        legacy_routed.serviceable(identity(0, 8));
        assert!(matches!(
            legacy_routed.verdict_index_op(),
            Err(ShardError::IndexPredatesGenerations { .. })
        ));

        // Legacy on one, a generation on the other: one of them was
        // re-created, two indexes.
        let mut mixed = FanOut::new("docs");
        mixed.served_as(identity(0, 8));
        mixed.served_as(identity(7, 8));
        assert!(matches!(
            mixed.verdict_index_op(),
            Err(ShardError::IndexInconsistent { .. })
        ));

        // Two legacy copies, and the served one refused the request for the
        // client's reasons: the index's fault still ranks first, as every
        // server fault does over a refusal.
        let mut legacy_refused = FanOut::new("docs");
        legacy_refused.refused_as(
            ShardError::DimMismatch {
                index: "docs".into(),
                expected: 8,
                got: 3,
            },
            identity(0, 8),
        );
        legacy_refused.serviceable(identity(0, 8));
        assert!(matches!(
            legacy_refused.verdict_index_op(),
            Err(ShardError::IndexPredatesGenerations { .. })
        ));

        // A fault the shards reported still ranks first.
        let mut faulted = FanOut::new("docs");
        faulted.served_as(identity(7, 8));
        faulted.serviceable(identity(8, 8));
        faulted.failed(ShardError::IndexUnreadable {
            index: "docs".into(),
        });
        assert!(matches!(
            faulted.verdict_index_op(),
            Err(ShardError::IndexUnreadable { .. })
        ));
    }

    #[test]
    fn the_index_verdict_follows_presence_then_refusals() {
        use ShardOutcome::{Absent, Fault, Refused, Served, Serviceable};
        // A refusal proves presence: absent + refused is incomplete, not
        // the refusal .
        assert!(matches!(
            fan(vec![Absent, Refused(dim())]).verdict_index_op(),
            Err(ShardError::IndexIncomplete { held: 1, of: 2, .. })
        ));
        assert!(matches!(
            fan(vec![Refused(ShardError::Busy), Absent]).verdict_index_op(),
            Err(ShardError::IndexIncomplete { held: 1, of: 2, .. })
        ));
        // A probe's Serviceable counts as presence too.
        assert!(matches!(
            fan(vec![Serviceable, Absent]).verdict_index_op(),
            Err(ShardError::IndexIncomplete { held: 1, of: 2, .. })
        ));
        // ... but not as having run the request: a serviceable shard cannot
        // disagree with the one that refused .
        assert!(matches!(
            fan(vec![Serviceable, Refused(dim())]).verdict_index_op(),
            Err(ShardError::DimMismatch {
                expected: 4,
                got: 3,
                ..
            })
        ));
        // Coherence is a comparison of values, not of text: two different
        // refusals that print alike still disagree .
        let alike = ShardError::InvalidRequest(dim().to_string());
        assert_eq!(alike.to_string(), dim().to_string());
        assert!(matches!(
            fan(vec![Refused(dim()), Refused(alike)]).verdict_index_op(),
            Err(ShardError::ShardsDisagree { .. })
        ));
        // All absent is not found; a fault anywhere wins over everything.
        assert!(matches!(
            fan(vec![Absent, Absent]).verdict_index_op(),
            Err(ShardError::NotFound { .. })
        ));
        assert!(matches!(
            fan(vec![
                Absent,
                Fault(ShardError::IndexUnreadable {
                    index: "docs".into()
                }),
                Served
            ])
            .verdict_index_op(),
            Err(ShardError::IndexUnreadable { .. })
        ));
        // A retryable refusal is returned for the whole operation.
        assert!(matches!(
            fan(vec![Served, Refused(ShardError::Busy)]).verdict_index_op(),
            Err(ShardError::Busy)
        ));
        // A permanent refusal every shard gave alike is that refusal; one
        // shard served while another refused, or two different refusals,
        // is the shards disagreeing.
        assert!(matches!(
            fan(vec![Refused(dim()), Refused(dim())]).verdict_index_op(),
            Err(ShardError::DimMismatch { .. })
        ));
        assert!(matches!(
            fan(vec![Served, Refused(dim())]).verdict_index_op(),
            Err(ShardError::ShardsDisagree { .. })
        ));
        assert!(matches!(
            fan(vec![
                Refused(dim()),
                Refused(ShardError::InvalidRequest("x".into()))
            ])
            .verdict_index_op(),
            Err(ShardError::ShardsDisagree { .. })
        ));
        assert!(fan(vec![Served, Serviceable]).verdict_index_op().is_ok());
    }

    #[test]
    fn the_drop_verdict_tolerates_shards_that_never_had_the_index() {
        use ShardOutcome::{Absent, Fault, Refused, Served};
        assert!(fan(vec![Served, Absent]).verdict_drop().is_ok());
        assert!(fan(vec![Absent, Served]).verdict_drop().is_ok());
        assert!(matches!(
            fan(vec![Absent, Absent]).verdict_drop(),
            Err(ShardError::NotFound { .. })
        ));
        assert!(matches!(
            fan(vec![Served, Fault(ShardError::Unavailable)]).verdict_drop(),
            Err(ShardError::Unavailable)
        ));
        assert!(matches!(
            fan(vec![Served, Refused(ShardError::Busy)]).verdict_drop(),
            Err(ShardError::Busy)
        ));
        let _ = absent();
    }
}

/// The most `SKEG.VMSET` item writes that run at once inside one call.
///
/// The fan-out is a per-REQUEST cost, and it is the one the ingress budget
/// does not charge: the budget covers the socket buffers a connection holds,
/// not the tree a single request expands into while it is being served. One
/// maximum VMSET is 4096 items, so an unbounded fan-out was 4096 concurrent
/// tasks per connection - about 98,000 across 24 connections, and 4.2 million
/// at the default connection limit. Measured at 24 connections it cost
/// +284.9 MiB of resident memory, roughly 12 MiB per connection, none of it
/// visible to any budget.
///
/// Bounding it does not undo the reason the fan-out exists. The point of VMSET
/// is that per-vector blob writes accumulate in the group committer and flush
/// in batches instead of one barrier per vector; sixty-four writers is still a
/// batch, and the throughput measurement in the CHANGELOG says by how much.
pub const VMSET_INFLIGHT: usize = 64;

/// How many per-id stripes serialise point writes. Each write holds its
/// stripe for a round trip to its shard, so two ids that share one queue
/// behind each other: with a few clients' VMSET windows in flight, 256
/// stripes made most writes wait for another id's trip.
const OWNER_STRIPES: usize = 4096;

/// Blocking threads a shard's runtime may run while the store is being
/// converted: its requests queue for them instead of each starting one.
pub(crate) const SHARD_IO_CONVERTING: usize = 2;

/// Item writes running inside [`ShardSet::vmset`], and the most that ever ran
/// at once.
///
/// Instrumentation, not accounting. The fan-out is memory no budget charges,
/// so the only way a test can say "at most N at a time" is to watch it happen;
/// a test that checked the constant instead would pass against code that
/// ignored it. Present only where failpoints are, and the guard is a
/// zero-sized nothing otherwise.
#[cfg(any(test, feature = "failpoints"))]
pub mod vmset_inflight {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static RUNNING: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);

    /// Held for the life of one item write.
    pub(crate) struct Guard;

    impl Guard {
        pub(crate) fn enter() -> Self {
            let now = RUNNING.fetch_add(1, Ordering::AcqRel) + 1;
            PEAK.fetch_max(now, Ordering::AcqRel);
            Self
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            RUNNING.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// The most item writes that ran at once since [`reset`].
    ///
    /// Process-wide, so a test that reads it has to be the only VMSET in its
    /// process - which an integration test target is, each one being its own
    /// binary.
    #[must_use]
    pub fn peak() -> usize {
        PEAK.load(Ordering::Acquire)
    }

    /// Start a new measurement.
    pub fn reset() {
        PEAK.store(0, Ordering::Release);
    }
}

/// The same guard where the instrumentation is compiled out: nothing at all.
#[cfg(not(any(test, feature = "failpoints")))]
pub mod vmset_inflight {
    pub(crate) struct Guard;

    impl Guard {
        pub(crate) fn enter() -> Self {
            Self
        }
    }
}

/// The public filtered path (payload index, then the engine) against rows a
/// flush holds in flight: a confirmed write is found by its filter, with its
/// current vector, for as long as the flush runs.
#[cfg(test)]
mod filtered_layer_visibility {
    use super::*;
    use tempfile::TempDir;

    fn uid_filter(id: u64) -> Option<Filter> {
        Some(crate::payload::parse_filter(&format!("uid = {id}")).unwrap())
    }

    #[test]
    fn a_filtered_search_sees_rows_held_by_a_flush_in_flight() {
        let dir = TempDir::new().unwrap();
        let vdir = dir.path().join("vindex-filter-flush");
        let mut disk = DiskVamanaIndex::create_empty(&vdir, 4, 64).unwrap();
        disk.set_auto_flush(false);
        for id in 0..8_u64 {
            disk.insert(id, &[id as f32 + 1.0, 1.0, 0.5, 0.25]).unwrap();
        }
        disk.consolidate().unwrap().expect_clean();
        let fresh = [0.0_f32, 0.0, 1.0, 1.0];
        disk.insert(9000, &fresh).unwrap();
        let moved = [1.0_f32, -1.0, 0.0, 0.0];
        disk.insert(3, &moved).unwrap();
        let mut idx = Vindex::new(VectorBackend::Disk(Box::new(disk)), 1);
        for id in (0..8_u64).chain([9000]) {
            idx.payload.upsert(
                id,
                crate::payload::parse_fields(format!("uid={id}").as_bytes()),
            );
        }
        let job = idx
            .backend
            .flush_begin()
            .unwrap()
            .expect("a delta to flush");
        for (id, v) in [(9000_u64, fresh), (3, moved)] {
            let (hits, ..) = search_vindex(&mut idx, "t", &v, 1, 0, &uid_filter(id), None).unwrap();
            assert_eq!(
                hits.len(),
                1,
                "id {id}: a confirmed write missing from its filter while its flush runs"
            );
            assert_eq!(hits[0].0, id);
            assert!(
                (hits[0].1 - 1.0).abs() < 1e-4,
                "id {id} scored {} on a stale copy",
                hits[0].1
            );
        }
        drop(job);
    }
}

#[cfg(test)]
mod hold_tests {
    use super::*;

    /// A request sent inside a nested `holding` carries the outer hold too:
    /// the inner one adds to what the work holds, it does not replace it.
    #[tokio::test]
    async fn a_nested_hold_keeps_the_outer_one() {
        let outer: WorkHold = Arc::new(());
        let gone = Arc::downgrade(&outer);
        let carried = holding(outer, async {
            holding(Arc::new(()), async { current_hold().unwrap() }).await
        })
        .await;
        assert!(
            gone.upgrade().is_some(),
            "a request sent in the inner scope let the outer hold go"
        );
        drop(carried);
        assert!(gone.upgrade().is_none());
    }
}
