//! Opening the disk-backed indexes a shard's registry names: all of them at
//! start (`recover_vindexes`) and one, lazily, when a request reaches a name
//! that is registered but not resident (`get_or_reopen`).
//!
//! Moved out of `shard/mod.rs` as text; the commit that cut it (61db6b6)
//! records the certificate, functions and the whole region alike. Both
//! functions are
//! `pub(super)`: the worker starts with the first, the handlers reach the
//! second.

use std::path::Path;
use std::sync::Arc;

use parking_lot::RwLock;
use skeg_vector::{DiskVamanaIndex, QuantKind};
use tracing::error;

use super::{
    VectorBackend, VectorEntry, Vindex, VindexSet, persist_registry_removing, read_registry,
    remove_vindex_dir,
};

/// Reopen the disk-backed VINDEXes recorded in the registry, with the given
/// tier-1 quantisation (`Int8` for the read-write path, configurable in serve
/// mode). `mmap_tier` swaps the TurboQuant codes for a memory-mapped view
/// (`--tier-mmap`); `mmap_graph` swaps the graph Node array for a mmap'd
/// view of `graph.vmn` (`--graph-mmap`). Other tiers are unaffected.
pub(super) fn recover_vindexes(
    shard_id: usize,
    dir: &Path,
    tier: QuantKind,
    mmap_tier: bool,
    mmap_graph: bool,
    read_only: bool,
    in_flight: &[String],
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> std::io::Result<(VindexSet, Vec<String>)> {
    let mut set = VindexSet::new();
    // Names this shard resolved. Their payload blobs are KV keys and can only
    // be reclaimed once the VLog is usable, which is the caller's scope.
    let mut resolved = Vec::new();
    // Names the coordinator decided to REMOVE, before any shard started: the
    // undo of a create that did not reach everywhere, or the completion of a
    // drop that did not. Deciding needs every shard's registry at once, which
    // is why it is not decided here; see `ShardSet::open_mode_full_mmap`. A
    // read-only open never arrives here with a non-empty list - it refuses to
    // open at all rather than serve around a half-state.
    debug_assert!(!read_only || in_flight.is_empty());
    for name in in_flight {
        if read_registry(dir)?.iter().any(|e| &e.name == name) {
            tracing::warn!(
                shard = shard_id,
                index = name,
                "resolving an unfinished catalogue operation by removing the index"
            );
            persist_registry_removing(dir, &RwLock::new(VindexSet::new()), Some(name))?;
            remove_vindex_dir(dir, name);
        }
        // Recorded whether or not the entry was still there. A crash between
        // that removal and the caller's blob sweep leaves exactly the state
        // where it is not, and a sweep conditional on it would then find
        // nothing to do and orphan those blobs for good.
        resolved.push(name.clone());
    }
    // Fail-closed: a registry that will not parse refuses the shard open. The
    // alternative is opening a store with an unknown number of its indexes
    // missing, which is precisely how serve mode served an eighth of one.
    for entry in read_registry(dir)? {
        let open_tier = entry.kind.and_then(QuantKind::from_wire).unwrap_or(tier);
        let kind = entry
            .kind
            .unwrap_or_else(|| open_tier.to_wire().unwrap_or(1));
        let vdir = dir.join(format!("vindex-{}", entry.name));
        let open_index = if read_only {
            DiskVamanaIndex::open_with_tier_full_read_only
        } else {
            DiskVamanaIndex::open_with_tier_full
        };
        let mut idx = open_index(&vdir, open_tier, mmap_tier, mmap_graph).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!(
                    "shard {shard_id}: recovering vindex '{}' failed: {e}",
                    entry.name
                ),
            )
        })?;
        idx.set_auto_flush(false); // flushed off-thread by the maintenance loop
        let generation = entry.generation;
        set.insert(
            entry.name,
            Arc::new(RwLock::new(Vindex::recovered(
                VectorBackend::Disk(Box::new(idx)),
                kind,
                generation,
                Arc::clone(memory),
            ))),
        );
    }
    Ok((set, resolved))
}

/// Look up a vindex by its (already tenant-scoped) name, reopening it lazily if
/// it was evicted. Stamps `last_access` on every hit.
///
/// - Hit: clone the `Arc`. No await, no blocking - the hot path.
/// - Miss but the name is in the on-disk registry (a disk index that was
///   evicted, not dropped): reopen it. Reopened via `Vindex::recovered`, so its
///   payload index rebuilds on the first filtered search, exactly like a
///   restart.
/// - Miss and not in the registry: `None` (a genuine "not found").
///
/// The shard runs on a single-threaded (`current_thread`) runtime, so a
/// synchronous `open_with_tier_full` here would block the executor for the whole
/// reopen - starving every other request queued on this shard, other tenants
/// included. So the open runs on the blocking pool via `spawn_blocking`;
/// awaiting the join yields the shard thread back to other tasks. That is the
/// bulkhead around the cold-start cost: only the triggering request pays the
/// reopen latency (~the index's resident size in reads), not the whole shard.
///
/// No lock is held across the `.await` (a parking_lot guard is `!Send` and must
/// not anyway). The triggering request still waits for the reopen - unavoidable,
/// it needs the data. The tiering policy is responsible for not thrashing
/// (hysteresis); this is just the mechanism.
///
/// No in-flight dedup. Two requests racing on the same just-evicted
/// index both open it; the write-lock double-check below keeps the first
/// published and drops the loser. Wasteful (a second open) but correct. Upgrade
/// path if a reopen storm spikes RAM: an in-flight set + `Notify`.
pub(super) async fn get_or_reopen(
    vindexes: &RwLock<VindexSet>,
    dir: &Path,
    tier: QuantKind,
    mmap_tier: bool,
    mmap_graph: bool,
    name: &str,
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> Option<VectorEntry> {
    // Fast path: resident. Clone + stamp under a short read lock, no await.
    if let Some(entry) = vindexes.read().get(name).cloned() {
        entry.read().touch();
        return Some(entry);
    }
    // Miss. Only disk-backed indexes survive in the registry and can be
    // reopened; a flat (in-RAM) index that is gone is gone.
    // The registry parsed at open, so a failure HERE means the file changed
    // under a live shard. Log it: returning None would report the index as
    // absent, which is indistinguishable from a name that never existed.
    let registry = match read_registry(dir) {
        Ok(entries) => entries.into_iter().find(|entry| entry.name == name)?,
        Err(e) => {
            tracing::error!(
                dir = %dir.display(),
                index = name,
                error = %e,
                "vindex registry became unreadable while the shard was open: \
                 cannot reopen this index"
            );
            return None;
        }
    };
    let open_tier = registry.kind.and_then(QuantKind::from_wire).unwrap_or(tier);
    let kind = registry
        .kind
        .unwrap_or_else(|| open_tier.to_wire().unwrap_or(1));
    // Reopen OFF the shard thread (see the doc comment). No guard is held here.
    let vdir = dir.join(format!("vindex-{name}"));
    let opened = tokio::task::spawn_blocking(move || {
        DiskVamanaIndex::open_with_tier_full(&vdir, open_tier, mmap_tier, mmap_graph)
    })
    .await;
    let mut idx = match opened {
        Ok(Ok(idx)) => idx,
        Ok(Err(e)) => {
            error!("reopening evicted vindex '{name}' failed: {e}");
            return None;
        }
        Err(e) => {
            error!("reopen task for vindex '{name}' panicked: {e}");
            return None;
        }
    };
    // Publish under a brief write lock. A racing request may have reopened the
    // same index while we awaited; if so, drop the one we just opened (loser of
    // the race) and return the resident one.
    let mut w = vindexes.write();
    if let Some(entry) = w.get(name).cloned() {
        drop(idx);
        entry.read().touch();
        return Some(entry);
    }
    idx.set_auto_flush(false); // flushed off-thread by the maintenance loop
    let entry: VectorEntry = Arc::new(RwLock::new(Vindex::recovered(
        VectorBackend::Disk(Box::new(idx)),
        kind,
        registry.generation,
        Arc::clone(memory),
    )));
    entry.read().touch();
    w.insert(name.to_owned(), entry.clone());
    Some(entry)
}
