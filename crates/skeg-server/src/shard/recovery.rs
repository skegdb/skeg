// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Opening the disk-backed indexes a shard's registry names: all of them at
//! start (`recover_vindexes`) and one, lazily, when a request reaches a name
//! that is registered but not resident (`get_or_reopen`).
//!
//! Both entry points are `pub(super)`: the worker starts with the first and
//! request handlers reach the second. Recovery details remain private here.

use std::path::Path;
use std::sync::Arc;

use parking_lot::RwLock;
use skeg_vector::{DiskVamanaIndex, QuantKind};

use super::registry::VINDEX_REGISTRY;
use super::{
    IdentityCatalogue, LegacyForm, ReopenFailure, VectorBackend, VectorEntry, Vindex, VindexSet,
    clear_scratch, persist_registry_removing, read_registry,
};

/// Refuse a writable open of a store that holds a vindex this build cannot
/// write safely: one registered before generations, or whose delta log
/// records no row versions. Decided before the open writes anything - the
/// layout, the value log, the caches and the blob reclamation all come
/// after - from the registries and the head of each delta log, read only.
/// Such a store is opened read-only, or converted into a new one.
///
/// A registered index is judged by its registry entry first: a legacy one is
/// refused whatever its files look like. One whose directory is missing, or
/// cannot be examined, is refused too, here and not at recovery - by then
/// other shards have written - unless the open is about to remove it: an
/// unfinished CREATE is always undone, and an unfinished DROP is finished
/// unless every shard still lists the index (a drop refused everywhere,
/// whose index stays). A crash can leave such an index's files in any state,
/// and they are not the store's to be judged by. Every error reading what
/// the check reads is the open's error, never "absent".
pub(super) fn refuse_stores_needing_conversion(base_dir: &Path) -> std::io::Result<()> {
    let shards = match std::fs::read_dir(base_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let intents = crate::catalog_intent::pending(base_dir)?;
    let refuse = |name: &str, form: LegacyForm| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "vindex '{name}' {}: this build does not open the store for writing; open it \
                 read-only (--mode serve), or {}",
                form.what(),
                form.remedy()
            ),
        )
    };
    // The layout of a copy recorded before generations, read as `skeg
    // convert` reads it. No directory to read is no layout it converts.
    let legacy_form = |vdir: &Path| -> std::io::Result<LegacyForm> {
        match std::fs::symlink_metadata(vdir) {
            Ok(m) if m.is_dir() => Ok(LegacyForm::of_legacy(
                std::fs::symlink_metadata(vdir.join("CURRENT")).is_ok(),
                skeg_vector::delta_log_records_versions(vdir)?,
                std::fs::symlink_metadata(vdir.join("delta.log")).is_ok(),
            )),
            Ok(_) => Ok(LegacyForm::Rewritten),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(LegacyForm::Rewritten),
            Err(e) => Err(e),
        }
    };
    let mut registries = Vec::new();
    for shard in shards {
        let shard = shard?;
        let is_shard = shard
            .file_name()
            .to_str()
            .and_then(|n| n.strip_prefix("shard-"))
            .is_some_and(|n| n.parse::<usize>().is_ok());
        // Followed if a link, as the layout check and the shard's own open
        // follow it: a shard on another disk is still a shard to judge.
        if !is_shard || !std::fs::metadata(shard.path())?.is_dir() {
            continue;
        }
        let sdir = shard.path();
        refuse_a_missing_registry(&sdir, &intents)?;
        registries.push((read_registry(&sdir)?, sdir));
    }
    // What the open will remove, decided as the open decides it.
    let removed = |name: &str| {
        intents.iter().any(|(op, n)| {
            n == name
                && match op {
                    crate::catalog_intent::Op::Create => true,
                    crate::catalog_intent::Op::Drop => {
                        registries
                            .iter()
                            .filter(|(r, _)| r.iter().any(|e| e.name == name))
                            .count()
                            < registries.len()
                    }
                    crate::catalog_intent::Op::Alter(_) => false,
                }
        })
    };
    #[cfg(test)]
    PREFLIGHT_REMOVED.lock().push((
        base_dir.to_path_buf(),
        intents
            .iter()
            .filter(|(_, n)| removed(n))
            .map(|(_, n)| n.clone())
            .collect(),
    ));
    for (entries, sdir) in &registries {
        for entry in entries.clone() {
            if entry.generation.is_legacy() {
                let vdir = sdir.join(format!("vindex-{}", entry.name));
                return Err(refuse(&entry.name, legacy_form(&vdir)?));
            }
            if removed(&entry.name) {
                continue;
            }
            let vdir = sdir.join(format!("vindex-{}", entry.name));
            match std::fs::symlink_metadata(&vdir) {
                Ok(m) if m.is_dir() => {}
                Ok(_) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "vindex '{}' is registered on {} but {} is not its directory",
                            entry.name,
                            sdir.display(),
                            vdir.display()
                        ),
                    ));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!(
                            "vindex '{}' is registered on {} but its directory {} is missing",
                            entry.name,
                            sdir.display(),
                            vdir.display()
                        ),
                    ));
                }
                Err(e) => return Err(e),
            }
            if !skeg_vector::delta_log_records_versions(&vdir)? {
                return Err(refuse(&entry.name, LegacyForm::Unversioned));
            }
        }
    }
    // A name the open removes is removed as a directory, on every shard,
    // listed there or not. Something else in its place - a file, a link - is
    // not the store's to delete, and the removal would fail on it after
    // other shards had written: refused here, the entry, the registries and
    // the intent left as found.
    for (_, name) in &intents {
        if !removed(name) {
            continue;
        }
        for (_, sdir) in &registries {
            let vdir = sdir.join(format!("vindex-{name}"));
            match std::fs::symlink_metadata(&vdir) {
                Ok(m) if !m.is_dir() => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "vindex '{name}' has an unfinished catalogue operation to resolve, but {} \
                             is not its directory; move it aside and open again",
                            vdir.display()
                        ),
                    ));
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

/// Test probe: per store, the names the preflight decided the open removes,
/// recorded once it has read every registry and before it judges any entry.
#[cfg(test)]
pub(crate) static PREFLIGHT_REMOVED: parking_lot::Mutex<Vec<(std::path::PathBuf, Vec<String>)>> =
    parking_lot::Mutex::new(Vec::new());

/// Test probe: per shard and resolved name, where `sync_log` stood before
/// and after the registry was brought in line - the span a test reads to
/// see the resolution itself certify it, whatever else the open syncs.
#[cfg(test)]
pub(crate) static CERTIFIED: parking_lot::Mutex<Vec<(std::path::PathBuf, String, usize, usize)>> =
    parking_lot::Mutex::new(Vec::new());

/// A shard with no registry file is an empty shard only if it holds no
/// index. One holding an index directory that no pending catalogue
/// operation names has lost its catalogue: read as empty, the open would
/// serve none of its indexes and collect their payloads as orphans. It is
/// refused, and nothing adopts the directories - a registry is what says
/// which of them are indexes, at which generation and tier.
///
/// A directory an intent names is the open's to resolve: a create a crash cut
/// short before its first registry was written leaves exactly that. An alter
/// does not: the index it changes was already in the registry.
fn refuse_a_missing_registry(
    sdir: &Path,
    intents: &[(crate::catalog_intent::Op, String)],
) -> std::io::Result<()> {
    match std::fs::metadata(sdir.join(VINDEX_REGISTRY)) {
        Ok(_) => return Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    for entry in std::fs::read_dir(sdir)? {
        let name = entry?.file_name();
        let Some(index) = name.to_str().and_then(|n| n.strip_prefix("vindex-")) else {
            continue;
        };
        if !intents
            .iter()
            .any(|(op, n)| n == index && !matches!(op, crate::catalog_intent::Op::Alter(_)))
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{} holds vindex '{index}' but no {VINDEX_REGISTRY}: its catalogue is \
                     missing, and a writable open would serve none of its indexes and collect \
                     their payloads; restore {VINDEX_REGISTRY}",
                    sdir.display()
                ),
            ));
        }
    }
    Ok(())
}

/// Reopen the disk-backed VINDEXes recorded in the registry, with the given
/// tier-1 quantisation (`Int8` for the read-write path, configurable in serve
/// mode). `mmap_tier` swaps the `TurboQuant` codes for a memory-mapped view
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
    admitted: &mut Option<crate::memory::MemoryReservation>,
) -> std::io::Result<(VindexSet, Vec<String>)> {
    let mut set = VindexSet::new();
    // Whatever the previous process was holding in RAM is gone with it, and
    // so is the scratch it wrote for that run.
    //
    // What has to be true is that this happens before the shard can SERVE:
    // it is the point after which no ephemeral index has ever existed here,
    // and an index created by a client must not have its scratch swept from
    // under it. This function runs inside the readiness barrier, before the
    // worker signals ready, which is what makes that hold - not its position
    // among the steps here. Being first among them is only tidiness: nothing
    // between here and the end of recovery reads or writes scratch, because
    // a durable index uses the other root and no ephemeral index exists yet.
    //
    // A read-only open removes nothing - it does not own the store it reads.
    if !read_only {
        clear_scratch(dir);
    }
    // Names this shard resolved. Their payload blobs are KV keys and can only
    // be reclaimed once the VLog is usable, which is the caller's scope.
    let mut resolved = Vec::new();
    // Names the coordinator decided to REMOVE, before any shard started: the
    // undo of a create that did not reach everywhere, or the completion of a
    // drop that did not. Deciding needs every shard's registry at once, which
    // is why it is not decided here; see `ShardSet::open_mode_full_mmap`. A
    // read-only open resolves nothing: handed a name to remove, it refuses
    // before certifying or removing anything.
    if read_only && !in_flight.is_empty() {
        return Err(std::io::Error::other(format!(
            "shard {shard_id}: a read-only open was handed unfinished catalogue operations to resolve"
        )));
    }
    for name in in_flight {
        #[cfg(test)]
        let certifying = skeg_platform::sync_log::mark();
        if read_registry(dir)?.iter().any(|e| &e.name == name) {
            tracing::warn!(
                shard = shard_id,
                index = name,
                "resolving an unfinished catalogue operation by removing the index"
            );
            persist_registry_removing(dir, &RwLock::new(IdentityCatalogue::new()), Some(name))?;
        } else {
            // Already absent: what removed it may be a rename published and
            // never made durable - a drop that reported exactly that. Its
            // absence is not its certification; this sync is.
            super::registry::certify_registry(dir)?;
        }
        #[cfg(test)]
        CERTIFIED.lock().push((
            dir.to_path_buf(),
            name.clone(),
            certifying,
            skeg_platform::sync_log::mark(),
        ));
        // Whether or not an entry was left: a create a crash cut short
        // before its first registry leaves the directory alone, and the
        // name is being removed everywhere. A removal that fails is not a
        // resolution: the open fails, and the intent - cleared only once
        // every shard is ready - stays to explain the directory and to have
        // the next open try again.
        super::remove_vindex_dirs(dir, name).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!("shard {shard_id}: resolving the unfinished catalogue operation on '{name}': {e}"),
            )
        })?;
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
        let open_tier = super::code_policy::resolve_open_kind(entry.kind, tier).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, format!(
                "shard {shard_id}: vindex '{}': recorded or legacy quantizer {tier:?} cannot open without a qualified model/registry encoding",
                entry.name
            ))
        })?;
        let kind = open_tier
            .to_wire()
            .expect("resolved kind has a registry encoding");
        let vdir = dir.join(format!("vindex-{}", entry.name));
        // Admitted for before it loads, when the opener took the credit: the
        // index's bound, from its files, out of what this shard was given.
        let engine = match admitted.as_mut() {
            Some(pool) => {
                let need = super::reopened_engine_bytes(
                    &entry.name,
                    &vdir,
                    entry.kind.map(|_| open_tier),
                )?;
                let promise = pool.split(need).ok_or_else(|| {
                    std::io::Error::other(format!(
                        "shard {shard_id}: vindex '{}' needs {need} bytes past what its reopen was admitted for",
                        entry.name
                    ))
                })?;
                Some((need, promise))
            }
            None => None,
        };
        let mut idx = open_disk(
            &vdir,
            entry.contract.as_ref(),
            open_tier,
            mmap_tier,
            mmap_graph,
            read_only,
        )
        .map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!(
                    "shard {shard_id}: recovering vindex '{}' failed: {e}",
                    entry.name
                ),
            )
        })?;
        idx.set_auto_flush(false); // flushed off-thread by the maintenance loop
        warn_code_fallbacks(&idx, &entry.name);
        let generation = entry.generation;
        #[allow(clippy::cast_possible_truncation)] // L is u32 on disk
        let contract = super::registry::open_contract(&entry, open_tier, idx.l_search() as u32)
            .map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("shard {shard_id}: vindex '{}': {e}", entry.name),
                )
            })?;
        let vindex = match engine {
            Some((need, promise)) => {
                // Past its bound, the index holds heap nobody admitted: the
                // open fails rather than account for it.
                let held = (idx.resident_bytes() + skeg_vector::index_fixed_heap_bytes()) as u64
                    + super::resident_entry_bytes(&entry.name);
                if held > need {
                    return Err(std::io::Error::other(format!(
                        "shard {shard_id}: vindex '{}' holds {held} bytes once open, past the {need} its files bound",
                        entry.name
                    )));
                }
                Vindex::recovered_within(
                    &entry.name,
                    VectorBackend::Disk(Box::new(idx)),
                    kind,
                    generation,
                    Arc::clone(memory),
                    promise,
                )?
            }
            None => Vindex::recovered(
                &entry.name,
                VectorBackend::Disk(Box::new(idx)),
                kind,
                generation,
                Arc::clone(memory),
            ),
        }
        .with_contract(contract)
        .map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("shard {shard_id}: vindex '{}': {e}", entry.name),
            )
        })?;
        let lock = crate::shard::index_lock::IndexLock::new(&entry.name, vindex);
        set.insert(entry.name, Arc::new(lock));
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
/// - Miss and not in the registry: `Ok(None)`, the one genuine "not found".
/// - Miss, in the registry, and it will not open (or the registry itself
///   cannot be read): `Err(why)`. Distinct from absence on purpose: a
///   corrupt index is the server's fault, and answering "not found" would
///   hand the client a permanent error for it.
///
/// The shard runs on a single-threaded (`current_thread`) runtime, so a
/// synchronous `open_with_tier_full` here would block the executor for the whole
/// reopen - starving every other request queued on this shard, other tenants
/// included. So the open runs on the blocking pool via `spawn_blocking`;
/// awaiting the join yields the shard thread back to other tasks. That is the
/// bulkhead around the cold-start cost: only the triggering request pays the
/// reopen latency (~the index's resident size in reads), not the whole shard.
///
/// No lock is held across the `.await` (a `parking_lot` guard is `!Send` and must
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
    read_only: bool,
    name: &str,
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> Result<Option<VectorEntry>, ReopenFailure> {
    // Fast path: resident. Clone + stamp under a short read lock, no await.
    if let Some(entry) = vindexes.read().get(name).cloned() {
        entry.touch();
        return Ok(Some(entry));
    }
    // Miss. Only disk-backed indexes survive in the registry and can be
    // reopened; a flat (in-RAM) index that is gone is gone.
    // The registry parsed at open, so a failure HERE means the file changed
    // under a live shard. Log it: returning None would report the index as
    // absent, which is indistinguishable from a name that never existed.
    let registry = match read_registry(dir) {
        Ok(entries) => match entries.into_iter().find(|entry| entry.name == name) {
            Some(entry) => entry,
            None => return Ok(None),
        },
        Err(e) => {
            return Err(ReopenFailure::state_unknown(
                name,
                format!(
                    "registry {} unreadable: {e}",
                    dir.join("vindexes.registry").display()
                ),
            ));
        }
    };
    let open_tier = super::code_policy::resolve_open_kind(registry.kind, tier).ok_or_else(|| {
        ReopenFailure::unreadable(name, format!(
            "recorded or legacy quantizer {tier:?} cannot reopen without a qualified model/registry encoding"
        ))
    })?;
    let kind = open_tier
        .to_wire()
        .expect("resolved kind has a registry encoding");
    // Reopen OFF the shard thread (see the doc comment). No guard is held here.
    let vdir = dir.join(format!("vindex-{name}"));
    // Serve mode reopens read-only: the writable open would create the
    // tier cache and remove incomplete runs under a server that promised
    // to write nothing.
    let recorded = registry.contract;
    let opened = tokio::task::spawn_blocking(move || {
        open_disk(
            &vdir,
            recorded.as_ref(),
            open_tier,
            mmap_tier,
            mmap_graph,
            read_only,
        )
    })
    .await;
    let mut idx = match opened {
        Ok(Ok(idx)) => {
            warn_code_fallbacks(&idx, name);
            idx
        }
        Ok(Err(e)) => {
            return Err(ReopenFailure::unreadable(
                name,
                format!("did not open: {e}"),
            ));
        }
        Err(e) => {
            return Err(ReopenFailure::unreadable(
                name,
                format!("reopen task panicked: {e}"),
            ));
        }
    };
    crate::gate_at!(
        crate::failpoint::PlacementFailpoint::ReopenBeforePublish,
        &dir.display().to_string()
    );
    // The files are the same whatever the contract, but an alter may have
    // recorded another one while they were being opened. Nothing awaits from
    // here to the insert, so what is read now is what the alter left.
    let opened_generation = registry.generation;
    let registry = match read_registry(dir) {
        Ok(entries) => match entries.into_iter().find(|entry| entry.name == name) {
            Some(entry) if entry.generation == opened_generation => entry,
            Some(_) => {
                return Err(ReopenFailure::state_unknown(
                    name,
                    "it was dropped and created again while it was being opened".to_owned(),
                ));
            }
            None => return Ok(None),
        },
        Err(e) => {
            return Err(ReopenFailure::state_unknown(
                name,
                format!(
                    "registry {} unreadable: {e}",
                    dir.join("vindexes.registry").display()
                ),
            ));
        }
    };
    // Publish under a brief write lock. A racing request may have reopened the
    // same index while we awaited; if so, drop the one we just opened (loser of
    // the race) and return the resident one.
    let mut w = vindexes.write();
    if let Some(entry) = w.get(name).cloned() {
        drop(idx);
        entry.touch();
        return Ok(Some(entry));
    }
    #[allow(clippy::cast_possible_truncation)] // L is u32 on disk
    let contract = super::registry::open_contract(&registry, open_tier, idx.l_search() as u32)
        .map_err(|e| ReopenFailure::unreadable(name, e))?;
    idx.set_auto_flush(false); // flushed off-thread by the maintenance loop
    let vindex = Vindex::recovered(
        name,
        VectorBackend::Disk(Box::new(idx)),
        kind,
        registry.generation,
        Arc::clone(memory),
    )
    .with_contract(contract)
    .map_err(|e| ReopenFailure::unreadable(name, e))?;
    let entry: VectorEntry = Arc::new(crate::shard::index_lock::IndexLock::new(name, vindex));
    entry.touch();
    w.insert(name.to_owned(), entry.clone());
    Ok(Some(entry))
}

/// Say so when segments of an index asked to keep its `TurboQuant` codes
/// mapped hold them on the heap: a tier cache that was missing or damaged and
/// could not be written back (a serving open writes nothing), or whose write
/// failed, at an open or in a maintenance job. Each segment is reported once.
/// `VINDEX.INFO` shows the same as `codes_backing`.
pub(super) fn warn_code_fallbacks(idx: &DiskVamanaIndex, name: &str) {
    let segments = idx.take_code_fallbacks();
    if segments > 0 {
        tracing::warn!(
            "vindex '{name}': the tier cache of {segments} segment(s) could not be written or mapped; their TurboQuant codes are on the heap"
        );
    }
}

/// Open the disk index at `vdir`: under its recorded contract when the
/// registry holds one, so its codes are built in the contract's space; as
/// cosine with `tier` otherwise, the way stores without contracts were
/// written.
pub(super) fn open_disk(
    vdir: &Path,
    recorded: Option<&skeg_vector::contract::IndexContract>,
    tier: QuantKind,
    mmap_tier: bool,
    mmap_graph: bool,
    read_only: bool,
) -> std::io::Result<DiskVamanaIndex> {
    match recorded {
        Some(c) => DiskVamanaIndex::open_with_contract(
            vdir,
            c,
            skeg_vector::Placement {
                mmap_tier,
                mmap_graph,
            },
            read_only,
        ),
        None if read_only => {
            DiskVamanaIndex::open_with_tier_full_read_only(vdir, tier, mmap_tier, mmap_graph)
        }
        None => DiskVamanaIndex::open_with_tier_full(vdir, tier, mmap_tier, mmap_graph),
    }
}
