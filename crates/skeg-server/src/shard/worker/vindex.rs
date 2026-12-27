// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The vindex lifecycle handlers: create, drop, list, check, consolidate,
//! evict, the registry snapshot, and the small questions the coordinator asks
//! about an index.

use std::collections::HashMap;
use std::sync::Arc;

use skeg_vector::{DiskVamanaIndex, FlatIndex, QuantKind};

use super::super::Persistence;
use super::super::{
    BlobScope, DropCredit, IdentityAnswer, IndexGeneration, MaintenanceOutcome, ReopenFailure,
    ShardError, ShardIndexStats, ShardResp, VectorBackend, VectorEntry, Vindex, VindexInfoAnswer,
    VindexInfoRow, VindexPresence, VindexRow, drop_vindex, get_or_reopen, persist_registry,
    read_payload_blob, read_registry, snapshot_and_payload_indexes, tenant_of_scoped_index,
    try_off_thread_maintenance,
};
use super::WorkerCx;

/// Fields and distinct values per field one shard's sample keeps; the
/// coordinator applies the same caps to the union, so they are global. Past
/// them the row says truncated, never a smaller number.
pub(in crate::shard) const INFO_MAX_FIELDS: usize = 64;
pub(in crate::shard) const INFO_MAX_VALUES_PER_FIELD: usize = 256;
/// Entries a directory walk for `bytes_disk` will read before giving up:
/// an index directory holds slots, runs and a handful of files, and a walk
/// on the blocking pool must not be one an operator cannot bound.
const INFO_WALK_MAX_ENTRIES: usize = 4096;

/// Does this shard hold `name`? The catalogue contains every resident and
/// evicted index after the fail-closed readiness barrier, so a create can ask
/// every shard without opening an index or reading its registry again.
pub(in crate::shard) async fn on_vindex_exists(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx { catalogue, .. } = cx;
    let presence = if catalogue.read().contains_key(&name) {
        VindexPresence::Present
    } else {
        VindexPresence::Absent
    };
    ShardResp::VindexExists(presence)
}

/// `VindexIdentity` on this shard: the identity of this shard's copy of
/// `name`, from the identity catalogue alone. A registered index is in it
/// from the start (every registry entry is opened at start, fail-closed)
/// or from its create, until its drop; so "absent" here is "not held on
/// this shard". No file is read (reading the registry and the base graph
/// header would put filesystem latency on the shard's single-threaded
/// runtime), and no per-index lock is taken: a search walk holds that
/// lock for its whole duration. What this cannot see, by decision: damage
/// to an evicted copy's files, which surfaces when that copy is searched.
pub(in crate::shard) fn on_vindex_identity(cx: WorkerCx<'_>, name: &str) -> ShardResp {
    let WorkerCx { catalogue, .. } = cx;
    match catalogue.read().get(name) {
        Some(identity) => ShardResp::VindexIdentity(IdentityAnswer::Present(**identity)),
        None => ShardResp::VindexIdentity(IdentityAnswer::Absent),
    }
}

/// `SKEG.VINDEX.INFO` on this shard.
///
/// Every number is read off what already exists: the open index, its files
/// on disk, the generation it was minted with (whose high 64 bits are the
/// mint time), and a bounded sample of its payload blobs. Nothing is
/// recorded for this command and no format changes. Reading the live base
/// timestamp requires filesystem I/O, so the index snapshot and its lock run
/// on the blocking pool; the directory walk does too, and blob reads happen
/// after the lock is gone.
pub(in crate::shard) async fn on_vindex_info(
    cx: WorkerCx<'_>,
    name: String,
    sample_rows: usize,
    sample_bytes: usize,
) -> ShardResp {
    let WorkerCx {
        vlog,
        vindexes,
        dir,
        memory,
        tier,
        mmap_tier,
        mmap_graph,
        read_only,
        ..
    } = cx;

    let arc = match get_or_reopen(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Ok(Some(arc)) => arc,
        Ok(None) => return ShardResp::VindexInfo(VindexInfoAnswer::Absent),
        Err(why) => return ShardResp::VindexInfo(VindexInfoAnswer::Unreadable(why)),
    };
    let info_name = name.clone();
    let (mut row, generation, sample, base_written) = match tokio::task::spawn_blocking(move || {
        let idx = arc.read();
        let backend = &idx.backend;
        let (r, l, base_written) = match backend {
            VectorBackend::Disk(d) => {
                crate::search_gate_blocking_at!(
                    crate::failpoint::SearchFailpoint::InfoHoldsTheIndexLock,
                    &info_name
                );
                (
                    d.max_degree() as u32,
                    d.l_search() as u32,
                    d.base_graph_modified(),
                )
            }
            VectorBackend::Flat(_) => (0, 0, Ok(None)),
        };
        let memory = idx.memory_snapshot();
        let engine = backend.memory_breakdown();
        let (payload_directory, _, payload_delta) = idx.payload.memory_bytes();
        let row = VindexInfoRow {
            dim: backend.dim() as u32,
            kind: idx.kind,
            backend: backend.backend_byte(),
            persistence: idx.persistence,
            r,
            l,
            generation: idx.generation.get(),
            contract: idx.contract,
            count: backend.len() as u64,
            delta: backend.delta_len() as u64,
            runs: backend.run_count() as u64,
            tombs: backend.tombstone_count() as u64,
            base: backend.main_len() as u64,
            dirty: backend.has_unfolded_state(),
            bytes_disk: None,
            bytes_ram: memory.bytes_ram,
            ram: super::super::RamParts {
                vectors: engine.vectors_heap,
                graph: engine.graph_heap,
                codes: engine.quant_heap,
                ids: engine.ids_versions_maps_heap,
                writes: engine.mutable_heap,
                router: engine.router_heap,
                payload: payload_directory.saturating_add(payload_delta),
            },
            bytes_mapped: memory.bytes_mapped,
            graph_heap: engine.graph_heap,
            graph_mapped: engine.graph_mapped,
            codes_heap: engine.codes_heap,
            codes_mapped: engine.codes_mapped,
            query_cache_heap: memory.query_cache_bytes,
            query_cache_budget: memory.query_cache_budget,
            created_ms: generation_millis(idx.generation),
            base_written_ms: 0,
            rows_considered: 0,
            payload_rows: 0,
            sample_incomplete: false,
            fields: Vec::new(),
            fields_truncated: false,
        };
        let sample = backend.sample_live_ids_with_versions(sample_rows);
        (row, idx.generation, sample, base_written)
    })
    .await
    {
        Ok(info) => info,
        Err(e) => {
            return ShardResp::Err(format!("vindex info worker task failed: {e}"));
        }
    };

    // The live base graph's write time: a consolidate rewrites it, a flush
    // writes a run's graph instead and is not consulted. A base with no rows
    // has nothing to date. A filesystem timestamp, reported as such: a copy,
    // a restore or an offline build sets it without a consolidate.
    row.base_written_ms = match base_written {
        Ok(Some(t)) if row.base > 0 => t
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64),
        Ok(_) => 0,
        Err(e) => {
            return ShardResp::VindexInfo(VindexInfoAnswer::Unreadable(ReopenFailure::unreadable(
                &name,
                format!("the base graph's metadata cannot be read: {e}"),
            )));
        }
    };

    // The directory walk is I/O over every file of the index: off the
    // shard thread. A walk that could not read every entry yields no
    // figure rather than a smaller one.
    let vdir = dir.join(format!("vindex-{name}"));
    let flat = row.backend == 0;
    row.bytes_disk = match tokio::task::spawn_blocking(move || disk_bytes(&vdir)).await {
        Ok(Ok(bytes)) => Some(bytes),
        // A flat index has no directory: nothing on disk is a figure.
        Ok(Err(e)) if flat && e.kind() == std::io::ErrorKind::NotFound => Some(0),
        Ok(Err(_)) | Err(_) => None,
    };

    let tenant = tenant_of_scoped_index(&name);
    let scope = BlobScope {
        tenant,
        generation,
        name: &name,
    };
    let mut distinct: std::collections::BTreeMap<
        String,
        (std::collections::BTreeSet<String>, bool),
    > = Default::default();
    let mut budget = sample_bytes;
    row.rows_considered = sample.ids.len() as u64;
    for (id, version) in sample.ids {
        let blob = match read_payload_blob(vlog, scope, id, version.get()).await {
            Ok(Some(blob)) => blob,
            // No payload on this row: considered, not read, and complete.
            Ok(None) => continue,
            Err(_) => {
                row.sample_incomplete = true;
                continue;
            }
        };
        if blob.len() > budget {
            // The rest of the sample is not read; say so rather than
            // presenting the part as the whole.
            row.sample_incomplete = true;
            break;
        }
        budget -= blob.len();
        row.payload_rows += 1;
        for (field, value) in crate::payload::parse_fields(&blob) {
            if !distinct.contains_key(&field) && distinct.len() >= INFO_MAX_FIELDS {
                row.fields_truncated = true;
                continue;
            }
            let slot = distinct.entry(field).or_default();
            if slot.0.len() >= INFO_MAX_VALUES_PER_FIELD {
                if !slot.0.contains(&value.to_string()) {
                    slot.1 = true;
                }
                continue;
            }
            slot.0.insert(value.to_string());
        }
    }
    row.fields = distinct
        .into_iter()
        .map(|(field, (values, truncated))| (field, values.into_iter().collect(), truncated))
        .collect();
    ShardResp::VindexInfo(VindexInfoAnswer::Present(Box::new(row)))
}

/// Unix milliseconds a generation was minted, from its high 64 bits; 0 for
/// the legacy generation, which predates the mint.
pub(crate) fn generation_millis(generation: IndexGeneration) -> u64 {
    let nanos = (generation.get() >> 64) as u64;
    nanos / 1_000_000
}

/// Total bytes of the files under `vdir`, or the first error met: a walk
/// that skipped an entry has no total to report, and a tree with more than
/// `INFO_WALK_MAX_ENTRIES` entries is not one this walk will finish.
fn disk_bytes(vdir: &std::path::Path) -> std::io::Result<u64> {
    fn walk(dir: &std::path::Path, seen: &mut usize) -> std::io::Result<u64> {
        let mut total = 0u64;
        for entry in std::fs::read_dir(dir)? {
            *seen += 1;
            if *seen > INFO_WALK_MAX_ENTRIES {
                return Err(std::io::Error::other(format!(
                    "more than {INFO_WALK_MAX_ENTRIES} entries under the index directory"
                )));
            }
            let entry = entry?;
            let meta = entry.metadata()?;
            if meta.is_dir() {
                total = total.saturating_add(walk(&entry.path(), seen)?);
            } else {
                total = total.saturating_add(meta.len());
            }
        }
        Ok(total)
    }
    walk(vdir, &mut 0)
}

pub(in crate::shard) async fn on_vindex_create(
    cx: WorkerCx<'_>,
    name: String,
    dim: usize,
    kind: QuantKind,
    disk: bool,
    persistence: Persistence,
    l_search: usize,
    generation: IndexGeneration,
    contract: Option<skeg_vector::contract::IndexContract>,
) -> ShardResp {
    #[cfg(test)]
    crate::shard::create_crash_tests::probe("S", cx.dir);
    crate::gate_at!(
        crate::failpoint::PlacementFailpoint::VindexCreateHeld,
        &cx.dir.display().to_string()
    );
    let Some(kind) = super::super::code_policy::select_create_kind(kind, disk) else {
        return ShardResp::Err(format!(
            "kind {kind:?} is not supported by the disk backend"
        ));
    };
    let WorkerCx {
        vlog,
        vindexes,
        catalogue,
        provenance,
        dir,
        memory,
        mmap_tier,
        mmap_graph,
        ..
    } = cx;

    use std::collections::hash_map::Entry;
    // Kept for the rollback below: `name` is moved into `entry`.
    let created_name = name.clone();
    // What the shard keeps for the index beside its engine, and the copies
    // its ledgers take while the create commits: refused before anything is
    // made when the budget has not the room.
    let ledgers = crate::shard::create_ledgers_bytes(dir, &catalogue.read(), &created_name);
    // A disk index's engine also holds a fixed heap its resident bytes
    // leave out: held beside them for as long as the engine is open. The
    // catalogue entry's share is held by the entry, until the drop.
    let entry = crate::shard::resident_entry_bytes(&created_name)
        + if disk {
            skeg_vector::index_fixed_heap_bytes() as u64
        } else {
            0
        };
    let listed = crate::shard::catalogue_entry_bytes(&created_name);
    let (_ledgers, entry, listed) = match (
        memory.try_reserve(ledgers),
        memory.try_reserve(entry),
        memory.try_reserve(listed),
    ) {
        (Ok(ledgers), Ok(held), Ok(listed)) => (ledgers, held, listed),
        (Err(refused), _, _) | (_, Err(refused), _) | (_, _, Err(refused)) => {
            return ShardResp::Err(format!(
                "vindex '{created_name}': its catalogue needs {} bytes the memory budget refused: {refused:?}",
                ledgers + entry + listed
            ));
        }
    };
    let result = match vindexes.write().entry(name) {
        Entry::Occupied(e) => Err(format!("vindex '{}' already exists", e.key())),
        Entry::Vacant(e) => {
            if disk {
                let vdir = dir.join(format!("vindex-{}", e.key()));
                // An UNCOMMITTED directory is not free space.
                //
                // `create_empty_with_tier` calls `create_dir_all`, which
                // succeeds on an existing directory, and then writes
                // graph, vectors, CURRENT and the WAL over whatever is
                // there. So a create naming an orphan silently destroys
                // it - and an orphan can be a fully built index whose
                // registry entry was lost, not just a dead create.
                //
                // "Not in the registry" means "not committed". It does
                // not mean "reusable". Refuse and name the path: the
                // operator decides whether that data is worth keeping.
                if vdir.exists() {
                    Err(format!(
                        "vindex '{}' is not in the registry but {} \
                         exists: refusing to overwrite an unregistered \
                         index. Remove that directory to reuse the name.",
                        e.key(),
                        vdir.display()
                    ))
                } else {
                    let tier = kind;
                    let kind = tier.to_wire().expect("disk tier has a VINDEX wire kind");
                    // What making the index allocates - its base's entry
                    // cache, and the scratch of writing its empty base -
                    // promised before, and refused with nothing built when
                    // the budget has not the room; settled to its resident
                    // bytes once it is made.
                    let making = (skeg_vector::entry_cache_bytes()
                        + skeg_vector::create_scratch_bytes())
                        as u64;
                    let fixed = memory.try_reserve(making);
                    match fixed.map(|fixed| {
                        (fixed, {
                            let placement = skeg_vector::Placement {
                                mmap_tier,
                                mmap_graph,
                            };
                            match &contract {
                                Some(c) => DiskVamanaIndex::create_empty_with_contract(
                                    &vdir, dim, c, placement,
                                ),
                                None => DiskVamanaIndex::create_empty_placed(
                                    &vdir, dim, l_search, tier, placement,
                                ),
                            }
                        })
                    }) {
                        Err(refused) => Err(format!(
                            "vindex '{}': making it needs {making} bytes the memory budget refused: {refused:?}",
                            e.key()
                        )),
                        Ok((fixed, Ok(mut idx))) => {
                            #[cfg(test)]
                            crate::shard::create_crash_tests::probe("D", dir);
                            idx.set_auto_flush(false); // flushed off-thread by the loop
                            let vindex = Vindex::new_at(
                                VectorBackend::Disk(Box::new(idx)),
                                kind,
                                generation,
                                Arc::clone(memory),
                            )
                            .with_persistence(persistence)
                            .with_memory(fixed)
                            .with_catalog_memory(entry);
                            // The coordinator checked the contract against
                            // this code and L before the fan-out, so the
                            // engine's refusal is not expected here.
                            let made = match contract {
                                Some(c) => vindex.with_contract(c),
                                None => Ok(vindex),
                            };
                            match made {
                                Ok(vindex) => {
                                    e.insert(Arc::new(crate::shard::index_lock::IndexLock::new(
                                        &created_name,
                                        vindex,
                                    )));
                                    Ok(true)
                                }
                                Err(why) => Err(format!("vindex '{created_name}': {why}")),
                            }
                        }
                        Ok((_, Err(err))) => Err(format!("vindex disk create failed: {err}")),
                    }
                }
            } else {
                let space = contract.map_or_else(skeg_vector::Space::default, |c| c.space);
                let mut vindex = Vindex::new_at(
                    VectorBackend::Flat(Box::new(FlatIndex::with_space(dim, kind, space))),
                    kind.to_wire()
                        .expect("accepted flat kind has a wire encoding"),
                    generation,
                    Arc::clone(memory),
                )
                .with_persistence(persistence)
                .with_catalog_memory(entry);
                vindex.contract = contract;
                e.insert(Arc::new(crate::shard::index_lock::IndexLock::new(
                    &created_name,
                    vindex,
                )));
                Ok(false)
            }
        }
    };
    match result {
        // The registry is the COMMIT RECORD. A create that cannot
        // publish one has not happened, and must not be acknowledged:
        // otherwise a directory on disk represents a confirmed
        // operation that no catalogue knows about, and "not in the
        // registry" stops meaning "not committed".
        //
        // The in-memory entry is rolled back too. Leaving it would
        // serve an index this open can see and the next one cannot.
        Ok(created_disk) => {
            // The identity enters the catalogue BEFORE the commit: the
            // catalogue is what the registry is written from. The entry was
            // inserted a moment ago and no task has run since (no await on
            // this single-threaded runtime), so nothing holds its lock.
            let identity = vindexes
                .read()
                .get(&created_name)
                .map(|entry| entry.read().identity());
            let Some(identity) = identity else {
                // Removed by a concurrent drop before this ran: the drop's
                // own commit already answers for the name.
                return ShardResp::Done;
            };
            catalogue.write().insert(
                created_name.clone(),
                crate::shard::Cataloged::new(identity, listed),
            );
            // Before the create answers, so before the index takes a write:
            // a namespace is certified empty or not at all.
            provenance.lock().certify(vlog, &created_name, generation);
            if !created_disk {
                return ShardResp::Done;
            }
            #[cfg(test)]
            crate::shard::create_crash_tests::probe("V", dir);
            match persist_registry(dir, catalogue) {
                // Published, not certified: the directory names the index
                // now, and its files are on disk. Nothing is rolled back - an
                // undo here would leave the registry naming an index this
                // shard no longer has - so registry, catalogue and files stay
                // in agreement, and the coordinator's undo of the failed
                // create is an ordinary drop of it.
                Err(e) if e.published => {
                    ShardResp::Err(format!("vindex registry not made durable: {e}"))
                }
                Err(e) => {
                    // Not published, so not committed: out of both, and off
                    // the disk. The directory is the one this create wrote -
                    // the guard above refuses a name whose directory already
                    // exists - and no catalogue names it: left, it is an index
                    // directory nothing resolves, which an open without a
                    // registry refuses over.
                    vindexes.write().remove(&created_name);
                    catalogue.write().remove(&created_name);
                    if let Err(rm) = super::super::remove_vindex_dirs(dir, &created_name) {
                        tracing::error!(
                            index = %created_name,
                            error = %rm,
                            "a create that did not commit left its directory behind"
                        );
                    }
                    ShardResp::Err(format!("vindex registry not updated: {e}"))
                }
                Ok(()) => {
                    #[cfg(test)]
                    crate::shard::create_crash_tests::probe("G", dir);
                    ShardResp::Done
                }
            }
        }
        Err(e) => ShardResp::Err(e),
    }
}

/// The codes of one shard's copy of an index under a contract it does not
/// serve yet, or no longer does. While they live the copy starts no fold and
/// cannot be evicted.
pub(in crate::shard) struct Prepared {
    codes: skeg_vector::Recoded,
    entry: VectorEntry,
    _heavy: tokio::sync::OwnedSemaphorePermit,
    _memory: crate::memory::MemoryReservation,
}

/// Where the coordinator of an alter keeps a shard's [`Prepared`] codes. It
/// owns them, so they go when it does, wherever it stops, and a shard left
/// with the only handle knows that nobody waits for its change any more.
pub(in crate::shard) type CodesSlot = Arc<parking_lot::Mutex<Option<Prepared>>>;

/// Build the codes of `entry` under `contract`, off the shard's thread.
async fn prepare(
    entry: VectorEntry,
    dir: &std::path::Path,
    contract: skeg_vector::contract::IndexContract,
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> Result<Prepared, ShardError> {
    let failed = |e: std::io::Error| ShardError::Storage(format!("building the codes: {e}"));
    let name = entry.name().to_owned();
    let heavy = entry.with_read(|idx| Arc::clone(&idx.heavy)).await;
    let heavy = heavy
        .acquire_owned()
        .await
        .expect("per-vindex heavy semaphore is never closed");
    let bytes =
        skeg_vector::open_heap_bound_for(&dir.join(format!("vindex-{name}")), contract.code)
            .map_err(failed)?;
    let held = memory
        .try_reserve(bytes)
        .map_err(|e| ShardError::Admission(crate::admission::AdmissionError::MemoryAtWrite(e)))?;
    let job = {
        let mut index = entry.write_async().await;
        if index.dropped {
            return Err(ShardError::NotFound { index: name });
        }
        index.writable(&name)?;
        let VectorBackend::Disk(d) = &mut index.backend else {
            return Err(ShardError::InvalidRequest(
                "a flat index has no contract to alter".to_owned(),
            ));
        };
        d.recode_begin(&contract).map_err(failed)?
    };
    let gate_key = dir.display().to_string();
    let codes = tokio::task::spawn_blocking(move || {
        crate::gate_blocking_at!(crate::failpoint::PlacementFailpoint::RecodeBuild, &gate_key);
        job.build()
    })
    .await
    .map_err(|e| ShardError::Storage(format!("building the codes panicked: {e}")))?
    .map_err(failed)?;
    Ok(Prepared {
        codes,
        entry,
        _heavy: heavy,
        _memory: held,
    })
}

/// Build the codes of `name` under `contract` into `slot`. What the index
/// serves does not change.
pub(in crate::shard) async fn on_vindex_recode(
    cx: WorkerCx<'_>,
    name: String,
    contract: skeg_vector::contract::IndexContract,
    slot: CodesSlot,
) -> ShardResp {
    let WorkerCx {
        vindexes,
        dir,
        memory,
        tier,
        mmap_tier,
        mmap_graph,
        read_only,
        ..
    } = cx;
    let entry = match super::vector::resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Ok(entry) => entry,
        Err(e) => return ShardResp::Refused(e),
    };
    match prepare(entry, dir, contract, memory).await {
        Ok(prepared) => {
            *slot.lock() = Some(prepared);
            ShardResp::Done
        }
        Err(e) => ShardResp::Refused(e),
    }
}

/// Give the index `contract` over the vectors it has, recorded before any
/// search can see it. Nothing changes when the record is refused. One that was published
/// but not made durable is served and reported as failed, and the coordinator
/// then puts the old contract back everywhere.
///
/// Codes `contract` needs come from `slot`, or are built here: a copy
/// reopened under the contract being undone has none waiting. Those replaced
/// are left in `slot`.
pub(in crate::shard) async fn on_vindex_alter(
    cx: WorkerCx<'_>,
    name: String,
    contract: skeg_vector::contract::IndexContract,
    slot: CodesSlot,
) -> ShardResp {
    use skeg_vector::contract::{AlterPlan, plan_alter};
    crate::gate_at!(
        crate::failpoint::PlacementFailpoint::VindexAlterHeld,
        &cx.dir.display().to_string()
    );
    let WorkerCx {
        vindexes,
        catalogue,
        dir,
        memory,
        tier,
        mmap_tier,
        mmap_graph,
        read_only,
        ..
    } = cx;
    let arc = match super::vector::resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Ok(arc) => arc,
        Err(e) => return ShardResp::Refused(e),
    };
    let flat = || {
        ShardResp::Refused(ShardError::InvalidRequest(
            "a flat index has no contract to alter".to_owned(),
        ))
    };
    let Some(old) = arc.with_read(|idx| idx.contract).await else {
        return flat();
    };
    let mut prepared = None;
    if plan_alter(&old, &contract) == AlterPlan::Rebuild {
        let waiting = slot
            .lock()
            .take()
            .filter(|p| Arc::ptr_eq(&p.entry, &arc) && *p.codes.contract() == contract);
        prepared = match waiting {
            Some(p) => Some(p),
            None => match prepare(arc.clone(), dir, contract, memory).await {
                Ok(p) => Some(p),
                Err(e) => return ShardResp::Refused(e),
            },
        };
    }
    let _ledgers = match memory.try_reserve(crate::shard::create_ledgers_bytes(
        dir,
        &catalogue.read(),
        &name,
    )) {
        Ok(held) => held,
        Err(e) => {
            return ShardResp::Refused(ShardError::Admission(
                crate::admission::AdmissionError::MemoryAtWrite(e),
            ));
        }
    };
    // Searches read the contract under this lock, so none sees half of the
    // change; nothing awaits while it is held.
    let mut index = arc.write_async().await;
    if index.dropped {
        return ShardResp::Refused(ShardError::NotFound { index: name });
    }
    // Not when it asks for what the copy has: an undo must get through.
    if plan_alter(&old, &contract) != AlterPlan::NoOp
        && let Err(e) = index.writable(&name)
    {
        return ShardResp::Refused(e);
    }
    // The coordinator is gone and its catalogue lock with it: an undo may
    // already have been here, and this change would land on top of it.
    if Arc::strong_count(&slot) == 1 {
        return ShardResp::Refused(ShardError::Unavailable);
    }
    let taken = match prepared {
        Some(p) => index
            .recode(p.codes)
            .map(|codes| Some(Prepared { codes, ..p }))
            .map_err(|e| e.to_string()),
        None => index.set_contract(contract).map(|()| None),
    };
    let back = match taken {
        Ok(back) => back,
        Err(why) => return ShardResp::Refused(ShardError::InvalidRequest(why)),
    };
    let list = |identity| {
        if let Some(entry) = catalogue.write().get_mut(&name) {
            entry.set_identity(identity);
        }
    };
    list(index.identity());
    let outcome = persist_registry(dir, catalogue);
    let Err(e) = outcome else {
        *slot.lock() = back;
        return ShardResp::Done;
    };
    if e.published {
        *slot.lock() = back;
        return ShardResp::Err(format!("vindex registry not made durable: {e}"));
    }
    let undone = match back {
        Some(p) => index.recode(p.codes).map(drop).map_err(|e| e.to_string()),
        None => index.set_contract(old),
    };
    list(index.identity());
    match undone {
        Ok(()) => ShardResp::Err(format!("vindex registry not updated: {e}")),
        Err(why) => ShardResp::Err(format!(
            "vindex registry not updated: {e}; the old contract was not put back: {why}"
        )),
    }
}

pub(in crate::shard) async fn on_vindex_drop(
    cx: WorkerCx<'_>,
    name: String,
    tenant: u128,
    credit: DropCredit,
    require_present: bool,
) -> ShardResp {
    crate::gate_at!(
        crate::failpoint::PlacementFailpoint::VindexDropHeld,
        &cx.dir.display().to_string()
    );
    let WorkerCx {
        vlog,
        provenance: cx_provenance,
        vindexes,
        catalogue,
        dir,
        quota,
        memory,
        tier,
        mmap_tier,
        mmap_graph,
        read_only,
        ..
    } = cx;

    let provenance = cx_provenance;
    match drop_vindex(
        vlog, vindexes, catalogue, dir, quota, &name, tenant, credit, tier, mmap_tier, mmap_graph,
        read_only, memory,
    )
    .await
    {
        Ok(true) => {
            crate::shard::blobs::collect_dropped_index_blobs(vlog, &name, provenance).await;
            ShardResp::Done
        }
        Ok(false) if require_present => ShardResp::Refused(ShardError::NotFound {
            index: name.clone(),
        }),
        Ok(false) => ShardResp::Done,
        Err(e) => ShardResp::Err(e),
    }
}

pub(in crate::shard) async fn on_vindex_list(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx {
        vindexes,
        catalogue,
        ..
    } = cx;

    // This one does take each index's lock: a LIST row wants the LSM state
    // (delta, runs, dead rows) that only the open index knows and the
    // mirror does not carry. Each lock is taken asynchronously, so a LIST
    // during a long walk on one index waits for that walk without holding
    // the runtime, and the row it then reports was measured; a row that
    // read "resident" with numbers it did not measure would be the worse
    // answer. Entries are cloned out from under the map first: the map's
    // lock is never held across an await.
    let resident: Vec<(String, VectorEntry)> = vindexes
        .read()
        .iter()
        .map(|(name, entry)| (name.clone(), Arc::clone(entry)))
        .collect();
    let mut rows: Vec<VindexRow> = Vec::with_capacity(resident.len());
    for (name, entry) in resident {
        let vindex = entry.read_async().await;
        let backend = &vindex.backend;
        let (_, run_live, run_dead) = backend.run_contents();
        rows.push(VindexRow {
            name,
            shards_resident: 1,
            shards_total: 1, // placeholder; the coordinator sets it
            dim: backend.dim() as u32,
            kind: vindex.kind,
            backend: backend.backend_byte(),
            n_vectors: backend.len() as u64,
            delta: backend.delta_len() as u64,
            runs: backend.run_count() as u64,
            run_rows: backend.run_rows() as u64,
            max_run_rows: backend.max_run_rows() as u64,
            run_debt_ratio: backend.run_debt_ratio(),
            run_live: run_live as u64,
            run_dead: run_dead as u64,
            tombs: backend.tombstone_count() as u64,
            base: backend.main_len() as u64,
        });
    }
    // Then the catalogue entries that are not resident. The catalogue was
    // built fail-closed at readiness and follows every create and drop, so a
    // control-plane read never has to reopen the registry on the shard
    // runtime. Everything beyond identity belongs to an open index and stays
    // zero; `shards_resident: 0` tells the reader it was not measured.
    let resident: std::collections::HashSet<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    let extra: Vec<VindexRow> = catalogue
        .read()
        .iter()
        .filter(|(name, _)| !resident.contains(name.as_str()))
        .map(|(name, identity)| VindexRow {
            name: name.clone(),
            shards_resident: 0,
            shards_total: 1, // placeholder; the coordinator sets it
            dim: identity.dim,
            kind: identity.kind,
            backend: u8::from(identity.disk),
            n_vectors: 0,
            delta: 0,
            runs: 0,
            run_rows: 0,
            max_run_rows: 0,
            run_debt_ratio: 0.0,
            run_live: 0,
            run_dead: 0,
            tombs: 0,
            base: 0,
        })
        .collect();
    rows.extend(extra);
    // Stable order so the TUI doesn't flicker between polls.
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    ShardResp::VindexList(rows)
}

pub(in crate::shard) async fn on_vindex_check(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx { vindexes, dir, .. } = cx;

    // Clone out from under a short map lock. Every operation after this point
    // is synchronous filesystem or graph work and belongs on the blocking
    // pool, including the registry read for an evicted index.
    let resident = vindexes.read().get(&name).cloned();
    let dir = dir.to_path_buf();
    match tokio::task::spawn_blocking(move || {
        let Some(entry) = resident else {
            // Not open. "No problems" about an index nobody looked at is
            // false green, so distinguish absent from committed but evicted.
            return match read_registry(&dir) {
                Ok(entries) if entries.iter().any(|e| e.name == name) => ShardResp::Problems(vec![
                    "not resident: not checked (its files were not opened)".to_owned(),
                ]),
                Ok(_) => ShardResp::Problems(Vec::new()),
                // A finding, not an error: naming the unreadable catalogue is
                // a complete fail-closed report rather than a shorter answer.
                Err(e) => ShardResp::Problems(vec![format!(
                    "vindex registry unreadable, cannot tell an absent index \
                     from an unchecked one: {e}"
                )]),
            };
        };

        // The disk check is O(rows + edges). Its read lock stays on this
        // blocking worker so unrelated traffic on the shard runtime proceeds.
        let vindex = entry.read();
        crate::search_gate_blocking_at!(
            crate::failpoint::SearchFailpoint::CheckHoldsTheIndexLock,
            &name
        );
        match &vindex.backend {
            VectorBackend::Disk(idx) => match idx.check() {
                Ok(p) => ShardResp::Problems(p),
                Err(e) => ShardResp::Err(format!("check failed: {e}")),
            },
            // A flat index holds no graph, runs or generation slots:
            // there is nothing on disk for a check to disagree with.
            VectorBackend::Flat(_) => ShardResp::Problems(Vec::new()),
        }
    })
    .await
    {
        Ok(resp) => resp,
        Err(e) => ShardResp::Err(format!("check worker task failed: {e}")),
    }
}

pub(in crate::shard) async fn on_wants_ivf(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx { vindexes, .. } = cx;

    let entry = vindexes.read().get(&name).cloned();
    match entry {
        Some(entry) => ShardResp::Count(u64::from(
            entry.with_read(|idx| idx.backend.wants_ivf()).await,
        )),
        None => ShardResp::Count(0),
    }
}

pub(in crate::shard) async fn on_snapshot_and_payload_indexes(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx {
        vlog,
        vindexes,
        dir,
        ..
    } = cx;

    // Forced: the log is written whatever its revision says, and every
    // payload index with it - this is asked for when a file may be missing.
    snapshot_and_payload_indexes(vlog, vindexes, dir, 0, &mut HashMap::new(), true).await;
    ShardResp::Done
}

pub(in crate::shard) async fn on_vindex_consolidate(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx {
        vindexes,
        dir,
        memory,
        tier,
        mmap_tier,
        mmap_graph,
        read_only,
        ..
    } = cx;

    match crate::shard::worker::vector::resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Err(e) => ShardResp::Refused(e),
        Ok(arc) => {
            if let Err(e) = arc.with_read(|idx| idx.writable(&name)).await {
                return ShardResp::Refused(e);
            }
            // `arc.write().backend.consolidate()` would hold the
            // per-vindex write lock for the WHOLE rebuild: every query to
            // that vindex would queue behind it. Measured on 4,000
            // vectors, a read waited 3.81s on a 3.81s consolidate. So the
            // explicit command takes the same off-thread path automatic
            // maintenance does, still under the process's fold budget. Its
            // threads follow the searches it would compete with
            // (`fold_pace`); its writes count as quiet: an operator asked
            // for this fold, usually right after the load it folds.
            let vdir = dir.join(format!("vindex-{name}"));
            let gate_key = name.clone();
            match try_off_thread_maintenance(
                &arc,
                "consolidate",
                true,
                super::super::VectorBackend::consolidate_begin,
                move |job| {
                    crate::gate_blocking_at!(
                        crate::failpoint::PlacementFailpoint::ConsolidateBuild,
                        &gate_key
                    );
                    let cap = crate::shard::fold_pace::fold_threads(&vdir, true);
                    job.build_with_thread_cap(&vdir, cap)
                },
                {
                    let key = name.clone();
                    move |b, built| {
                        let _engine_sync = crate::failpoint::EngineWalSync::enter(&key);
                        b.consolidate_finish(built)
                    }
                },
            )
            .await
            {
                Ok(MaintenanceOutcome::Ran) => {
                    // The maintenance path rebuilds the IVF router after a
                    // consolidate, and so does this command. An index
                    // consolidated by hand (an operator, a bulk load) with
                    // NO router would make every filtered search fall back
                    // to scanning the whole match set - measured: 19,976
                    // rows scored per shard on a 160k match set, i.e. all
                    // of it.
                    if arc.with_read(|idx| idx.backend.wants_ivf()).await {
                        let _ = try_off_thread_maintenance(
                            &arc,
                            "ivf",
                            true,
                            |b| b.ivf_begin(),
                            skeg_vector::IvfJob::build,
                            super::super::VectorBackend::ivf_finish,
                        )
                        .await;
                    }
                    ShardResp::Done
                }
                Ok(MaintenanceOutcome::NotNeeded) => ShardResp::Done,
                Ok(MaintenanceOutcome::BudgetBusy) => ShardResp::Refused(ShardError::Admission(
                    crate::admission::AdmissionError::MaintenanceBusy,
                )),
                Ok(MaintenanceOutcome::Failed) => {
                    ShardResp::Err("consolidate failed without an error detail".to_owned())
                }
                Err(e) => ShardResp::Err(e),
            }
        }
    }
}

pub(in crate::shard) async fn on_evict(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx {
        vindexes,
        catalogue,
        ..
    } = cx;

    // Only a disk index can be reopened. A flat index lives in RAM alone
    // and is in no registry, so evicting it would not close it but destroy
    // it, with its identity still answering "present". Decided from the
    // identity catalogue, never from the index itself: a search walk holds
    // the index's lock for its whole duration, and waiting on it here,
    // under the resident map's write lock, would park every request on the
    // shard.
    let flat = catalogue
        .read()
        .get(&name)
        .is_some_and(|identity| !identity.disk);
    if flat {
        return ShardResp::Refused(ShardError::InvalidRequest(format!(
            "vindex '{name}' is a flat index and lives in RAM only: it cannot be evicted"
        )));
    }
    // "Evicted" means the RAM is free, or the caller - a memory policy
    // under pressure - is told a lie at the worst moment: an entry removed
    // while a search still holds clones of the `Arc` leaves the memory
    // where it is, and the next request reopens a second copy beside it.
    // Under the map's write
    // lock no new clone can be taken (`resolve_vindex` clones under the
    // read lock), so a strong count of one means no request in flight
    // holds the copy: it is removed and dropped HERE, under the lock, and
    // its memory and its promise to the governor are gone before the
    // answer leaves. Any other count is a copy in use: Busy, nothing
    // touched, the RAM still counted, and a later request finds the copy
    // resident instead of reopening it. Files stay, so this is allowed in
    // serve mode. The identity catalogue is not touched either way: the
    // shard still holds the index.
    let mut resident = vindexes.write();
    match resident.get(&name) {
        None => ShardResp::Evicted(false),
        Some(entry) if super::super::index_is_busy_for_eviction(entry) => {
            ShardResp::Refused(ShardError::Busy)
        }
        Some(_) => {
            let last = resident.remove(&name);
            drop(last);
            ShardResp::Evicted(true)
        }
    }
}

pub(in crate::shard) async fn on_index_stats(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx { vindexes, .. } = cx;

    // Read off each index's mirror, never through its lock: a search walk
    // holds the lock for its whole duration and waiting on it would park
    // the shard's runtime . The mirror is
    // rewritten at every write guard's release, so it follows every
    // mutation; an index whose lock is held right now is reported as of
    // the previous write release, marked busy and not evictable this tick,
    // and still counted (left out,
    // the resident total read zero; snapshotted only when free, it
    // under-counted by two orders of magnitude).
    let rows: Vec<ShardIndexStats> = vindexes
        .read()
        .iter()
        .map(|(name, entry)| {
            let busy = super::super::index_is_busy_for_eviction(entry);
            let snap = entry.snapshot();
            ShardIndexStats {
                name: name.clone(),
                resident_bytes: snap.resident_bytes,
                bytes_ram: snap.bytes_ram,
                bytes_mapped: snap.bytes_mapped,
                query_cache_bytes: snap.query_cache_bytes,
                query_cache_budget: snap.query_cache_budget,
                last_access_ms: entry.last_access_ms(),
                vectors: snap.vectors,
                evictable: entry.evictable && !busy,
                busy,
            }
        })
        .collect();
    ShardResp::IndexStats(rows)
}

/// Test-only: one maintenance tick with a flush threshold of one row, so a
/// test can put a run on disk when it wants one instead of waiting for
/// the idle timer.
#[cfg(test)]
pub(in crate::shard) async fn on_flush_now(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx {
        vindexes,
        dir,
        memory,
        tier,
        mmap_tier,
        mmap_graph,
        read_only,
        ..
    } = cx;
    let Ok(Some(arc)) = get_or_reopen(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    else {
        return ShardResp::Err(format!("missing index: {name}"));
    };
    let vdir = dir.join(format!("vindex-{name}"));
    let ran = super::super::maintenance_tick_at(&arc, &vdir, 0, false, 1).await;
    ShardResp::Count(u64::from(ran == Some(super::super::Rung::Flush)))
}

/// Test-only, like the request it answers: readiness without loading.
#[cfg(test)]
pub(in crate::shard) async fn on_payload_loaded(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx { vindexes, .. } = cx;

    let entry = vindexes.read().get(&name).cloned();
    match entry {
        Some(entry) => ShardResp::Count(u64::from(entry.with_read(|idx| idx.payload_loaded).await)),
        None => ShardResp::Err(format!("missing index: {name}")),
    }
}

/// Test-only, like the request it answers: what one index holds, structure
/// by structure, and the credit it holds for it.
#[cfg(test)]
pub(in crate::shard) async fn on_census(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx {
        vindexes,
        catalogue,
        ..
    } = cx;
    let entry = vindexes.read().get(&name).cloned();
    let catalogued = catalogue
        .read()
        .get(&name)
        .map(|c| ("catalogue_memory", c.held(), c.held()));
    match entry {
        None if catalogued.is_some() => ShardResp::Census(catalogued.into_iter().collect()),
        Some(entry) => ShardResp::Census(
            entry
                .with_read(|idx| {
                    let mut out: Vec<(&'static str, u64, u64)> = match &idx.backend {
                        crate::shard::VectorBackend::Disk(i) => i
                            .census()
                            .into_iter()
                            .map(|(n, l, c)| (n, l as u64, c as u64))
                            .collect(),
                        crate::shard::VectorBackend::Flat(_) => Vec::new(),
                    };
                    let held = |r: &Option<crate::memory::MemoryReservation>| {
                        r.as_ref()
                            .map_or(0, crate::memory::MemoryReservation::bytes)
                    };
                    out.push(("memory", held(&idx.memory), held(&idx.memory)));
                    out.push((
                        "catalog_memory",
                        held(&idx.catalog_memory),
                        held(&idx.catalog_memory),
                    ));
                    out.push((
                        "payload_memory",
                        held(&idx.payload_memory),
                        held(&idx.payload_memory),
                    ));
                    let resident = idx.backend.approx_ram_bytes();
                    out.push(("resident_bytes", resident, resident));
                    out.extend(catalogued);
                    out
                })
                .await,
        ),
        None => ShardResp::Err(format!("missing index: {name}")),
    }
}

#[cfg(test)]
mod tests {
    use super::{INFO_WALK_MAX_ENTRIES, disk_bytes};

    /// The walk's bound is on entries read, the index's own included: one
    /// past it is no total, exactly at it is.
    #[test]
    fn the_disk_walk_gives_up_one_entry_past_its_bound() {
        let dir = tempfile::TempDir::new().unwrap();
        let junk = dir.path().join("junk");
        std::fs::create_dir(&junk).unwrap();
        // The top directory's one entry (`junk`) plus this many files.
        for i in 0..INFO_WALK_MAX_ENTRIES - 1 {
            std::fs::write(junk.join(format!("f{i}")), b"x").unwrap();
        }
        assert_eq!(
            disk_bytes(dir.path()).unwrap(),
            (INFO_WALK_MAX_ENTRIES - 1) as u64,
            "exactly at the bound the walk finishes with a total"
        );
        std::fs::write(junk.join("one-more"), b"x").unwrap();
        let err = disk_bytes(dir.path()).unwrap_err();
        assert!(
            err.to_string().contains("entries"),
            "one past the bound is no total, and says why: {err}"
        );
    }
}
