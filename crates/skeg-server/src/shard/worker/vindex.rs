//! The vindex lifecycle handlers: create, drop, list, check, consolidate,
//! evict, the registry snapshot, and the three small questions the
//! coordinator asks (wants IVF, payload loaded, index stats). Each is the
//! arm of `process` it came from, body unchanged, certified against
//! 4dad6de in the commit that cut it.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::RwLock;
use skeg_vector::{DiskVamanaIndex, FlatIndex, QuantKind};

use super::super::{
    BlobScope, DropCredit, IndexGeneration, MaintenanceOutcome, ShardError, ShardResp,
    VectorBackend, Vindex, VindexInfoAnswer, VindexInfoRow, VindexPresence, VindexRow, drop_vindex,
    get_or_reopen, persist_registry, read_payload_blob, read_registry,
    snapshot_and_payload_indexes, tenant_of_scoped_index, try_off_thread_maintenance,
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

/// Does this shard hold `name`? Resident, or named by the registry; read
/// without opening anything, so a create can ask every shard before it
/// fans out and refuse an existing name without touching it.
pub(in crate::shard) async fn on_vindex_exists(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx { vindexes, dir, .. } = cx;
    if vindexes.read().contains_key(&name) {
        return ShardResp::VindexExists(VindexPresence::Present);
    }
    ShardResp::VindexExists(match read_registry(dir) {
        Ok(entries) if entries.iter().any(|e| e.name == name) => VindexPresence::Present,
        Ok(_) => VindexPresence::Absent,
        Err(e) => VindexPresence::Unreadable(format!(
            "vindex registry unreadable, so whether '{name}' is here is unknown: {e}"
        )),
    })
}

/// `SKEG.VINDEX.INFO` on this shard.
///
/// Every number is read off what already exists: the open index, its files
/// on disk, the generation it was minted with (whose high 64 bits are the
/// mint time), and a bounded sample of its payload blobs. Nothing is
/// recorded for this command and no format changes. The read lock is held
/// only for the in-memory reads; the directory walk runs on the blocking
/// pool and the blob reads after the lock is gone.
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
        ..
    } = cx;

    let Some(arc) = get_or_reopen(vindexes, dir, tier, mmap_tier, mmap_graph, &name, memory).await
    else {
        // Absent, or present and unopenable? The catalogue decides, the
        // same way a drop and LiveIds decide it: `get_or_reopen` gives the
        // same `None` for both, and only one of them is "not found".
        return ShardResp::VindexInfo(match read_registry(dir) {
            Ok(entries) if entries.iter().any(|e| e.name == name) => VindexInfoAnswer::Unreadable(
                format!("vindex '{name}' is registered on this shard and did not open"),
            ),
            Ok(_) => VindexInfoAnswer::Absent,
            Err(e) => VindexInfoAnswer::Unreadable(format!(
                "vindex registry unreadable, so whether '{name}' is here is unknown: {e}"
            )),
        });
    };
    let (mut row, generation, sample, base_written) = {
        let idx = arc.read();
        let backend = &idx.backend;
        let (r, l, base_written) = match backend {
            VectorBackend::Disk(d) => (
                d.max_degree() as u32,
                d.l_search() as u32,
                d.base_graph_modified(),
            ),
            VectorBackend::Flat(_) => (0, 0, Ok(None)),
        };
        let row = VindexInfoRow {
            dim: backend.dim() as u32,
            kind: idx.kind,
            backend: backend.backend_byte(),
            r,
            l,
            generation: idx.generation.get(),
            count: backend.len() as u64,
            delta: backend.delta_len() as u64,
            runs: backend.run_count() as u64,
            tombs: backend.tombstone_count() as u64,
            base: backend.main_len() as u64,
            dirty: backend.has_unfolded_state(),
            bytes_disk: None,
            bytes_ram: backend.approx_ram_bytes(),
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
            return ShardResp::VindexInfo(VindexInfoAnswer::Unreadable(format!(
                "vindex '{name}': the base graph's metadata cannot be read: {e}"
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
    l_search: usize,
    generation: IndexGeneration,
) -> ShardResp {
    let WorkerCx {
        vindexes,
        dir,
        memory,
        ..
    } = cx;

    use std::collections::hash_map::Entry;
    // Kept for the rollback below: `name` is moved into `entry`.
    let created_name = name.clone();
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
                    // The disk tier is int8 by default; TurboQuant gives
                    // sub-int8 RAM on the live write path (it needs no trained
                    // codebook). f32/binary are flat-only -> fall back to int8.
                    let tier = match kind {
                        QuantKind::TurboQuant { .. } => kind,
                        _ => QuantKind::Int8,
                    };
                    let kind = tier.to_wire().expect("disk tier has a VINDEX wire kind");
                    match DiskVamanaIndex::create_empty_with_tier(&vdir, dim, l_search, tier) {
                        Ok(mut idx) => {
                            idx.set_auto_flush(false); // flushed off-thread by the loop
                            e.insert(Arc::new(RwLock::new(Vindex::new_at(
                                VectorBackend::Disk(Box::new(idx)),
                                kind,
                                generation,
                                Arc::clone(memory),
                            ))));
                            Ok(true)
                        }
                        Err(err) => Err(format!("vindex disk create failed: {err}")),
                    }
                }
            } else {
                e.insert(Arc::new(RwLock::new(Vindex::new_at(
                    VectorBackend::Flat(Box::new(FlatIndex::new(dim, kind))),
                    kind.to_wire().unwrap_or(0),
                    generation,
                    Arc::clone(memory),
                ))));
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
            if created_disk && let Err(e) = persist_registry(dir, vindexes) {
                vindexes.write().remove(&created_name);
                ShardResp::Err(format!("vindex registry not updated: {e}"))
            } else {
                ShardResp::Done
            }
        }
        Err(e) => ShardResp::Err(e),
    }
}

pub(in crate::shard) async fn on_vindex_drop(
    cx: WorkerCx<'_>,
    name: String,
    tenant: u128,
    credit: DropCredit,
    require_present: bool,
) -> ShardResp {
    let WorkerCx {
        vlog,
        vindexes,
        dir,
        quota,
        memory,
        tier,
        mmap_tier,
        mmap_graph,
        ..
    } = cx;

    match drop_vindex(
        vlog, vindexes, dir, quota, &name, tenant, credit, tier, mmap_tier, mmap_graph, memory,
    )
    .await
    {
        Ok(true) => ShardResp::Done,
        Ok(false) if require_present => ShardResp::Err(format!("vindex '{name}' not found")),
        Ok(false) => ShardResp::Done,
        Err(e) => ShardResp::Err(e),
    }
}

pub(in crate::shard) async fn on_vindex_list(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx {
        vindexes,
        dir,
        tier,
        ..
    } = cx;

    let vs = vindexes.read();
    let mut rows: Vec<VindexRow> = vs
        .iter()
        .map(|(name, entry)| {
            let vindex = entry.read();
            let backend = &vindex.backend;
            let (_, run_live, run_dead) = backend.run_contents();
            VindexRow {
                name: name.clone(),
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
            }
        })
        .collect();
    drop(vs);
    // Then the catalogue entries that are NOT resident. Only disk
    // indexes are ever in the registry, so backend is known; dim and
    // kind are recorded there too. Everything else is a property of the
    // open index and is left at zero - `shards_resident: 0` is what
    // tells the reader those zeros were not measured.
    //
    // Fail-closed, like the shard open and like VSEARCH: a registry
    // that will not parse must not become a silently shorter list,
    // which is indistinguishable from a store that lost indexes.
    let resident: std::collections::HashSet<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    let extra: Vec<VindexRow> = match read_registry(dir) {
        Ok(entries) => entries
            .into_iter()
            .filter(|e| !resident.contains(e.name.as_str()))
            .map(|e| VindexRow {
                name: e.name,
                shards_resident: 0,
                shards_total: 1, // placeholder; the coordinator sets it
                dim: e.dim as u32,
                // Resolved the way the open resolves it. A hardcoded
                // fallback made the same index report one kind while
                // evicted and another while resident, on any registry
                // entry old enough to predate the kind byte.
                kind: e.kind.unwrap_or_else(|| tier.to_wire().unwrap_or(1)),
                backend: 1,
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
            .collect(),
        Err(e) => {
            return ShardResp::Err(format!(
                "vindex registry unreadable, refusing to return a \
                 possibly short list: {e}"
            ));
        }
    };
    rows.extend(extra);
    // Stable order so the TUI doesn't flicker between polls.
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    ShardResp::VindexList(rows)
}

pub(in crate::shard) async fn on_vindex_check(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx { vindexes, dir, .. } = cx;

    // Cloned out from under a short read lock: the catalogue read below
    // is blocking I/O and must not happen with the map held.
    let resident = vindexes.read().get(&name).cloned();
    let Some(entry) = resident else {
        // Not open. "No problems" about an index nobody looked at is
        // the false green this command exists to prevent, so separate
        // the two reasons it can be missing: absent from the catalogue
        // (genuinely not here, and the coordinator already reports
        // that) versus committed but evicted (unchecked, and the report
        // has to say so instead of staying quiet).
        return match read_registry(dir) {
            Ok(entries) if entries.iter().any(|e| e.name == name) => ShardResp::Problems(vec![
                "not resident: not checked (its files were not opened)".to_owned(),
            ]),
            Ok(_) => ShardResp::Problems(Vec::new()),
            // A finding, not an error. The fail-closed rule forbids a
            // short answer that looks complete; a report that names the
            // damage IS complete, and this is the single most useful
            // thing CHECK could tell an operator.
            Err(e) => ShardResp::Problems(vec![format!(
                "vindex registry unreadable, cannot tell an absent index \
                 from an unchecked one: {e}"
            )]),
        };
    };
    let vindex = entry.read();
    match &vindex.backend {
        VectorBackend::Disk(idx) => match idx.check() {
            Ok(p) => ShardResp::Problems(p),
            Err(e) => ShardResp::Err(format!("check failed: {e}")),
        },
        // A flat index holds no graph, runs or generation slots:
        // there is nothing on disk for a check to disagree with.
        VectorBackend::Flat(_) => ShardResp::Problems(Vec::new()),
    }
}

pub(in crate::shard) async fn on_wants_ivf(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx { vindexes, .. } = cx;

    let vs = vindexes.read();
    match vs.get(&name) {
        Some(entry) => ShardResp::Count(u64::from(entry.read().backend.wants_ivf())),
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

    // Forced: no memo, so it always writes.
    snapshot_and_payload_indexes(vlog, vindexes, dir, 0, &mut HashMap::new()).await;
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
        ..
    } = cx;

    let entry = get_or_reopen(vindexes, dir, tier, mmap_tier, mmap_graph, &name, memory).await;
    match entry {
        None => ShardResp::Err(format!("vindex '{name}' not found")),
        Some(arc) => {
            // This used to be `arc.write().backend.consolidate()`, which
            // held the per-vindex write lock for the WHOLE rebuild: every
            // query to that vindex queued behind it. Measured on 4,000
            // vectors, a read waited 3.81s on a 3.81s consolidate. The
            // automatic maintenance path already did this right; the
            // explicit command did not.
            let vdir = dir.join(format!("vindex-{name}"));
            match try_off_thread_maintenance(
                &arc,
                "consolidate",
                true,
                |b| b.consolidate_begin(),
                move |job| job.build(&vdir),
                |b, built| b.consolidate_finish(built),
            )
            .await
            {
                Ok(MaintenanceOutcome::Ran) => {
                    // Same lesson as the comment above, in a different
                    // field: the maintenance path rebuilds the IVF
                    // router after a consolidate and the explicit
                    // command did not. An index consolidated by hand
                    // (an operator, a bulk load) was then left with NO
                    // router, so every filtered search fell back to
                    // scanning the whole match set - measured: 19,976
                    // rows scored per shard on a 160k match set, i.e.
                    // all of it. Rebuild it here too.
                    if arc.read().backend.wants_ivf() {
                        let _ = try_off_thread_maintenance(
                            &arc,
                            "ivf",
                            true,
                            |b| b.ivf_begin(),
                            |job| job.build(),
                            |b, built| b.ivf_finish(built),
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
    let WorkerCx { vindexes, .. } = cx;

    // Pop the entry without touching its files. In-flight ops keep their
    // cloned `Arc` alive and finish; the graph + tier + delta free when
    // the last clone drops. A later access reopens it via
    // `get_or_reopen`. Files stay, so this is allowed in serve mode.
    let removed = vindexes.write().remove(&name).is_some();
    ShardResp::Evicted(removed)
}

pub(in crate::shard) async fn on_index_stats(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx { vindexes, .. } = cx;

    let vs = vindexes.read();
    let rows: Vec<(String, usize, u64, usize, bool)> = vs
        .iter()
        .map(|(name, entry)| {
            let g = entry.read();
            // Only disk-backed indexes can be reopened after an evict;
            // a flat index lives only in RAM.
            let evictable = matches!(g.backend, VectorBackend::Disk(_));
            (
                name.clone(),
                g.backend.approx_ram_bytes() as usize,
                g.last_access_ms(),
                g.backend.len(),
                evictable,
            )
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
        ..
    } = cx;
    let Some(arc) = get_or_reopen(vindexes, dir, tier, mmap_tier, mmap_graph, &name, memory).await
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

    let vs = vindexes.read();
    match vs.get(&name) {
        Some(entry) => ShardResp::Count(u64::from(entry.read().payload_loaded)),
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
