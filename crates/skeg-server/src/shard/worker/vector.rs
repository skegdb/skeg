// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The vector data path handlers: vset, vdel, vsearch, vget, the version
//! probe, the samples the coordinator takes to train a router, live ids,
//! and the two collections a reshard reads. Index guards are released before
//! every unrelated await so one request cannot hold the index across I/O.

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use parking_lot::RwLock;
use skeg_vector::{PayloadRef, QuantKind, VectorVersion};

use crate::payload::{Filter, parse_fields};

use super::super::{
    Admitted, BlobScope, LiveIdsAnswer, MoveRow, PAYLOAD_DURABILITY, ShardError, ShardResp,
    StagePayloadError, VectorBackend, VectorEntry, VindexSet, attach_payloads, disk_quota_refused,
    ensure_payload_loaded, get_or_reopen, read_payload_blob, search_vindex, stage_payload_blob,
    unscope_key,
};
use super::WorkerCx;

/// The index a request named, or the reply the request gets instead: a
/// name the shard never had is `NotFound`, a name it has whose files will
/// not open (or a registry it cannot read) is `IndexUnreadable`, a server
/// fault, never "not found" (`get_or_reopen`
/// gave one `None` for both, and a corrupt index answered the client as if
/// it did not exist).
pub(in crate::shard) async fn resolve_vindex(
    vindexes: &RwLock<VindexSet>,
    dir: &Path,
    tier: QuantKind,
    mmap_tier: bool,
    mmap_graph: bool,
    read_only: bool,
    name: &str,
    memory: &Arc<crate::memory::MemoryGovernor>,
) -> Result<VectorEntry, ShardError> {
    // The error is the refusal itself, not the response carrying it: the
    // response enum is large, and a `Result` carrying it in its `Err` is
    // what clippy's `result_large_err` refuses at the release gate.
    match get_or_reopen(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, name, memory,
    )
    .await
    {
        Ok(Some(arc)) => Ok(arc),
        Ok(None) => Err(ShardError::NotFound {
            index: name.to_owned(),
        }),
        Err(why) => Err(why.into_error(name)),
    }
}

// The arguments are the request's fields; bundling them would be a second
// ShardReq.
#[allow(clippy::too_many_arguments)]
pub(in crate::shard) async fn on_vset(
    cx: WorkerCx<'_>,
    name: String,
    id: u64,
    vector: Vec<f32>,
    tenant: u128,
    limit: Option<u64>,
    disk_limit: Option<u64>,
    effect: crate::quota::QuotaEffect,
    version: Option<u64>,
    payload: Option<Bytes>,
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
        read_only,
        pressure,
        ..
    } = cx;

    // Parsed once, here: reused both for the upfront admission estimate
    // below and for the actual `payload.upsert` after the commit, so the fields a
    // write is admitted for are exactly the fields it indexes - never a
    // second, possibly different, parse of the same blob.
    let fields = payload.as_ref().map(|blob| parse_fields(blob));
    crate::gate_at!(
        crate::failpoint::PlacementFailpoint::VsetHeld,
        &format!("{name}#{id}")
    );

    // Outer read to look up the entry; clone the Arc and drop the
    // outer lock before taking the per-vindex write. This lets
    // another vindex's ops run in parallel with this one.
    let arc = match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Ok(arc) => arc,
        Err(e) => return ShardResp::Refused(e),
    };

    // ── Admission, under the write lock ──────────────────────────
    //
    // Everything that can REFUSE the write happens here, before a
    // single byte is staged: a refusal has to leave nothing behind,
    // and the cheapest way to guarantee that is to have written
    // nothing yet. The lock is dropped before the staging below, as
    // it must be - a parking_lot guard cannot be held across an
    // await - and the coordinator holds this row's stripe for the
    // whole span, so nothing else can write this id in between.
    let admitted: Result<Option<Admitted>, ShardError> = {
        let mut idx = arc.write_async().await;
        if let Err(e) = idx.writable(&name) {
            Err(e)
        } else if idx.backend.dim() != vector.len() {
            Err(ShardError::DimMismatch {
                index: name.clone(),
                expected: idx.backend.dim(),
                got: vector.len(),
            })
        } else if let Err(e) = crate::shard::vector::validate_finite_vector(&vector) {
            Err(e)
        } else if version.is_some_and(|v| v < idx.backend.version_of(id).get()) {
            // A relocation carrying a copy this shard has already
            // moved past. The engine would refuse the vector by
            // itself; what it cannot refuse is the rest of the write.
            // Refusing it HERE is what keeps the quota unspent, the
            // payload postings untouched and the blob unwritten - the
            // row that stands must not end up described by the
            // payload of the value it replaced.
            Ok(None)
        } else {
            // Quota: only a NEW id consumes a slot. Reserve before the
            // insert (race-free under this write lock) so an
            // over-limit insert is rejected without storing; an
            // overwrite never touches the quota. The effect decides
            // first: a moved or replicated row is new to THIS shard
            // and not to the tenant.
            //
            // `None` means nobody upstream is tracking this row's
            // versions - the hash-placed path, where the row never
            // moves - so this shard allocates one past whatever it
            // holds. Never zero: a legacy version would tie with the
            // copy already here and hand the decision back to write
            // order.
            let previous = idx.backend.version_of(id).get();
            if version.is_none() && previous == u64::MAX {
                // Saturating to the same version would tie with the copy
                // here and hand the outcome to write order; refused instead.
                return ShardResp::Refused(crate::shard::last_version_reached(&name, id));
            }
            let existed_before = idx.backend.contains(id);
            // `next()`, not `previous + 1`: it saturates. An index
            // that has issued 2^64 versions for one id has other
            // problems, but wrapping to zero would turn every later
            // row into a legacy one, and legacy loses to nothing -
            // so the write after the wrap would be silently dropped.
            let version = version.unwrap_or_else(|| VectorVersion::new(previous).next().get());
            let was_new = effect.charges(!existed_before);
            // The failpoint supplies a LIMIT, not a refusal: with a
            // ceiling of zero the real `try_add` below does the
            // refusing, so what a test exercises is the production
            // path and not a branch beside it. It exists because the
            // native listener is always tenant `0`, which has no
            // limits to be at, and putting the same refusal on both
            // wires is the whole question.
            let limit = if crate::fp_admission!(
                crate::failpoint::AdmissionFailpoint::QuotaRefusedAtVset,
                &name
            ) {
                Some(0)
            } else {
                limit
            };
            // Counted whether or not a ceiling exists, because the ceiling
            // can arrive later: without the count, `SKEG.QUOTA.SET` on a
            // tenant that wrote while it had none would find a counter at
            // zero and hand it another `max_vectors` rows on top of the
            // ones it already holds - a hard quota that only becomes one
            // at the next restart, when the readiness barrier recounts the
            // store. `u64::MAX` is "no ceiling": the charge still happens,
            // and only the comparison is vacuous.
            if was_new && quota.try_add(tenant, 1, limit.unwrap_or(u64::MAX)).is_err() {
                let max = limit.unwrap_or(u64::MAX);
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::QuotaRefused);
                return ShardResp::Refused(ShardError::Admission(
                    crate::admission::AdmissionError::QuotaExceeded { tenant, limit: max },
                ));
            }
            // Memory admission, same shape as the quota above and for
            // the same reason: refuse BEFORE storing. The cost is what
            // the delta will hold - f32 per dimension - and it is
            // charged against a promise covering the whole delta, not
            // this row, so the bound is on the buffer rather than on
            // the request.
            let want =
                idx.backend.resident_bytes() + (vector.len() * std::mem::size_of::<f32>()) as u64;
            // The failpoint stands in for the governor's answer, the
            // way the ingress one stands in for a full class: really
            // exhausting a process-wide headroom from inside a test
            // that runs beside others is not something a test may do.
            // What it does NOT stand in for is anything after this
            // point - the refund, the counter, the reply - which is
            // the part under test.
            let forced = crate::fp_admission!(
                crate::failpoint::AdmissionFailpoint::MemoryRefusedAtVset,
                &name
            )
            .then_some(crate::memory::MemoryRejected::NoHeadroom {
                reserved: 0,
                requested: want,
                usable: 0,
            });
            let payload_want = fields.as_ref().map(|fs| {
                idx.payload
                    .payload_heap_bytes()
                    .saturating_add(crate::payload::PayloadIndex::estimate_upsert_bytes(fs))
            });
            let rejected = forced
                .or_else(|| {
                    pressure?;
                    idx.leaves_room_to_flush(memory, want, payload_want).err()
                })
                .or_else(|| idx.reserve_write_memory(memory, want, payload_want).err());
            if let Some(rejected) = rejected {
                if let Some(pressure) = pressure
                    && idx.backend.delta_len() > crate::shard::SMALL_FLUSH_ROWS
                {
                    pressure.press(&name);
                }
                if was_new {
                    quota.sub(tenant, 1);
                }
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::MemoryRefused);
                return ShardResp::Refused(ShardError::Admission(
                    crate::admission::AdmissionError::MemoryAtWrite(rejected),
                ));
            }
            Ok(Some(Admitted {
                version,
                previous: existed_before.then_some(previous),
                charged: was_new,
                generation: idx.generation,
            }))
        }
    };
    let admitted = match admitted {
        // Typed all the way out: what refused is a fact about the
        // request, and turning it into prose here is what left the
        // two wires unable to agree about it.
        Err(e) => return ShardResp::Refused(e),
        // Not an error. The caller is a relocation and what it wants
        // is for the newest copy of the row to be the one that
        // stands, which it is.
        Ok(None) => return ShardResp::Done,
        Ok(Some(a)) => a,
    };
    let scope = BlobScope {
        tenant,
        generation: admitted.generation,
        name: &name,
    };
    let refund = |a: &Admitted| {
        if a.charged {
            quota.sub(tenant, 1);
        }
    };

    // ── Stage the blob, before anything is published ─────────
    //
    // The blob goes to the key of the version this write is ABOUT to
    // take, which no live row carries yet: a search walks live ids and
    // a payload read is keyed by the row's version, so nothing can
    // reach it. That is what makes it safe to write first - and
    // writing first is what makes the pair atomic without an fsync,
    // because the record that publishes the row is then the only step
    // that has to survive.
    let staged = match &payload {
        Some(blob) => stage_payload_blob(vlog, scope, id, admitted.version, blob, disk_limit).await,
        // A payload-less overwrite keeps the payload the row already
        // had, which means CARRYING it to the new version's key.
        // Skipped for a row this shard did not already hold - every
        // insert, and every arriving relocation - so those pay no
        // lookup for a blob that cannot exist.
        //
        // Charged against the same limit as a supplied payload: the
        // carried copy is a second physical key until the reclaim after the commit frees the
        // one it supersedes (`docs/adr-payload-transaction.md`, "Disk
        // quota"), so a tenant sitting exactly at its limit can see a
        // payload-less overwrite refused for the width of that
        // window. That is the documented margin, not a bypass -
        // bypassing it here would let an overwrite grow a tenant's
        // resident bytes with nothing counting them.
        None => match admitted.previous.filter(|&v| v != admitted.version) {
            Some(old) => match read_payload_blob(vlog, scope, id, old).await {
                Ok(Some(blob)) => {
                    skeg_telemetry::tick_counter(
                        skeg_telemetry::Counter::PayloadBlobsCarriedForward,
                    );
                    stage_payload_blob(vlog, scope, id, admitted.version, &blob, disk_limit).await
                }
                Ok(None) => Ok(false),
                Err(e) => Err(StagePayloadError::Other(e)),
            },
            None => Ok(false),
        },
    };
    let staged = match staged {
        Ok(staged) => staged,
        Err(StagePayloadError::DiskQuota { needed }) => {
            refund(&admitted);
            return disk_quota_refused(tenant, disk_limit, needed);
        }
        Err(StagePayloadError::Other(e)) => {
            refund(&admitted);
            return match crate::shard::memory_refused(&e) {
                Some(why) => ShardResp::Refused(ShardError::Admission(
                    crate::admission::AdmissionError::MemoryAtWrite(why),
                )),
                None => ShardResp::Err(format!("vset payload failed: {e}")),
            };
        }
    };
    let payload_ref = if staged {
        PayloadRef::Blob(admitted.version)
    } else {
        PayloadRef::Cleared
    };

    // ── The commit point ─────────────────────────────────────
    let committed = {
        let mut idx = arc.write_async().await;
        // The failpoint takes the SAME branch a failing insert takes,
        // rather than returning early: the error path below is what
        // retracts the staged blob, and a test that bypassed it would
        // certify a recovery the real failure never reaches.
        let gate: Result<(), &'static str> = crate::fp_check_at!(
            crate::failpoint::WriteFailpoint::VectorCommit,
            &name,
            Err("failpoint: vector commit refused")
        );
        let engine_sync = crate::failpoint::EngineWalSync::enter(&name);
        let result = match gate {
            Ok(()) => idx
                .backend
                .insert(
                    id,
                    &vector,
                    VectorVersion::new(admitted.version),
                    payload_ref,
                )
                .map_err(|e| e.to_string()),
            Err(e) => Err(e.to_owned()),
        };
        drop(engine_sync);
        match result {
            Ok(()) => {
                // ── Post-commit ──────────────────────────────
                //
                // The record is durable. Indexing the payload's fields
                // is what makes it FILTERABLE, and a filter that
                // cannot see a row is a wrong answer - but it is a
                // recoverable one: the postings rebuild from the blobs
                // at the next open. Reporting the write as failed
                // would not be recoverable, because the client would
                // believe a durable row is not there.
                let applied: Result<(), &'static str> = crate::fp_check_at!(
                    crate::failpoint::WriteFailpoint::PayloadApply,
                    &name,
                    Err("failpoint: payload apply refused")
                );
                match applied {
                    Ok(()) => {
                        if let Some(fs) = fields {
                            idx.payload.upsert(id, fs);
                        }
                    }
                    Err(e) => {
                        skeg_telemetry::tick_counter(
                            skeg_telemetry::Counter::PayloadPostCommitFailures,
                        );
                        tracing::error!(
                            index = %name,
                            id,
                            error = e,
                            "vector committed but its payload fields were not indexed: \
                             filtered searches will miss this row until the postings \
                             are rebuilt"
                        );
                    }
                }
                // Applying can decline the fields after the vector has
                // committed.  In that case the old payload index is still
                // the truth, so release the speculative admission rather
                // than making a recoverable post-commit fault consume a
                // governor chunk until an unrelated later write.
                let want = idx.payload.payload_heap_bytes();
                if let Err(e) = idx.reserve_payload_memory(memory, want) {
                    tracing::warn!(
                        index = %name,
                        error = %e,
                        "payload memory promise could not be trued up after a write: \
                         it stays at its wider estimate until the next write recomputes it"
                    );
                }
                Ok(())
            }
            Err(e) => {
                refund(&admitted);
                Err(format!("vset failed: {e}"))
            }
        }
    };
    if let Err(e) = committed {
        // The commit failed after the blob was staged. No row names it - the
        // version was never published - so it is reclaimable now,
        // not at the next open. Left in place it is the documented
        // margin for ONE failure; but a transient failure that
        // recurs stages a fresh orphan per attempt on a fresh id,
        // and walks the tenant to its disk limit with no live row
        // to show for it - a persistent quota refusal born from a
        // passing error. Measured in tests/payload_disk_quota.rs.
        //
        // If the retraction itself fails the orphan stays, and the
        // next open reclaims it as before: that path is the margin,
        // and it must not turn the commit error into a different one.
        if staged
            && let Err(retract) = vlog
                .del(&scope.key(id, admitted.version), PAYLOAD_DURABILITY)
                .await
        {
            tracing::warn!(
                index = %name,
                id,
                version = admitted.version,
                error = %retract,
                "vector commit failed and the staged payload blob could not be \
                 retracted: it stays charged until the next open reclaims it"
            );
        }
        return ShardResp::Err(e);
    }

    // ── Reclaim what the commit superseded ───────────────────
    //
    // Past the commit point. Nothing here may fail the call: the row
    // is durable and readable, and telling the client otherwise
    // invites a retry of a write that has already happened. What is
    // left behind is a blob no live row names - reclaimable garbage,
    // collected at the next open.
    if let Some(old) = admitted.previous.filter(|&v| v != admitted.version) {
        let refused = crate::fp_check_at!(
            crate::failpoint::WriteFailpoint::PayloadPostCommitCleanup,
            &name,
            Err("failpoint: post-commit blob cleanup refused".to_owned())
        );
        let outcome = if let Err(e) = refused {
            Err(e)
        } else {
            let mut out = Ok(());
            for key in std::iter::once(scope.key(id, old)).chain(scope.legacy_key(id)) {
                if let Err(e) = vlog.del(&key, PAYLOAD_DURABILITY).await {
                    out = Err(format!("{e}"));
                    break;
                }
            }
            out
        };
        if let Err(e) = outcome {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::PayloadPostCommitFailures);
            tracing::error!(
                index = %name,
                id,
                error = %e,
                "vector committed but the payload blob it superseded was not \
                 reclaimed; it will be collected at the next open"
            );
        }
    }
    ShardResp::Done
}

pub(in crate::shard) async fn on_vdel(
    cx: WorkerCx<'_>,
    name: String,
    id: u64,
    tenant: u128,
    effect: crate::quota::QuotaEffect,
    version: Option<u64>,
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
        read_only,
        ..
    } = cx;

    match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Err(e) => ShardResp::Refused(e),
        Ok(arc) => {
            // Delete the vector and drop its payload postings under one
            // lock; the blob in the vLog is reclaimed by the await below.
            let outcome = {
                let mut g = arc.write_async().await;
                let generation = g.generation;
                if let Err(e) = g.writable(&name) {
                    Err(ShardResp::Refused(e))
                }
                // `version: None` with `effect: Delete` means the
                // coordinator's owner map had nothing to say about
                // this id (unrouted, or not migrated here yet): this
                // shard - the one `point_shard` would send an
                // unrouted write to - is the only authority on
                // whether it holds the row at all, and this is that
                // check, under the same write lock the delete would
                // take. An id it never held gets a no-op: no
                // version allocated, no WAL record, no tombstone. A
                // relocation (`Move`/`Replica`) always carries its own
                // version and never reaches this path.
                else if version.is_none()
                    && matches!(effect, crate::quota::QuotaEffect::Delete)
                    && !g.backend.contains(id)
                {
                    Ok((Ok(false), 0, generation))
                } else {
                    // The version of the copy being removed, read
                    // BEFORE the tombstone lands on top of it: after
                    // the delete `version_of` answers about the
                    // tombstone, and the blob is filed under the row.
                    let held = g.backend.version_of(id).get();
                    if version.is_none() && held == u64::MAX {
                        return ShardResp::Refused(crate::shard::last_version_reached(&name, id));
                    }
                    // Saturating, same reason as the write path.
                    let version =
                        version.map_or_else(|| VectorVersion::new(held).next(), VectorVersion::new);
                    // Admission BEFORE any mutation. `remove` only ever
                    // shrinks `by_field`/`by_id`, but shadowing a mapped
                    // posting so a filtered search stops finding it (see
                    // `estimate_remove_growth_bytes`) can grow the heap -
                    // the one way a delete grows what it is deleting
                    // from. Refusing AFTER the vector side is already
                    // tombstoned would leave the delete half-applied: gone
                    // from the vector backend, still searchable through a
                    // stale disk posting the shadow update never landed to
                    // hide. So this is decided first, and a refusal here
                    // touches neither the vector nor the payload.
                    let growth = g.payload.estimate_remove_growth_bytes(id);
                    let want = g.payload.payload_heap_bytes().saturating_add(growth);
                    if let Err(e) = g.reserve_payload_memory(memory, want) {
                        Err(ShardResp::Refused(ShardError::Admission(
                            crate::admission::AdmissionError::MemoryAtWrite(e),
                        )))
                    } else {
                        let r = g.backend.delete(id, version);
                        if matches!(r, Ok(true)) {
                            g.payload.remove(id);
                            // Settles to exactly `want` (the
                            // reservation just admitted), asserted
                            // rather than assumed - the same
                            // discipline every other true-up here
                            // follows.
                            let settled = g.payload.payload_heap_bytes();
                            if let Err(e) = g.reserve_payload_memory(memory, settled) {
                                tracing::warn!(
                                    index = %name,
                                    error = %e,
                                    "payload memory promise could not be trued up \
                                     after a delete: it stays at its wider estimate \
                                     until the next write recomputes it"
                                );
                            }
                        }
                        Ok((r, held, generation))
                    }
                }
            };
            let (result, held, generation) = match outcome {
                Err(refused) => return refused,
                Ok(outcome) => outcome,
            };
            match result {
                Ok(existed) => {
                    if existed {
                        if effect.credits() {
                            quota.sub(tenant, 1);
                        }
                        let scope = BlobScope {
                            tenant,
                            generation,
                            name: &name,
                        };
                        // Past the commit point. The tombstone is
                        // durable and the row is gone from every
                        // reader; reclaiming its blob is cleanup, and
                        // reporting a failure here told the client a
                        // delete had not happened when it had. What is
                        // left is a blob no live row names -
                        // reclaimable garbage, collected at the next
                        // open. Harmless when the id never had one
                        // (del returns false).
                        let outcome: Result<(), String> = if let Err(e) = crate::fp_check_at!(
                            crate::failpoint::WriteFailpoint::VdelBlobDelete,
                            &name,
                            Err("failpoint: blob reclamation refused".to_owned())
                        ) {
                            Err(e)
                        } else {
                            let mut out = Ok(());
                            for key in
                                std::iter::once(scope.key(id, held)).chain(scope.legacy_key(id))
                            {
                                if let Err(e) = vlog.del(&key, PAYLOAD_DURABILITY).await {
                                    out = Err(format!("{e}"));
                                    break;
                                }
                            }
                            out
                        };
                        if let Err(e) = outcome {
                            skeg_telemetry::tick_counter(
                                skeg_telemetry::Counter::PayloadPostCommitFailures,
                            );
                            tracing::error!(
                                index = %name,
                                id,
                                error = %e,
                                "row deleted but its payload blob was not reclaimed; \
                                 it will be collected at the next open"
                            );
                        }
                    }
                    ShardResp::Existed(existed)
                }
                Err(e) => ShardResp::Err(format!("vdel failed: {e}")),
            }
        }
    }
}

// The arguments are the request's fields; bundling them would be a second
// ShardReq.
#[allow(clippy::too_many_arguments)]
pub(in crate::shard) async fn on_vsearch(
    cx: WorkerCx<'_>,
    name: String,
    query: Vec<f32>,
    k: usize,
    l_search: u32,
    tenant: u128,
    want_payload: bool,
    filter: Option<Filter>,
    explain: bool,
    authority: Option<crate::shard::Authority>,
    diag: crate::diag_timing::Tag,
    wanted: Option<&tokio::sync::oneshot::Sender<ShardResp>>,
) -> ShardResp {
    let mut trace = crate::diag_timing::TaskTrace::start(diag);
    let resp = vsearch_on_shard(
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
        &mut trace,
        wanted,
    )
    .await;
    trace.finish(match resp {
        ShardResp::Vsearch(..) => "ok",
        ShardResp::VsearchRefused(..) | ShardResp::Refused(_) => "refused",
        _ => "err",
    });
    resp
}

#[allow(clippy::too_many_arguments)] // on_vsearch's, plus the trace
async fn vsearch_on_shard(
    cx: WorkerCx<'_>,
    name: String,
    query: Vec<f32>,
    k: usize,
    l_search: u32,
    tenant: u128,
    want_payload: bool,
    filter: Option<Filter>,
    explain: bool,
    authority: Option<crate::shard::Authority>,
    trace: &mut crate::diag_timing::TaskTrace,
    wanted: Option<&tokio::sync::oneshot::Sender<ShardResp>>,
) -> ShardResp {
    let WorkerCx {
        vlog,
        vindexes,
        dir,
        vsearch_pool,
        memory,
        tier,
        mmap_tier,
        mmap_graph,
        read_only,
        ..
    } = cx;

    // One path whether or not there is a worker pool. Written out
    // separately, the pooled and inline versions would let a change to
    // one miss the other and only show up in production, where
    // `workers > 0`, and never in a dev run, where it is 0.
    let arc = match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Ok(arc) => arc,
        Err(e) => return ShardResp::Refused(e),
    };
    // A test parks the worker here to produce a shard that never
    // answers, which is the only way to prove the caller's deadline
    // is real and not just a number in a config.
    crate::search_gate_at!(crate::failpoint::SearchFailpoint::ShardHoldsTheReply, &name);
    // A filter reads the payload index; rebuild it from blobs first
    // (async, before the blocking walk) if this vindex was just
    // recovered from disk.
    //
    // Not for a `k` of zero. That search is answered before the filter is
    // ever evaluated, so the rebuild - every live id, every blob - would
    // buy nothing and EXPLAIN would still report "nothing ran". `k` is
    // tested before the clamp because the clamp never turns a nonzero `k`
    // into zero. The checks that come first (the index exists, its
    // dimension matches) are unchanged and still run for `k` zero.
    // The dimension is checked here as well as in `search_vindex`: a
    // request that is about to be refused must not first pay the
    // payload-index load below (every live id, every blob after a reopen).
    // Same message as the check that stays in `search_vindex`, so the wire
    // sees one refusal wherever it is raised.
    trace.reading();
    let (dim, identity) = {
        let idx = arc.read_async().await;
        trace.read();
        (idx.backend.dim(), idx.identity())
    };
    if dim != query.len() {
        return ShardResp::VsearchRefused(
            ShardError::DimMismatch {
                index: name.clone(),
                expected: dim,
                got: query.len(),
            },
            identity,
        );
    }
    if let Err(e) = crate::shard::vector::validate_finite_vector(&query) {
        return ShardResp::VsearchRefused(e, identity);
    }
    let mut payload_index_ns = None;
    if k > 0 && filter.is_some() {
        let t0 = std::time::Instant::now();
        match ensure_payload_loaded(
            vlog,
            &dir.join(format!("vindex-{name}")),
            &arc,
            tenant,
            &name,
            false,
            memory,
        )
        .await
        {
            // Only the search that actually paid the load reports it.
            Ok(true) => payload_index_ns = Some(t0.elapsed().as_nanos() as u64),
            Ok(false) => {}
            Err(e) => return ShardResp::Err(e),
        }
    }
    // The walk runs under the write lock; the guard is dropped before
    // any payload `await`, on both routes. Each hit's version and the
    // copy's identity are read under it, with the scores.
    //
    // Cloned because the pooled route MOVES `arc` into the worker
    // closure, and the versions are checked again on the same entry once
    // the payloads are attached.
    let versioned = arc.clone();
    let tag = trace.tag();
    trace.waiting();
    let hits = match vsearch_pool {
        Some(pool) => {
            let walk_name = name.clone();
            let authority = authority.clone();
            let reply = match pool.submit(move || {
                let dequeued = crate::diag_timing::now();
                let mut idx = arc.write();
                let lock_acquired = crate::diag_timing::now();
                // A test parks the walk here, with the index's write lock
                // held, to prove the shard's runtime does not wait on it:
                // eviction, index stats and KV must answer meanwhile.
                crate::search_gate_blocking_at!(
                    crate::failpoint::SearchFailpoint::WalkHoldsTheIndexLock,
                    &walk_name
                );
                let out = search_vindex(
                    &mut idx,
                    &walk_name,
                    &query,
                    k,
                    l_search,
                    &filter,
                    authority.as_ref(),
                );
                walked(tag, dequeued, lock_acquired);
                out
            }) {
                Ok(reply) => reply,
                Err(e) => return ShardResp::Err(e.to_owned()),
            };
            match reply.await {
                Ok(inner) => inner,
                Err(_) => return ShardResp::Err("vsearch worker task failed".to_owned()),
            }
        }
        // Inline mode (no pool): the walk itself runs on the runtime, which
        // is what inline mode means; the acquisition still does not block.
        None => {
            arc.with_write(|idx| {
                let lock_acquired = crate::diag_timing::now();
                let out =
                    search_vindex(idx, &name, &query, k, l_search, &filter, authority.as_ref());
                walked(tag, 0, lock_acquired);
                out
            })
            .await
        }
    };
    // A test parks the search here, the walk's guard released, to land a
    // write on a row the walk scored.
    crate::search_gate_at!(
        crate::failpoint::SearchFailpoint::WalkReleasedTheIndex,
        &name
    );
    match hits {
        Err(e) => ShardResp::Err(e),
        // Fetch a payload per local hit; some get trimmed by the global
        // top-k merge, but k is small. Route the final-k by id if it
        // ever bites.
        Ok((hits, mut stats, generation, identity)) => {
            // `search_vindex` builds the stats and never saw this phase.
            stats.payload_index_ns = payload_index_ns;
            let scope = BlobScope {
                tenant,
                generation,
                name: &name,
            };
            // The attach is a phase only when there is something to
            // attach: WITHPAYLOAD on a search with no hit reads no blob.
            let attaching = want_payload && !hits.is_empty();
            let t_payload = std::time::Instant::now();
            match attach_payloads(vlog, scope, hits, want_payload, wanted, memory).await {
                Ok((mut out, overhead)) => {
                    stats.payload_ns = attaching.then(|| t_payload.elapsed().as_nanos() as u64);
                    // A row written since it was scored answers nothing: its
                    // score belongs to a version the shard no longer holds,
                    // and relabelling it would pair the two.
                    {
                        let idx = versioned.read_async().await;
                        out.retain(|&(id, _, version, _)| {
                            idx.backend.version_of(id).get() == version
                        });
                    }
                    ShardResp::Vsearch(
                        out.into_iter()
                            .map(|(id, score, version, blob)| (id, score, blob, version))
                            .collect(),
                        explain.then_some(stats),
                        identity,
                        overhead,
                    )
                }
                Err(ShardError::Storage(e)) => ShardResp::Err(e),
                Err(e) => ShardResp::Refused(e),
            }
        }
    }
}

pub(in crate::shard) async fn on_vget(cx: WorkerCx<'_>, name: String, id: u64) -> ShardResp {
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

    match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Err(e) => ShardResp::Refused(e),
        Ok(arc) => {
            let idx = arc.read_async().await;
            let got = idx.backend.get(id);
            drop(idx);
            crate::search_gate_at!(crate::failpoint::SearchFailpoint::ShardHoldsTheRead, &name);
            match got {
                Ok(v) => ShardResp::Vector(v),
                Err(e) => ShardResp::Err(format!("vget failed: {e}")),
            }
        }
    }
}

/// How many times a whole-row read starts again when the row moved under it,
/// before it answers `RowKeptChanging`.
const ROW_READ_ATTEMPTS: u32 = 3;

/// `VGET ... WITHPAYLOAD`: the row's vector, its version and the index's
/// generation under one read guard, then the payload filed under that
/// version, then the three checked again. The payload is read with no guard
/// held, as a search reads it: an overwrite, a delete, or a drop and
/// re-create of the index can land in between, and each changes the live
/// state, the version or the generation. A read that sees any of them moved
/// starts again, at most [`ROW_READ_ATTEMPTS`] times, then answers
/// `RowKeptChanging`, retryable:
/// it never pairs a vector with a payload of another version or another
/// incarnation.
pub(in crate::shard) async fn on_vget_with_payload(
    cx: WorkerCx<'_>,
    name: String,
    id: u64,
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
    let tenant = unscope_key(&name).0;
    for _ in 0..ROW_READ_ATTEMPTS {
        let arc = match resolve_vindex(
            vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
        )
        .await
        {
            Err(e) => return ShardResp::Refused(e),
            Ok(arc) => arc,
        };
        let (vector, version, generation) = {
            let idx = arc.read_async().await;
            match idx.backend.get(id) {
                Ok(v) => (v, idx.backend.version_of(id).get(), idx.generation),
                Err(e) => return ShardResp::Err(format!("vget failed: {e}")),
            }
        };
        drop(arc);
        let payload = match vector {
            None => None,
            Some(_) => {
                let scope = BlobScope {
                    tenant,
                    generation,
                    name: &name,
                };
                match read_payload_blob(vlog, scope, id, version).await {
                    Ok(p) => p,
                    Err(e) => return ShardResp::Err(e.to_string()),
                }
            }
        };
        crate::search_gate_at!(
            crate::failpoint::SearchFailpoint::RowReadBeforeRecheck,
            &name
        );
        // Gone since the first look is a change, and the next attempt
        // answers it as a missing index. Any other failure is the shard's
        // own and is answered as it is, never as contention.
        let unchanged = match resolve_vindex(
            vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
        )
        .await
        {
            Err(ShardError::NotFound { .. }) => false,
            Err(e) => return ShardResp::Refused(e),
            Ok(now) => {
                let idx = now.read_async().await;
                idx.generation.get() == generation.get()
                    && idx.backend.version_of(id).get() == version
                    && idx.backend.contains(id) == vector.is_some()
            }
        };
        if unchanged {
            return ShardResp::RowRead(Some(Box::new(crate::shard::conversion::RowRead {
                vector,
                version,
                generation: generation.get(),
                payload,
            })));
        }
    }
    ShardResp::Refused(ShardError::RowKeptChanging {
        attempts: ROW_READ_ATTEMPTS,
    })
}

pub(in crate::shard) async fn on_still_current(
    cx: WorkerCx<'_>,
    name: String,
    id: u64,
    version: u64,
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

    match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Err(e) => ShardResp::Refused(e),
        Ok(arc) => {
            let idx = arc.read_async().await;
            // Live AND unchanged. Not "version has not advanced": a
            // fold drops a tombstone along with the rows it masked, so
            // a deleted row can read back as version 0 - lower than
            // what the mover carries, not higher. Liveness is the
            // question, and the version answers the other half.
            ShardResp::Existed(
                idx.backend.contains(id) && idx.backend.version_of(id).get() == version,
            )
        }
    }
}

pub(in crate::shard) async fn on_sample_vectors(
    cx: WorkerCx<'_>,
    name: String,
    count: usize,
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

    match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Err(e) => ShardResp::Refused(e),
        Ok(arc) => {
            let idx = arc.read_async().await;
            let dim = idx.backend.dim() as u32;
            let ids = idx.backend.live_ids();
            let stride = (ids.len() / count.max(1)).max(1);
            let mut out = Vec::with_capacity(count.min(ids.len()) * dim as usize);
            let mut err = None;
            for id in ids.into_iter().step_by(stride).take(count) {
                match idx.backend.get(id) {
                    Ok(Some(v)) => out.extend_from_slice(&v),
                    Ok(None) => {}
                    Err(e) => {
                        err = Some(format!("sample read failed: {e}"));
                        break;
                    }
                }
            }
            match err {
                Some(e) => ShardResp::Err(e),
                None => ShardResp::Sample(out, dim),
            }
        }
    }
}

pub(in crate::shard) async fn on_graph_sample(
    cx: WorkerCx<'_>,
    name: String,
    count: usize,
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

    match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Err(e) => ShardResp::Refused(e),
        Ok(arc) => {
            let idx = arc.read_async().await;
            match &idx.backend {
                VectorBackend::Disk(i) => {
                    let (nodes, edges) = i.graph_sample(count);
                    ShardResp::Graph(nodes, edges)
                }
                VectorBackend::Flat(_) => ShardResp::Err("flat backend has no graph".into()),
            }
        }
    }
}

pub(in crate::shard) async fn on_live_ids(cx: WorkerCx<'_>, name: String) -> ShardResp {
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

    match get_or_reopen(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Ok(Some(arc)) => {
            let idx = arc.read_async().await;
            ShardResp::LiveIds(LiveIdsAnswer::Held {
                ids: idx
                    .backend
                    .live_ids_with_versions()
                    .into_iter()
                    .map(|(id, v)| (id, v.get()))
                    .collect(),
                high_water: idx.backend.max_version().get(),
            })
        }
        // Absent, or present and unopenable: `get_or_reopen` says which.
        Ok(None) => ShardResp::LiveIds(LiveIdsAnswer::Absent),
        Err(why) => ShardResp::LiveIds(LiveIdsAnswer::Unreadable(why)),
    }
}

/// Ids a reshard page may LOOK AT for each row it is allowed to return.
///
/// The page's real cost is here: one row read and one assignment per id
/// examined, against one entry in the answer per id moved. Sized so that a
/// population where nothing moves still advances a page at a time instead of
/// being walked whole under one lock.
pub(in crate::shard) async fn on_collect_moves(
    cx: WorkerCx<'_>,
    name: String,
    centroids: Arc<crate::router::Router>,
    own: u8,
    after: Option<u64>,
    limit: usize,
    tenant: u128,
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

    match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Err(e) => ShardResp::Refused(e),
        Ok(arc) => {
            // Read phase under the read lock; payload blobs from the
            // vlog after, so the lock never spans an await.
            let (mut batch, cursor, generation) = {
                let idx = arc.read_async().await;
                // Two limits, because the expensive one is not the rows this
                // page RETURNS. Every id looked at costs a row read and an
                // assignment, so with a limit on returned rows alone a shard
                // whose rows all stay put would read its whole population
                // under this lock before answering, and then say `None` -
                // "finished" - with nothing paged at all.
                let examine = super::super::reshard_page::examine_limit(limit);
                let ids = idx.backend.live_ids_after(after, examine);
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::ReshardPagesServed);
                skeg_telemetry::add_counter(
                    skeg_telemetry::Counter::ReshardIdsExamined,
                    ids.len() as u64,
                );
                let mut out: Vec<MoveRow> = Vec::new();
                let mut cursor = None;
                for &id in &ids {
                    match idx.backend.get(id) {
                        Ok(Some(v)) => {
                            let owner = centroids.assign(&v) as u8;
                            if owner != own {
                                let version = idx.backend.version_of(id).get();
                                out.push((id, v, None, owner, version));
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            return ShardResp::Err(format!("reshard read failed: {e}"));
                        }
                    }
                    // Whatever stopped this page, the caller resumes from the
                    // last id it looked at - not from the last it moved.
                    cursor = Some(id);
                    if out.len() >= limit {
                        break;
                    }
                }
                // `None` means one thing only: there is nothing after this.
                // A page that emitted nothing is not that.
                let cursor = super::super::reshard_page::cursor_after(
                    cursor,
                    ids.len(),
                    out.len(),
                    limit,
                    examine,
                );
                (out, cursor, idx.generation)
            };
            let scope = BlobScope {
                tenant,
                generation,
                name: &name,
            };
            for (id, _, payload, _, version) in &mut batch {
                match read_payload_blob(vlog, scope, *id, *version).await {
                    Ok(b) => *payload = b,
                    Err(e) => {
                        return ShardResp::Err(format!("reshard payload read failed: {e}"));
                    }
                }
            }
            ShardResp::Moves(batch, cursor)
        }
    }
}

pub(in crate::shard) async fn on_collect_boundary(
    cx: WorkerCx<'_>,
    name: String,
    centroids: Arc<crate::router::Router>,
    after: Option<u64>,
    limit: usize,
    tau: f32,
    tenant: u128,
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

    match resolve_vindex(
        vindexes, dir, tier, mmap_tier, mmap_graph, read_only, &name, memory,
    )
    .await
    {
        Err(e) => ShardResp::Refused(e),
        Ok(arc) => {
            let (mut batch, cursor, generation) = {
                let idx = arc.read_async().await;
                // Two limits, as in `on_collect_moves`: what a page costs is
                // the rows it reads and normalises, not the few it returns.
                let examine = super::super::reshard_page::examine_limit(limit);
                let ids = idx.backend.live_ids_after(after, examine);
                let mut out: Vec<MoveRow> = Vec::new();
                let mut cursor = None;
                for &id in &ids {
                    match idx.backend.get(id) {
                        Ok(Some(v)) => {
                            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                            let qn: Vec<f32> = v.iter().map(|x| x / n).collect();
                            let mut best = (f32::NEG_INFINITY, 0usize);
                            let mut second = (f32::NEG_INFINITY, 0usize);
                            for j in 0..centroids.k {
                                let c = &centroids.centroids
                                    [j * centroids.dim..(j + 1) * centroids.dim];
                                let s: f32 = qn.iter().zip(c).map(|(a, b)| a * b).sum();
                                if s > best.0 {
                                    second = best;
                                    best = (s, j);
                                } else if s > second.0 {
                                    second = (s, j);
                                }
                            }
                            if best.0 - second.0 < tau {
                                let version = idx.backend.version_of(id).get();
                                out.push((id, v, None, second.1 as u8, version));
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            return ShardResp::Err(format!("overlap read failed: {e}"));
                        }
                    }
                    cursor = Some(id);
                    if out.len() >= limit {
                        break;
                    }
                }
                let cursor = super::super::reshard_page::cursor_after(
                    cursor,
                    ids.len(),
                    out.len(),
                    limit,
                    examine,
                );
                (out, cursor, idx.generation)
            };
            let scope = BlobScope {
                tenant,
                generation,
                name: &name,
            };
            for (id, _, payload, _, version) in &mut batch {
                match read_payload_blob(vlog, scope, *id, *version).await {
                    Ok(b) => *payload = b,
                    Err(e) => {
                        return ShardResp::Err(format!("overlap payload read failed: {e}"));
                    }
                }
            }
            ShardResp::Moves(batch, cursor)
        }
    }
}

/// The walk's record: `dequeued` is 0 inline, where no pool hands it over.
fn walked(tag: crate::diag_timing::Tag, dequeued: u64, lock_acquired: u64) {
    crate::diag_timing::record(crate::diag_timing::Record::Walk {
        req: tag.0,
        shard: tag.1,
        dequeued,
        lock_acquired,
        search_end: crate::diag_timing::now(),
    });
}
