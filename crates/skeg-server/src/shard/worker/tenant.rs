// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The tenant handlers: erasure by tenant and by prefix, the reclaim that
//! follows, the payload blob count, and the shard's own stats.

use std::collections::BTreeSet;

use skeg_core::Durability;

use super::super::{
    DropCredit, ShardResp, count_payload_blobs, drop_vindex, sweep_prefix, unscope_key,
};
use super::WorkerCx;

pub(in crate::shard) async fn on_erase_tenant(
    cx: WorkerCx<'_>,
    tenant: u128,
    durability: Durability,
) -> ShardResp {
    let WorkerCx {
        vlog,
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

    // Erasing tenant 0 is refused: its keys are stored unscoped (no
    // 16-byte prefix), so there is no way to tell them from another
    // tenant's, and the sweep below would be a whole-store wipe.
    if tenant == 0 {
        return ShardResp::Err("cannot erase the anonymous tenant (0)".to_owned());
    }
    // Vindexes first. A vector's payload blob is itself a KV key under
    // this tenant's prefix, so the KV sweep below would delete the blob
    // and leave the index pointing at a hole. Dropping the index first
    // reclaims its blobs and its vector quota through the same path a
    // VINDEX.DROP takes, and leaves nothing dangling.
    // The catalogue contains every resident and evicted disk index plus the
    // flat indexes that exist only in RAM. It was built fail-closed before the
    // shard became ready and follows create/drop commits, so it is the one
    // complete process-lifetime inventory for tenant erasure.
    let mine: BTreeSet<String> = catalogue
        .read()
        .keys()
        .filter(|k| unscope_key(k).0 == tenant)
        .cloned()
        .collect();
    let mut dropped = 0u64;
    for name in mine {
        match drop_vindex(
            vlog,
            vindexes,
            catalogue,
            dir,
            quota,
            &name,
            tenant,
            // An erasure ends with this tenant holding nothing, and
            // that is the only number that can be right afterwards -
            // certainly not the sum of the physical fragments its
            // indexes happened to be laid out in. The coordinator
            // that drives the fan-out states it once, when every
            // shard has answered.
            DropCredit::Coordinator,
            tier,
            mmap_tier,
            mmap_graph,
            read_only,
            memory,
        )
        .await
        {
            Ok(true) => dropped += 1,
            // Lost a race with a concurrent drop: already gone, fine.
            Ok(false) => {}
            Err(e) => return ShardResp::Err(e),
        }
    }

    // Now the KV sweep over the whole tenant prefix.
    // The tenant asked for all of itself to go: its payload blobs too.
    match sweep_prefix(vlog, &tenant.to_le_bytes(), durability, false).await {
        Ok(erased) => ShardResp::Erased {
            vindexes: dropped,
            keys: erased,
        },
        Err(e) => ShardResp::Err(e),
    }
}

pub(in crate::shard) async fn on_erase_prefix(
    cx: WorkerCx<'_>,
    tenant: u128,
    subject: Vec<u8>,
    durability: Durability,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    if tenant == 0 {
        return ShardResp::Err("cannot erase under the anonymous tenant (0)".to_owned());
    }
    // Subject-scoped erase: the tenant's 16 bytes followed by the
    // caller's subject bytes. No vindex drop - a subject is a slice of a
    // tenant, not the tenant; the caller reclaims a subject's vectors
    // with vdel + vindex_consolidate. This sweeps only the app's own KV
    // keys namespaced under the subject.
    let mut prefix = tenant.to_le_bytes().to_vec();
    prefix.extend_from_slice(&subject);
    // A subject is the user's: under a payload marker there are only keys
    // no user operation may delete, and a shorter subject spares them.
    if super::super::is_reserved_key(&prefix) {
        return ShardResp::Refused(super::super::reserved_key_refused());
    }
    match sweep_prefix(vlog, &prefix, durability, true).await {
        Ok(erased) => ShardResp::Erased {
            vindexes: 0,
            keys: erased,
        },
        Err(e) => ShardResp::Err(e),
    }
}

pub(in crate::shard) async fn on_reclaim(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    match vlog.reclaim_all_dead().await {
        Ok(freed) => ShardResp::Reclaimed(freed),
        Err(e) => ShardResp::Err(format!("reclaim failed: {e}")),
    }
}

pub(in crate::shard) async fn on_payload_blobs(
    cx: WorkerCx<'_>,
    tenant: u128,
    name: String,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    ShardResp::Count(count_payload_blobs(vlog, tenant, &name))
}

pub(in crate::shard) async fn on_stats(cx: WorkerCx<'_>) -> ShardResp {
    let WorkerCx { vlog, vindexes, .. } = cx;

    let (bytes, evictions, n_keys, budget) = vlog.cache_stats();
    // Refresh telemetry gauges from live vlog + vindex state.
    // Gauges use `store` semantics, so polling them via STATS
    // does not double-count.
    use skeg_telemetry::Gauge;
    skeg_telemetry::set_gauge(Gauge::VlogLiveBytes, bytes);
    skeg_telemetry::set_gauge(Gauge::VlogSegmentsLive, vlog.segment_count() as u64);
    skeg_telemetry::set_gauge(Gauge::VlogTotalBytes, vlog.disk_bytes_total());
    // Off each index's mirror, never through its lock: a search walk holds
    // that lock for its whole duration, and a STATS scrape that waited on
    // it here would park every request on the shard's runtime.
    let report = {
        let v = vindexes.read();
        crate::shard::memory_report::aggregate(v.values().map(|entry| {
            let snap = entry.snapshot();
            crate::shard::memory_report::VindexMemoryReport {
                legacy_resident_bytes: snap.resident_bytes,
                bytes_ram: snap.bytes_ram,
                bytes_mapped: snap.bytes_mapped,
                query_cache_bytes: snap.query_cache_bytes,
                query_cache_budget: snap.query_cache_budget,
                vectors: snap.vectors,
            }
        }))
    };
    skeg_telemetry::set_gauge(Gauge::VindexVectors, report.vectors as u64);
    skeg_telemetry::set_gauge(Gauge::VindexSizeBytes, report.legacy_resident_bytes as u64);
    skeg_telemetry::set_gauge(Gauge::VindexHeapBytes, report.bytes_ram);
    skeg_telemetry::set_gauge(Gauge::VindexMappedBytes, report.bytes_mapped);
    skeg_telemetry::set_gauge(Gauge::VindexQueryCacheBytes, report.query_cache_bytes);
    let caches = skeg_vector::process_query_cache().stats();
    skeg_telemetry::set_gauge(Gauge::VindexQueryCacheBudgetBytes, caches.limit);
    skeg_telemetry::set_gauge(Gauge::QueryCacheUsedBytes, caches.used);
    skeg_telemetry::set_gauge(Gauge::QueryCacheSkippedTables, caches.skipped_tables);
    skeg_telemetry::set_gauge(Gauge::QueryCacheSkippedRows, caches.skipped_rows);
    skeg_telemetry::set_gauge(Gauge::QueryCacheOverwrites, caches.overwrites);
    ShardResp::Stats(bytes, evictions, n_keys, budget)
}
