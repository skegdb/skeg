//! The tenant handlers: erasure by tenant and by prefix, the reclaim that
//! follows, the payload blob count, and the shard's own stats. Each is the
//! arm of `process` it came from, body unchanged, certified against
//! the pre-split revision in the commit that cut it.

use std::collections::BTreeSet;

use skeg_core::Durability;

use super::super::{
    DropCredit, ShardResp, count_payload_blobs, drop_vindex, read_registry, sweep_prefix,
    unscope_key,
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
    // The tenant's indexes come from the CATALOGUE, unioned with the
    // resident map. Walking the map alone skipped every evicted index:
    // the sweep below then deleted its payload blobs - they are KV keys
    // under this tenant's prefix - and left the vectors on disk while
    // the call reported success. For an erasure that is the whole point
    // of the operation, so the registry read is fail-closed: an
    // unreadable catalogue must not become a successful erasure.
    let mut mine: BTreeSet<String> = match read_registry(dir) {
        Ok(entries) => entries
            .into_iter()
            .map(|entry| entry.name)
            .filter(|k| unscope_key(k).0 == tenant)
            .collect(),
        Err(e) => {
            return ShardResp::Err(format!(
                "vindex registry unreadable, refusing to report a \
                 partial erasure: {e}"
            ));
        }
    };
    // Flat (in-RAM) indexes are never in the registry, so the resident
    // map is still authoritative for them.
    mine.extend(
        vindexes
            .read()
            .keys()
            .filter(|k| unscope_key(k).0 == tenant)
            .cloned(),
    );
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
    match sweep_prefix(vlog, &tenant.to_le_bytes(), durability).await {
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
    match sweep_prefix(vlog, &prefix, durability).await {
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
    let (n_vec, sz_bytes) = {
        let v = vindexes.read();
        v.values().fold((0u64, 0u64), |(acc_n, acc_b), entry| {
            let snap = entry.snapshot();
            (
                acc_n + snap.vectors as u64,
                acc_b + snap.resident_bytes as u64,
            )
        })
    };
    skeg_telemetry::set_gauge(Gauge::VindexVectors, n_vec);
    skeg_telemetry::set_gauge(Gauge::VindexSizeBytes, sz_bytes);
    ShardResp::Stats(bytes, evictions, n_keys, budget)
}
