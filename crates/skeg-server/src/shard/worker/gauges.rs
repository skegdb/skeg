// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The gauges a shard contributes to. Each is the sum over the shards: a
//! shard adds the change since it last published, and takes its part back
//! when its thread ends.

use std::cell::Cell;
use std::time::Duration;

use parking_lot::{Mutex, RwLock};
use skeg_core::VLog;
use skeg_telemetry::Gauge;

use crate::shard::VindexSet;
use crate::shard::memory_report::{VindexMemoryReport, aggregate};

/// How often a shard publishes without being asked.
pub(super) const INTERVAL: Duration = Duration::from_secs(5);

const SUMMED: [Gauge; 8] = [
    Gauge::VlogLiveBytes,
    Gauge::VlogSegmentsLive,
    Gauge::VlogTotalBytes,
    Gauge::VindexVectors,
    Gauge::VindexSizeBytes,
    Gauge::VindexHeapBytes,
    Gauge::VindexMappedBytes,
    Gauge::VindexQueryCacheBytes,
];

/// The sums, under one lock with the gauges they are written to, so a slower
/// shard cannot put an older sum over a newer one.
static TOTALS: Mutex<[u64; SUMMED.len()]> = Mutex::new([0; SUMMED.len()]);

/// What this shard's thread has in the gauges now.
struct Published(Cell<[u64; SUMMED.len()]>);

impl Published {
    fn replace(&self, now: [u64; SUMMED.len()]) {
        let before = self.0.replace(now);
        let mut totals = TOTALS.lock();
        for (i, gauge) in SUMMED.into_iter().enumerate() {
            totals[i] = totals[i] - before[i] + now[i];
            skeg_telemetry::set_gauge(gauge, totals[i]);
        }
    }
}

impl Drop for Published {
    fn drop(&mut self) {
        self.replace([0; SUMMED.len()]);
    }
}

thread_local! {
    static PUBLISHED: Published = const { Published(Cell::new([0; SUMMED.len()])) };
}

/// Bring the gauges up to date with this shard. On the shard's own thread.
pub(super) fn publish(vlog: &VLog, vindexes: &RwLock<VindexSet>) {
    // Off each index's mirror, never through its lock: a search walk holds
    // that lock for its whole duration, and waiting on it here would park
    // every request on the shard's runtime.
    let report = aggregate(vindexes.read().values().map(|entry| {
        let snap = entry.snapshot();
        VindexMemoryReport {
            legacy_resident_bytes: snap.resident_bytes,
            bytes_ram: snap.bytes_ram,
            bytes_mapped: snap.bytes_mapped,
            query_cache_bytes: snap.query_cache_bytes,
            query_cache_budget: snap.query_cache_budget,
            vectors: snap.vectors,
        }
    }));
    PUBLISHED.with(|p| {
        p.replace([
            vlog.live_bytes(),
            vlog.segment_count() as u64,
            vlog.disk_bytes_total(),
            report.vectors as u64,
            report.legacy_resident_bytes as u64,
            report.bytes_ram,
            report.bytes_mapped,
            report.query_cache_bytes,
        ]);
    });
    // One cache budget for the process: every shard reads the same numbers.
    let caches = skeg_vector::process_query_cache().stats();
    for (gauge, value) in [
        (Gauge::VindexQueryCacheBudgetBytes, caches.limit),
        (Gauge::QueryCacheUsedBytes, caches.used),
        (Gauge::QueryCacheSkippedTables, caches.skipped_tables),
        (Gauge::QueryCacheSkippedRows, caches.skipped_rows),
        (Gauge::QueryCacheOverwrites, caches.overwrites),
    ] {
        skeg_telemetry::set_gauge(gauge, value);
    }
}
