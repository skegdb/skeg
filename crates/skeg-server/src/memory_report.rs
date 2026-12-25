// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Canonical vindex memory projection shared by INFO, `IndexStat` and gauges.
//!
//! This module deliberately contains only arithmetic over already measured
//! components.  It is the seam used by the scoped formal proof: reporting
//! surfaces must not invent their own formulas.

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct VindexMemoryReport {
    pub legacy_resident_bytes: usize,
    pub bytes_ram: u64,
    pub bytes_mapped: u64,
    pub query_cache_bytes: u64,
    pub query_cache_budget: u64,
    pub vectors: usize,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct EngineMemory {
    pub vectors_heap: u64,
    pub graph_heap: u64,
    pub graph_mapped: u64,
    pub quant_heap: u64,
    pub quant_mapped: u64,
    pub ids_versions_maps_heap: u64,
    pub mutable_heap: u64,
    pub router_heap: u64,
    pub query_cache_heap: u64,
}

impl EngineMemory {
    #[must_use]
    pub(crate) fn heap_bytes(self) -> u64 {
        self.vectors_heap
            .saturating_add(self.graph_heap)
            .saturating_add(self.quant_heap)
            .saturating_add(self.ids_versions_maps_heap)
            .saturating_add(self.mutable_heap)
            .saturating_add(self.router_heap)
    }

    #[must_use]
    pub(crate) fn mapped_bytes(self) -> u64 {
        self.graph_mapped.saturating_add(self.quant_mapped)
    }
}

#[must_use]
pub(crate) fn per_index(
    legacy_resident_bytes: usize,
    vectors: usize,
    engine: EngineMemory,
    payload_directory_heap: u64,
    payload_postings_mapped: u64,
    payload_delta_heap: u64,
    query_cache_budget: u64,
) -> VindexMemoryReport {
    VindexMemoryReport {
        legacy_resident_bytes,
        bytes_ram: engine
            .heap_bytes()
            .saturating_add(payload_directory_heap)
            .saturating_add(payload_delta_heap),
        bytes_mapped: engine
            .mapped_bytes()
            .saturating_add(payload_postings_mapped),
        query_cache_bytes: engine.query_cache_heap,
        query_cache_budget,
        vectors,
    }
}

#[must_use]
pub(crate) fn aggregate(
    reports: impl IntoIterator<Item = VindexMemoryReport>,
) -> VindexMemoryReport {
    reports
        .into_iter()
        .fold(VindexMemoryReport::default(), |acc, row| {
            VindexMemoryReport {
                legacy_resident_bytes: acc
                    .legacy_resident_bytes
                    .saturating_add(row.legacy_resident_bytes),
                bytes_ram: acc.bytes_ram.saturating_add(row.bytes_ram),
                bytes_mapped: acc.bytes_mapped.saturating_add(row.bytes_mapped),
                query_cache_bytes: acc.query_cache_bytes.saturating_add(row.query_cache_bytes),
                // This is a process configuration, not a per-index allocation.
                query_cache_budget: acc.query_cache_budget.max(row.query_cache_budget),
                vectors: acc.vectors.saturating_add(row.vectors),
            }
        })
}

#[cfg(test)]
mod tests {
    use super::{EngineMemory, VindexMemoryReport, aggregate, per_index};

    #[test]
    fn projection_keeps_heap_mapped_and_cache_disjoint() {
        let report = per_index(
            99,
            7,
            EngineMemory {
                vectors_heap: 1000,
                graph_heap: 10,
                graph_mapped: 20,
                quant_heap: 30,
                quant_mapped: 40,
                ids_versions_maps_heap: 50,
                mutable_heap: 60,
                router_heap: 2000,
                query_cache_heap: 70,
            },
            80,
            90,
            100,
            110,
        );
        assert_eq!(report.bytes_ram, 3330);
        assert_eq!(report.bytes_mapped, 150);
        assert_eq!(report.query_cache_bytes, 70);
        assert_eq!(report.query_cache_budget, 110);
        assert_eq!(report.legacy_resident_bytes, 99);
    }

    #[test]
    fn aggregate_sums_bytes_but_does_not_multiply_process_budget() {
        let a = VindexMemoryReport {
            legacy_resident_bytes: 1,
            bytes_ram: 2,
            bytes_mapped: 3,
            query_cache_bytes: 4,
            query_cache_budget: 128,
            vectors: 5,
        };
        let b = VindexMemoryReport {
            legacy_resident_bytes: 10,
            bytes_ram: 20,
            bytes_mapped: 30,
            query_cache_bytes: 40,
            query_cache_budget: 128,
            vectors: 50,
        };
        assert_eq!(
            aggregate([a, b]),
            VindexMemoryReport {
                legacy_resident_bytes: 11,
                bytes_ram: 22,
                bytes_mapped: 33,
                query_cache_bytes: 44,
                query_cache_budget: 128,
                vectors: 55,
            }
        );
    }
}
