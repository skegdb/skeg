// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The telemetry counters are published from `SearchStats::record`, so a
//! search advances them by exactly what its stats say. This binary holds
//! the only searches of its process: the counters are process-wide.
use skeg_telemetry::{Counter, counter_value};
use skeg_vector::{DiskVamanaIndex, QuantKind};

const DIM: usize = 8;

fn vec_for(i: u64) -> Vec<f32> {
    (0..DIM)
        .map(|d| ((i * 31 + d as u64 * 7) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

#[test]
fn the_counters_advance_by_exactly_what_the_stats_say() {
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = tmp.path();
    let mut idx = DiskVamanaIndex::create_empty_with_tier(dir, DIM, 37, QuantKind::Int8).unwrap();
    idx.set_auto_flush(false);
    for i in 0..2_000u64 {
        idx.insert(i, &vec_for(i)).unwrap();
    }
    let job = idx.consolidate_begin().unwrap().unwrap();
    let built = job.build(dir).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    idx.build_ivf(0, 4).unwrap().expect_clean();
    let q = vec_for(777);

    let before = [
        counter_value(Counter::VsearchWalkHops),
        counter_value(Counter::VsearchRerankReads),
        counter_value(Counter::VsearchInner),
    ];
    let (_, walk) = idx.search_with_l_stats(&q, 10, 0).unwrap();
    let walk = walk.expect("a walk ran");
    assert_eq!(
        counter_value(Counter::VsearchWalkHops) - before[0],
        walk.visited
    );
    assert_eq!(
        counter_value(Counter::VsearchRerankReads) - before[1],
        walk.rerank_reads
    );
    assert_eq!(counter_value(Counter::VsearchInner) - before[2], 1);

    let s: Vec<u64> = (0..300).collect();
    let before = [
        counter_value(Counter::VsearchHybridReads),
        counter_value(Counter::VsearchHybridScored),
        counter_value(Counter::VsearchHybrid),
    ];
    let (_, scan) = idx.search_filtered_hybrid_stats(&q, &s, 10, 80).unwrap();
    let scan = scan.expect("a scan ran");
    assert_eq!(
        counter_value(Counter::VsearchHybridReads) - before[0],
        scan.rerank_reads
    );
    assert_eq!(
        counter_value(Counter::VsearchHybridScored) - before[1],
        scan.candidates
    );
    assert_eq!(counter_value(Counter::VsearchHybrid) - before[2], 1);
}
