//! `SearchStats` is the one instrumentation of a search: what `EXPLAIN`
//! prints and what the telemetry counters publish come from the same
//! struct, so the two surfaces cannot disagree.
use skeg_vector::{DiskVamanaIndex, QuantKind, SearchPlan};

const DIM: usize = 8;

fn vec_for(i: u64) -> Vec<f32> {
    (0..DIM)
        .map(|d| ((i * 31 + d as u64 * 7) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

/// A consolidated disk index with an IVF router, `n` rows, `L` 37.
fn routed_index(dir: &std::path::Path, n: u64) -> DiskVamanaIndex {
    let mut idx = DiskVamanaIndex::create_empty_with_tier(dir, DIM, 37, QuantKind::Int8).unwrap();
    idx.set_auto_flush(false);
    for i in 0..n {
        idx.insert(i, &vec_for(i)).unwrap();
    }
    let job = idx.consolidate_begin().unwrap().unwrap();
    let built = job.build(dir).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    idx.build_ivf(0, 4).unwrap().expect_clean();
    idx
}

#[test]
fn the_walk_reports_the_l_it_used_and_what_it_visited() {
    let tmp = tempfile::TempDir::new().unwrap();
    let idx = routed_index(tmp.path(), 500);
    let q = vec_for(777);
    let (hits, by_default) = idx.search_with_l_stats(&q, 10, 0).unwrap();
    assert_eq!(hits.len(), 10);
    assert_eq!(by_default.plan, SearchPlan::Walk);
    assert_eq!(by_default.l_effective, 37, "0 is the index's own L");
    assert!(by_default.visited > 0, "{by_default:?}");
    assert!(by_default.rerank_reads > 0 && by_default.rerank_reads <= by_default.rerank_budget);
    assert_eq!(by_default.segments, 1, "one consolidated base, no runs");
    let (_, explicit) = idx.search_with_l_stats(&q, 10, 200).unwrap();
    assert_eq!(explicit.l_effective, 200, "an explicit L wins");
}

#[test]
fn the_filtered_plan_is_an_exact_scan_below_the_crossover_and_a_route_above() {
    // The crossover is the engine's `scan_max` (12 288 by default); a match
    // set past it and a router present take the IVF route.
    let tmp = tempfile::TempDir::new().unwrap();
    let n = 14_000u64;
    let idx = routed_index(tmp.path(), n);
    let q = vec_for(777);
    let small: Vec<u64> = (0..100).collect();
    let (hits, scan) = idx
        .search_filtered_hybrid_stats(&q, &small, 10, 80)
        .unwrap();
    assert_eq!(hits.len(), 10);
    assert_eq!(scan.plan, SearchPlan::ExactScan, "{scan:?}");
    assert_eq!(
        scan.candidates, 100,
        "every match is scored on the exact path"
    );
    assert!(scan.rerank_reads > 0 && scan.rerank_reads <= 80, "{scan:?}");

    let all: Vec<u64> = (0..n).collect();
    let (hits, routed) = idx.search_filtered_hybrid_stats(&q, &all, 10, 80).unwrap();
    assert_eq!(hits.len(), 10);
    assert_eq!(routed.plan, SearchPlan::IvfRoute, "{routed:?}");
    assert!(
        routed.candidates < n && routed.candidates >= 80,
        "the route narrows the set to a shortlist: {routed:?}"
    );
}

#[test]
fn a_search_that_returns_early_reports_no_work() {
    let tmp = tempfile::TempDir::new().unwrap();
    let idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
    let (hits, st) = idx.search_with_l_stats(&vec_for(1), 10, 0).unwrap();
    assert!(hits.is_empty());
    assert_eq!(st.visited, 0);
    assert_eq!(st.rerank_reads, 0);
    assert_eq!(st.l_effective, 37);
}
