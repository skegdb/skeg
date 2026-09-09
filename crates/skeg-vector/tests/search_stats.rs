//! `SearchStats` is the one instrumentation of a search: what `EXPLAIN`
//! prints and what the telemetry counters publish come from the same
//! struct, so the two surfaces cannot disagree.
use skeg_vector::{DiskVamanaIndex, FlatIndex, QuantKind, SearchPlan};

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
    let by_default = by_default.expect("a walk ran");
    assert_eq!(hits.len(), 10);
    assert_eq!(by_default.plan, SearchPlan::Walk);
    assert_eq!(by_default.l_effective, 37, "0 is the index's own L");
    assert!(by_default.visited > 0, "{by_default:?}");
    assert!(by_default.rerank_reads > 0 && by_default.rerank_reads <= by_default.rerank_budget);
    assert_eq!(by_default.segments, 1, "one consolidated base, no runs");
    let (_, explicit) = idx.search_with_l_stats(&q, 10, 200).unwrap();
    assert_eq!(explicit.unwrap().l_effective, 200, "an explicit L wins");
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
    let scan = scan.expect("a scan ran");
    assert_eq!(hits.len(), 10);
    assert_eq!(scan.plan, SearchPlan::ExactScan, "{scan:?}");
    assert_eq!(
        scan.candidates, 100,
        "every match is scored on the exact path"
    );
    assert!(scan.rerank_reads > 0 && scan.rerank_reads <= 80, "{scan:?}");

    let all: Vec<u64> = (0..n).collect();
    let (hits, routed) = idx.search_filtered_hybrid_stats(&q, &all, 10, 80).unwrap();
    let routed = routed.expect("a route ran");
    assert_eq!(hits.len(), 10);
    assert_eq!(routed.plan, SearchPlan::IvfRoute, "{routed:?}");
    assert!(
        routed.candidates < n && routed.candidates >= 80,
        "the route narrows the set to a shortlist: {routed:?}"
    );
}

#[test]
fn a_search_that_returns_early_has_no_stats() {
    // Reported on 141db68: an empty index, a k of zero and an empty match
    // set answered a SearchStats that said a walk or a scan had run, and
    // EXPLAIN printed its phases. Nothing ran: there are no stats.
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
    let q = vec_for(1);
    let (hits, st) = idx.search_with_l_stats(&q, 10, 0).unwrap();
    assert!(hits.is_empty() && st.is_none(), "empty index: {st:?}");
    let (_, st) = idx
        .search_filtered_hybrid_stats(&q, &[1, 2], 10, 80)
        .unwrap();
    assert!(st.is_none(), "empty index, filtered: {st:?}");
    idx.insert(1, &vec_for(1)).unwrap();
    let (hits, st) = idx.search_with_l_stats(&q, 0, 0).unwrap();
    assert!(hits.is_empty() && st.is_none(), "k 0: {st:?}");
    let (_, st) = idx.search_filtered_hybrid_stats(&q, &[], 10, 80).unwrap();
    assert!(st.is_none(), "empty match set: {st:?}");
    let (_, st) = idx.search_filtered_hybrid_stats(&q, &[1], 0, 80).unwrap();
    assert!(st.is_none(), "k 0, filtered: {st:?}");
    let (_, st) = idx.search_with_l_stats(&q, 10, 0).unwrap();
    assert!(st.is_some(), "one row and a k: a search ran");
}

#[test]
fn a_flat_scan_reports_the_rows_it_processed_and_the_cosines_it_computed() {
    // Reported on 141db68: the server counted the flat scan's rows from
    // the outside (`len()`), which is not what the kernel processed: the
    // row-major paths skip dead rows, the tq4 block kernel scores whole
    // blocks and discards the dead lanes after. The count is the engine's.
    for kind in [
        QuantKind::F32,
        QuantKind::Int8,
        QuantKind::TurboQuant { bits: 4 },
    ] {
        let mut flat = FlatIndex::new(DIM, kind);
        for i in 0..70u64 {
            flat.insert(i, &vec_for(i));
        }
        for i in 0..10u64 {
            assert!(flat.delete(i), "row {i} was live");
        }
        let q = vec_for(777);
        let (hits, st) = flat.search_stats(&q, 5);
        let st = st.unwrap_or_else(|| panic!("{kind:?}: a scan ran"));
        assert_eq!(hits.len(), 5, "{kind:?}");
        assert_eq!(st.plan, SearchPlan::FlatScan, "{kind:?}");
        let expected_rows = match kind {
            // Two full blocks of 32 (dead lanes included), then a live
            // tail of 6 rows (64..70).
            QuantKind::TurboQuant { bits: 4 } => 64 + 6,
            // The row-major paths visit the live rows only.
            _ => 60,
        };
        assert_eq!(
            st.candidates, expected_rows,
            "{kind:?}: rows processed: {st:?}"
        );
        let expected_cosines = match kind {
            QuantKind::F32 => 60, // exact: every live row, no re-rank
            _ => st.rerank_reads, // quantized: the re-rank width
        };
        assert_eq!(st.rerank_reads, expected_cosines, "{kind:?}: {st:?}");
        if kind != QuantKind::F32 {
            assert!(
                st.rerank_reads > 0 && st.rerank_reads <= 60,
                "{kind:?}: a bounded re-rank: {st:?}"
            );
        }
        assert!(
            flat.search_stats(&q, 0).1.is_none(),
            "{kind:?}: k 0 runs nothing"
        );
        let (_, filtered) = flat.score_ids_stats(&q, &[0, 1, 12, 13, 999], 5);
        let filtered = filtered.expect("two live matches scored");
        assert_eq!(
            filtered.candidates, 2,
            "dead and unknown ids are not scored: {filtered:?}"
        );
        assert!(
            flat.score_ids_stats(&q, &[0, 999], 5).1.is_none(),
            "no live match: nothing ran"
        );
        assert!(
            flat.score_ids_stats(&q, &[12], 0).1.is_none(),
            "k 0 runs nothing"
        );
    }
    let empty = FlatIndex::new(DIM, QuantKind::Int8);
    let mut empty = empty;
    assert!(
        empty.search_stats(&vec_for(1), 5).1.is_none(),
        "empty: nothing ran"
    );
}
