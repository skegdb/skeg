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
fn stats_are_none_only_before_any_work_and_present_for_work_that_scored_nothing() {
    // Round 4 on 73b4385: `None` had come to mean "no cosine computed",
    // and a scan that looked every id up, or a route that mapped and
    // probed, threw its own time away when nothing came of it. `None` is
    // for the returns that precede any work: a `k` of zero, an empty index,
    // an empty match set. Work that scored nothing still reports itself.
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
    let q = vec_for(1);
    // Before any work: no rows, or k 0, or nothing to match.
    assert!(
        idx.search_with_l_stats(&q, 10, 0).unwrap().1.is_none(),
        "empty index"
    );
    assert!(
        idx.search_filtered_hybrid_stats(&q, &[1, 2], 10, 80)
            .unwrap()
            .1
            .is_none(),
        "empty index, filtered"
    );
    idx.insert(1, &vec_for(1)).unwrap();
    assert!(
        idx.search_with_l_stats(&q, 0, 0).unwrap().1.is_none(),
        "k 0"
    );
    assert!(
        idx.search_filtered_hybrid_stats(&q, &[], 10, 80)
            .unwrap()
            .1
            .is_none(),
        "empty match set"
    );
    assert!(
        idx.search_filtered_hybrid_stats(&q, &[1], 0, 80)
            .unwrap()
            .1
            .is_none(),
        "k 0, filtered"
    );
    // Work that scored nothing: a match set of ids the index does not
    // hold is looked up, one by one, and that is a scan with no candidate.
    let (hits, st) = idx
        .search_filtered_hybrid_stats(&q, &[777, 778], 10, 80)
        .unwrap();
    let st = st.expect("the scan ran its lookups");
    assert!(hits.is_empty());
    assert_eq!(st.plan, SearchPlan::ExactScan);
    assert_eq!(st.candidates, 0, "nothing was scored: {st:?}");
    assert_eq!(st.rerank_reads, 0, "{st:?}");
    // And a search with a row and a k ran.
    assert!(idx.search_with_l_stats(&q, 10, 0).unwrap().1.is_some());
}

#[test]
fn a_flat_scan_reports_its_proxy_scan_and_its_rerank_as_separate_phases() {
    // Round 4 on 73b4385: the quantized flat paths select candidates on
    // the proxy and then compute the f32 cosine of the survivors, which
    // is a re-rank, and EXPLAIN said there was none; its scan time also
    // held the re-rank and the sort. The exact path (f32) and the id scan
    // are single phases. Rows processed are the engine's count: the live
    // rows on the row-major paths, whole blocks (dead lanes included) plus
    // the live tail on the tq4 block path.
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
            QuantKind::TurboQuant { bits: 4 } => 64 + 6,
            _ => 60,
        };
        assert_eq!(
            st.candidates, expected_rows,
            "{kind:?}: rows processed: {st:?}"
        );
        if kind == QuantKind::F32 {
            assert_eq!(st.rerank_reads, 0, "exact: the scan is the cosine: {st:?}");
            assert_eq!(st.rerank_budget, 0, "{st:?}");
            assert_eq!(st.rerank_ns, 0, "{st:?}");
        } else {
            assert!(
                st.rerank_reads > 0 && st.rerank_reads <= 60,
                "{kind:?}: the survivors get an f32 cosine: {st:?}"
            );
            // The row-major width is bounded by the live rows; the block
            // path sizes its width on every row and fills it with the live
            // survivors, so it can report fewer reads than its budget.
            assert!(
                st.rerank_reads <= st.rerank_budget && st.rerank_budget > 0,
                "{kind:?}: {st:?}"
            );
            assert_eq!(
                st.rerank_reads,
                st.rerank_budget.min(60),
                "{kind:?}: every live survivor up to the width: {st:?}"
            );
        }
        // A second search pays no preparation; the first may have.
        let (_, again) = flat.search_stats(&q, 5);
        assert_eq!(again.unwrap().prepare_ns, 0, "{kind:?}: prepared once");
        assert!(
            flat.search_stats(&q, 0).1.is_none(),
            "{kind:?}: k 0 runs nothing"
        );

        // The id scan: an exact cosine per live match, no re-rank.
        let (_, filtered) = flat.score_ids_stats(&q, &[0, 1, 12, 13, 999], 5);
        let filtered = filtered.expect("two live matches scored");
        assert_eq!(
            filtered.candidates, 2,
            "dead and unknown ids are not scored: {filtered:?}"
        );
        assert_eq!(filtered.rerank_reads, 0, "{filtered:?}");
        let (_, none_held) = flat.score_ids_stats(&q, &[0, 999], 5);
        let none_held = none_held.expect("the lookups ran");
        assert_eq!(
            none_held.candidates, 0,
            "no live match, nothing scored: {none_held:?}"
        );
        assert!(
            flat.score_ids_stats(&q, &[12], 0).1.is_none(),
            "k 0 runs nothing"
        );
        assert!(
            flat.score_ids_stats(&q, &[], 5).1.is_none(),
            "no ids, nothing to look up"
        );
    }
    let mut empty = FlatIndex::new(DIM, QuantKind::Int8);
    assert!(
        empty.search_stats(&vec_for(1), 5).1.is_none(),
        "empty: nothing ran"
    );
}

#[test]
fn an_unsupported_turboquant_tier_creates_nothing_on_disk() {
    // The create checks the rule before it touches the directory: an
    // unsupported `bits` is InvalidInput and the directory stays empty.
    let tmp = tempfile::TempDir::new().unwrap();
    for bits in [0u8, 3, 8, 255] {
        let err = match DiskVamanaIndex::create_empty_with_tier(
            tmp.path(),
            DIM,
            37,
            QuantKind::TurboQuant { bits },
        ) {
            Err(e) => e,
            Ok(_) => panic!("bits {bits} must not create"),
        };
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::InvalidInput,
            "bits {bits}: {err}"
        );
        assert!(
            std::fs::read_dir(tmp.path()).unwrap().next().is_none(),
            "bits {bits}: nothing written"
        );
    }
}

#[test]
#[should_panic(expected = "bits")]
fn an_unsupported_turboquant_tier_does_not_build_a_flat_index() {
    let _ = FlatIndex::new(DIM, QuantKind::TurboQuant { bits: 3 });
}

/// Every file under `dir`, with its length and modification time.
fn snapshot(dir: &std::path::Path) -> Vec<(std::path::PathBuf, u64, std::time::SystemTime)> {
    fn walk(
        dir: &std::path::Path,
        out: &mut Vec<(std::path::PathBuf, u64, std::time::SystemTime)>,
    ) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let meta = entry.metadata().unwrap();
            if meta.is_dir() {
                walk(&entry.path(), out);
            } else {
                out.push((entry.path(), meta.len(), meta.modified().unwrap()));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, &mut out);
    out.sort();
    out
}

#[test]
fn a_reopen_with_a_tier_the_index_cannot_take_is_refused_before_anything_is_built() {
    // Found by review on 138fba4: the create and the flat constructor
    // validated, the reopen did not, and an embedder reopening with a
    // TurboQuant `bits` this build lacks, or with tq1 over a dimension not
    // divisible by 8, took the process down in the quantizer. The check is
    // now in the one place every `open_with_tier*` goes through, before any
    // tier cache or streaming build, and the files stay as they were.
    let tmp = tempfile::TempDir::new().unwrap();
    let dim = 100; // divisible by 4 and 2, not by 8: tq2 and tq4 open, tq1 does not
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), dim, 37, QuantKind::Int8).unwrap();
    let row: Vec<f32> = (0..dim).map(|d| d as f32 / 100.0 + 0.01).collect();
    idx.insert(1, &row).unwrap();
    let job = idx.consolidate_begin().unwrap().unwrap();
    let built = job.build(tmp.path()).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    drop(idx);
    let before = snapshot(tmp.path());
    let refused = [
        QuantKind::TurboQuant { bits: 0 },
        QuantKind::TurboQuant { bits: 3 },
        QuantKind::TurboQuant { bits: 8 },
        QuantKind::TurboQuant { bits: 9 },
        QuantKind::TurboQuant { bits: 255 },
        QuantKind::TurboQuant { bits: 1 },
    ];
    for tier in refused {
        let err = match DiskVamanaIndex::open_with_tier(tmp.path(), tier) {
            Err(e) => e,
            Ok(_) => panic!("{tier:?} must not open a {dim}-dim index"),
        };
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::InvalidInput,
            "{tier:?}: {err}"
        );
        assert!(
            err.to_string().contains("bits") || err.to_string().contains("divisible"),
            "{tier:?}: the refusal names the rule: {err}"
        );
    }
    assert_eq!(
        snapshot(tmp.path()),
        before,
        "a refused open touches nothing"
    );
    // The tiers the dimension admits still open.
    for tier in [
        QuantKind::Int8,
        QuantKind::TurboQuant { bits: 2 },
        QuantKind::TurboQuant { bits: 4 },
    ] {
        let opened = DiskVamanaIndex::open_with_tier(tmp.path(), tier)
            .unwrap_or_else(|e| panic!("{tier:?}: {e}"));
        assert_eq!(opened.len(), 1, "{tier:?}");
    }
}

#[test]
fn a_header_with_a_zero_dimension_is_corrupt_data_not_a_panic() {
    // Found by review on f128b0b: with the dimension zeroed in graph.vmn and
    // vectors.bin, `open` reached the int8 builder's assert. A header is
    // persisted input: zero there is InvalidData, the files stay as they
    // are, and the process stays up.
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
    idx.insert(1, &vec_for(1)).unwrap();
    let job = idx.consolidate_begin().unwrap().unwrap();
    let built = job.build(tmp.path()).unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    drop(idx);
    let base = ["g0", "g1", "."]
        .iter()
        .map(|s| tmp.path().join(s))
        .find(|p| p.join("graph.vmn").exists())
        .expect("a base slot");
    for (file, offset) in [("graph.vmn", 12usize), ("vectors.bin", 12usize)] {
        let path = base.join(file);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[offset..offset + 4].copy_from_slice(&0u32.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
    }
    let before = snapshot(tmp.path());
    for tier in [
        QuantKind::Int8,
        QuantKind::TurboQuant { bits: 2 },
        QuantKind::F32,
    ] {
        let err = match DiskVamanaIndex::open_with_tier(tmp.path(), tier) {
            Err(e) => e,
            Ok(_) => panic!("{tier:?}: a zero dimension must not open"),
        };
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::InvalidData,
            "{tier:?}: {err}"
        );
        assert!(
            err.to_string().contains("dim"),
            "{tier:?}: names the field: {err}"
        );
    }
    let err = DiskVamanaIndex::open(tmp.path())
        .err()
        .expect("the default open too");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "{err}");
    assert_eq!(
        snapshot(tmp.path()),
        before,
        "a refused open touches nothing"
    );
}
