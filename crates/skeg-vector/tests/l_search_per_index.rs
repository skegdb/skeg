//! `L`, the search list length, is a property of one index: set at create,
//! written in the base graph's header, read back at open, and kept by every
//! rewrite of the base. Measured on 5be869b: `create_empty_with_tier` took it
//! and the header carried it, but every builder used `disk_build_config()`,
//! whose `l_search` is the default, so the first consolidate put the index
//! back to 100.

use skeg_vector::{DiskVamanaIndex, QuantKind};

const DIM: usize = 8;

fn vec_for(i: u64) -> Vec<f32> {
    (0..DIM)
        .map(|d| ((i * 31 + d as u64 * 7) % 97) as f32 / 97.0)
        .collect()
}

#[test]
fn l_survives_a_reopen() {
    let tmp = tempfile::TempDir::new().unwrap();
    let idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
    assert_eq!(idx.l_search(), 37);
    drop(idx);
    let reopened =
        DiskVamanaIndex::open_with_tier_full(tmp.path(), QuantKind::Int8, false, false).unwrap();
    assert_eq!(
        reopened.l_search(),
        37,
        "the header carries L across an open"
    );
}

#[test]
fn l_survives_a_flush_a_consolidate_and_a_reopen() {
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
    idx.set_auto_flush(false);
    for i in 0..300u64 {
        idx.insert(i, &vec_for(i)).unwrap();
    }
    let job = idx.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(tmp.path()).unwrap();
    let outcome = idx.flush_finish(built).unwrap();
    assert!(matches!(outcome, skeg_vector::FinishOutcome::Committed));
    assert_eq!(
        idx.l_search(),
        37,
        "a flush writes a run, not the index's L"
    );

    for i in 300..400u64 {
        idx.insert(i, &vec_for(i)).unwrap();
    }
    let job = idx
        .consolidate_begin()
        .unwrap()
        .expect("something to consolidate");
    let built = job.build(tmp.path()).unwrap();
    let outcome = idx.consolidate_finish(built).unwrap();
    assert!(matches!(outcome, skeg_vector::FinishOutcome::Committed));
    assert_eq!(
        idx.l_search(),
        37,
        "the consolidate rebuilt the base with the index's L, not 100"
    );
    drop(idx);

    let reopened =
        DiskVamanaIndex::open_with_tier_full(tmp.path(), QuantKind::Int8, false, false).unwrap();
    assert_eq!(
        reopened.l_search(),
        37,
        "and the rebuilt base's header says so"
    );
}

#[test]
fn a_search_with_l_zero_walks_the_indexs_l_and_an_explicit_l_wins() {
    // The resolution is one function the walk calls for its base-segment
    // list; a visit count would be the causal reading, but the count is not
    // a stable observable: the graph comes out of a parallel build and the
    // entry cache reseeds every walk from the one before, so two walks at
    // the same L differed by a third under a loaded test binary (38 vs 51,
    // once in thirty runs). The resolution is asserted exactly; the walk's
    // response to L is asserted only where the margin is coarse.
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
    assert_eq!(idx.effective_l_search(0), 37, "0 resolves to the index's L");
    assert_eq!(idx.effective_l_search(200), 200, "an explicit L wins");
    idx.set_auto_flush(false);
    for i in 0..2_000u64 {
        idx.insert(i, &vec_for(i)).unwrap();
    }
    let job = idx.consolidate_begin().unwrap().unwrap();
    let built = job.build(tmp.path()).unwrap();
    let outcome = idx.consolidate_finish(built).unwrap();
    assert!(matches!(outcome, skeg_vector::FinishOutcome::Committed));
    let q = vec_for(12345);
    // The walk reports its visits to one process-wide counter; this test is
    // the only search in this binary, so the deltas are its own.
    let hops = || skeg_telemetry::counter_value(skeg_telemetry::Counter::VsearchWalkHops);
    let walk = |l: usize| {
        let before = hops();
        idx.search_with_l(&q, 10, l).unwrap();
        hops() - before
    };
    walk(37);
    let by_37 = (0..6).map(|_| walk(37)).min().unwrap();
    let by_200 = (0..6).map(|_| walk(200)).min().unwrap();
    assert!(
        by_200 > by_37 * 3,
        "an explicit deeper list visits more: {by_200} vs {by_37}"
    );
}

#[test]
fn l_has_one_ceiling_at_create_and_the_same_one_at_open() {
    // Reproduced by the reviewer on 4dbc44e: any u32 was accepted at
    // create, VSEARCH's L=0 then used the persisted value, which bypassed
    // the request-side clamp, and the first non-empty search sized a beam
    // of tens of GiB. The ceiling is one constant in this crate, applied to
    // the create's argument and to the header at open, because the header
    // is persisted input too.
    let max = skeg_vector::MAX_L_SEARCH;
    let tmp = tempfile::TempDir::new().unwrap();
    let err =
        match DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, max + 1, QuantKind::Int8) {
            Err(e) => e,
            Ok(_) => panic!("L past the ceiling must be refused"),
        };
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err}");
    assert!(
        err.to_string().contains(&max.to_string()),
        "the refusal names the ceiling: {err}"
    );
    assert!(
        std::fs::read_dir(tmp.path()).unwrap().next().is_none(),
        "a refused create writes nothing"
    );

    let idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, max, QuantKind::Int8).unwrap();
    assert_eq!(idx.l_search(), max);
    drop(idx);
    let reopened =
        DiskVamanaIndex::open_with_tier_full(tmp.path(), QuantKind::Int8, false, false).unwrap();
    assert_eq!(
        reopened.l_search(),
        max,
        "the maximum is accepted and reopens"
    );
    drop(reopened);

    // A header claiming more than the ceiling is corrupt input, not a beam.
    let graph = ["graph.vmn", "g0/graph.vmn", "g1/graph.vmn"]
        .iter()
        .map(|s| tmp.path().join(s))
        .find(|p| p.exists())
        .expect("a base graph");
    let mut bytes = std::fs::read(&graph).unwrap();
    bytes[24..28].copy_from_slice(&((max as u32) + 1).to_le_bytes());
    std::fs::write(&graph, &bytes).unwrap();
    let err = match DiskVamanaIndex::open_with_tier_full(tmp.path(), QuantKind::Int8, false, false)
    {
        Err(e) => e,
        Ok(_) => panic!("a header past the ceiling must not open"),
    };
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "{err}");
    assert!(
        err.to_string().contains("l_search"),
        "the refusal says which field: {err}"
    );
}

#[test]
fn a_search_override_past_the_ceiling_is_refused_before_any_walk() {
    // Reported on a4f5ce1: the ceiling covered the create and the header
    // but not the search override, so a direct consumer of the crate could
    // pass usize::MAX and size the beam from it. The refusal must come
    // before the walk allocates anything: an empty index, whose search
    // returns before walking, still refuses.
    let max = skeg_vector::MAX_L_SEARCH;
    let tmp = tempfile::TempDir::new().unwrap();
    let idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
    let q = vec_for(1);
    type Search<'a> = Box<dyn Fn(usize) -> std::io::Result<Vec<(u64, f32)>> + 'a>;
    let refused: [(&str, Search); 3] = [
        ("search_with_l", Box::new(|l| idx.search_with_l(&q, 10, l))),
        (
            "search_with_params",
            Box::new(|l| idx.search_with_params(&q, 10, l, 80)),
        ),
        (
            "search_filtered",
            Box::new(|l| idx.search_filtered(&q, 10, l, &|_| true, &[], 1.0)),
        ),
    ];
    for (api, search) in &refused {
        for l in [max + 1, usize::MAX] {
            let err = search(l).expect_err(api);
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{api}: {err}");
            assert!(
                err.to_string().contains(&max.to_string()),
                "{api}: the refusal names the ceiling: {err}"
            );
        }
        assert!(search(max).is_ok(), "{api}: the ceiling itself is accepted");
        assert!(search(0).is_ok(), "{api}: 0 is the index's own L");
    }
}

#[test]
fn a_built_index_round_trips_at_the_ceiling_and_is_refused_past_it_before_any_write() {
    // Reported on a4f5ce1: `VamanaConfig::l_search` was copied into the
    // index and written by `save`, and the same HEAD then refused to open
    // what it had written. The refusal is now at the build, so nothing is
    // ever built or written with an L the open would reject.
    use skeg_vector::{VamanaConfig, VamanaIndex};
    let max = skeg_vector::MAX_L_SEARCH;
    let n = 64u64;
    let vectors: Vec<f32> = (0..n).flat_map(vec_for).collect();
    let ids: Vec<u64> = (0..n).collect();
    let past = VamanaConfig {
        l_search: max + 1,
        ..VamanaConfig::default()
    };
    let err = match VamanaIndex::try_build(vectors.clone(), ids.clone(), DIM, &past) {
        Err(e) => e,
        Ok(_) => panic!("L past the ceiling must not build"),
    };
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err}");
    assert!(err.to_string().contains(&max.to_string()), "{err}");

    let at = VamanaConfig {
        l_search: max,
        ..VamanaConfig::default()
    };
    let built = VamanaIndex::try_build(vectors, ids, DIM, &at).unwrap();
    let tmp = tempfile::TempDir::new().unwrap();
    built.save(tmp.path()).unwrap();
    let opened = DiskVamanaIndex::open(tmp.path()).unwrap();
    assert_eq!(opened.l_search(), max, "the ceiling round-trips");
}

#[test]
#[should_panic(expected = "l_search")]
fn the_infallible_build_panics_past_the_ceiling_instead_of_building() {
    use skeg_vector::{VamanaConfig, VamanaIndex};
    let vectors: Vec<f32> = (0..4u64).flat_map(vec_for).collect();
    let past = VamanaConfig {
        l_search: skeg_vector::MAX_L_SEARCH + 1,
        ..VamanaConfig::default()
    };
    let _ = VamanaIndex::build(vectors, vec![0, 1, 2, 3], DIM, &past);
}

#[test]
#[should_panic(expected = "l_search")]
fn the_quiver_build_refuses_l_past_the_ceiling_before_it_reads_the_input() {
    // Reported on c145929: the QuIVer wrapper rotated and sign-quantised
    // the whole dataset and built both sources before the shared check
    // ran. The input here is one the transformation itself cannot
    // accept, a dimension of zero: the sign quantiser chunks the dataset
    // by `dim` and panics on a zero chunk, so the L message is the proof
    // that the input was not touched (measured on c145929: the panic was
    // the rotation's "dim must be positive").
    use skeg_vector::{VamanaConfig, VamanaIndex};
    let past = VamanaConfig {
        l_search: skeg_vector::MAX_L_SEARCH + 1,
        ..VamanaConfig::default()
    };
    let _ = VamanaIndex::build_quiver_tq1(vec![1.0; 8], vec![0], 0, &past);
}
