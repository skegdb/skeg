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
    // Observable through the candidate count the walk visits: a deeper
    // list visits more. With 37 as the index's L, `0` must behave like 37
    // and an explicit 200 must walk deeper than 37 does.
    let tmp = tempfile::TempDir::new().unwrap();
    let mut idx =
        DiskVamanaIndex::create_empty_with_tier(tmp.path(), DIM, 37, QuantKind::Int8).unwrap();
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
    // Five walks per L and the median: the count jitters by a few visits
    // from one walk to the next (measured: 37, 37, 39, 45 for L = 37), so
    // an exact equality would be a flake and a band is the honest claim.
    let median = |l: usize| {
        let mut v: Vec<u64> = (0..5).map(|_| walk(l)).collect();
        v.sort_unstable();
        v[2]
    };
    walk(37);
    let by_37 = median(37);
    let by_default = median(0);
    let by_200 = median(200);
    assert!(
        by_default.abs_diff(by_37) * 5 <= by_37,
        "l_search 0 is the index's own L, within a fifth: {by_default} vs {by_37}"
    );
    assert!(
        by_200 > by_37 * 3,
        "an explicit deeper list visits more: {by_200} vs {by_37}"
    );
}
