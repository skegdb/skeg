// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A bounded sample of live ids visits at most the bound, whatever the
//! index holds.
//!
//! `live_ids_with_versions` materialises every live id; a caller that wants
//! sixty-four of them and takes sixty-four off that vector has still paid
//! for all of them, under the index's read lock. Measured,
//! `SKEG.VINDEX.INFO` did exactly that. The sample reports how many ids it
//! visited, and that is what these tests hold to the bound.

use skeg_vector::{DiskVamanaIndex, QuantKind, VamanaConfig, VamanaIndex, VectorVersion};

const DIM: usize = 8;

fn corpus(n: usize) -> Vec<f32> {
    (0..n * DIM)
        .map(|i| ((i * 7919) % 1000) as f32 / 1000.0)
        .collect()
}

fn folded(n: usize) -> (tempfile::TempDir, DiskVamanaIndex) {
    let tmp = tempfile::TempDir::new().unwrap();
    let idx = VamanaIndex::build(
        corpus(n),
        (0..n as u64).collect(),
        DIM,
        &VamanaConfig::default(),
    );
    idx.save(tmp.path()).unwrap();
    let disk =
        DiskVamanaIndex::open_with_tier_full(tmp.path(), QuantKind::Int8, false, false).unwrap();
    (tmp, disk)
}

#[test]
fn a_sample_of_a_folded_index_visits_no_more_than_the_bound() {
    let (_tmp, disk) = folded(5_000);
    let sample = disk.sample_live_ids_with_versions(64);
    assert_eq!(sample.ids.len(), 64);
    assert!(
        sample.visited <= 64,
        "5,000 rows in the base, 64 asked for: visited {}",
        sample.visited
    );
    assert!(sample.ids.iter().all(|(_, v)| *v == VectorVersion::LEGACY));
}

#[test]
fn a_sample_over_a_dirty_index_skips_tombstones_and_overwrites_within_its_budget() {
    let (_tmp, mut disk) = folded(200);
    disk.set_auto_flush(false);
    // Overwrite 50 base rows in the delta, delete 50 others, add 50 new ones.
    for id in 0..50u64 {
        disk.insert(id, &corpus(1)).unwrap();
    }
    for id in 50..100u64 {
        disk.delete(id).unwrap();
    }
    for id in 1_000..1_050u64 {
        disk.insert(id, &corpus(1)).unwrap();
    }
    let sample = disk.sample_live_ids_with_versions(64);
    assert!(sample.ids.len() <= 64);
    let ids: std::collections::HashSet<u64> = sample.ids.iter().map(|(id, _)| *id).collect();
    assert_eq!(
        ids.len(),
        sample.ids.len(),
        "no id twice, an overwrite appears once"
    );
    assert!(
        ids.iter().all(|id| !(50..100).contains(id)),
        "a tombstoned id is not live"
    );
    // Every visited id is either returned or skipped as dead or duplicate:
    // the walk stops at the bound plus what it had to skip, never at the
    // whole index.
    assert!(sample.visited <= 64, "visited {}", sample.visited);
}

#[test]
fn five_thousand_leading_tombstones_do_not_make_the_sample_walk_them() {
    // The walk stopped when it had
    // found `limit` live ids, so dead rows in front of the first live one
    // were all visited, under the read lock. The bound is on visits.
    let (_tmp, mut disk) = folded(5_064);
    disk.set_auto_flush(false);
    for id in 0..5_000u64 {
        disk.delete(id).unwrap();
    }
    let sample = disk.sample_live_ids_with_versions(64);
    assert!(sample.visited <= 64, "visited {}", sample.visited);
    assert!(
        sample.ids.len() <= 64,
        "fewer than the bound is the price of the bound: {}",
        sample.ids.len()
    );
    assert!(sample.ids.iter().all(|(id, _)| *id >= 5_000));
}

#[test]
fn duplicates_between_base_and_a_run_count_as_visits() {
    let (tmp, mut disk) = folded(200);
    disk.set_auto_flush(false);
    // Overwrite every base row so a run holds the same 200 ids.
    for id in 0..200u64 {
        disk.insert(id, &corpus(1)).unwrap();
    }
    let job = disk.flush_begin().unwrap().expect("a delta to flush");
    let built = job.build(tmp.path()).unwrap();
    let outcome = disk.flush_finish(built).unwrap();
    assert!(matches!(outcome, skeg_vector::FinishOutcome::Committed));
    assert!(disk.run_count() > 0);
    let sample = disk.sample_live_ids_with_versions(64);
    assert!(sample.visited <= 64, "visited {}", sample.visited);
    let ids: std::collections::HashSet<u64> = sample.ids.iter().map(|(id, _)| *id).collect();
    assert_eq!(ids.len(), sample.ids.len(), "no id twice");
}

#[test]
fn a_sample_larger_than_the_index_is_the_whole_live_set() {
    let (_tmp, disk) = folded(10);
    let sample = disk.sample_live_ids_with_versions(64);
    assert_eq!(sample.ids.len(), 10);
    assert_eq!(sample.visited, 10);
}

#[test]
fn the_base_graph_time_is_the_live_slots_graph_and_moves_with_no_flush() {
    let (tmp, mut disk) = folded(200);
    let first = disk
        .base_graph_modified()
        .unwrap()
        .expect("a fresh index has a base");
    // `save` writes the legacy layout, the base at the root; the server's
    // create writes a slot named by CURRENT. Either way there is one base.
    let bases: Vec<_> = ["graph.vmn", "g0/graph.vmn", "g1/graph.vmn"]
        .iter()
        .map(|s| tmp.path().join(s))
        .filter(|p| p.exists())
        .collect();
    assert_eq!(bases.len(), 1, "one base graph: {bases:?}");
    assert_eq!(
        std::fs::metadata(&bases[0]).unwrap().modified().unwrap(),
        first
    );
    // A flush writes a run's graph, not the base's.
    disk.set_auto_flush(false);
    for id in 1_000..1_100u64 {
        disk.insert(id, &corpus(1)).unwrap();
    }
    let job = disk.flush_begin().unwrap().expect("a delta to flush");
    std::thread::sleep(std::time::Duration::from_millis(20));
    let built = job.build(tmp.path()).unwrap();
    let outcome = disk.flush_finish(built).unwrap();
    assert!(
        matches!(outcome, skeg_vector::FinishOutcome::Committed),
        "the flush finished clean: {outcome:?}"
    );
    assert!(disk.run_count() > 0, "the flush produced a run");
    assert_eq!(
        disk.base_graph_modified().unwrap().unwrap(),
        first,
        "a run's graph is newer, the base's is not"
    );
}

#[test]
fn a_flat_index_with_dead_leading_rows_is_bounded_the_same_way() {
    let mut flat = skeg_vector::FlatIndex::new(DIM, QuantKind::Int8);
    for id in 0..5_064u64 {
        flat.insert(id, &corpus(1));
    }
    for id in 0..5_000u64 {
        flat.delete(id);
    }
    let sample = flat.sample_live_ids_with_versions(64);
    assert!(sample.visited <= 64, "visited {}", sample.visited);
    assert!(sample.ids.iter().all(|(id, _)| *id >= 5_000));
}

#[test]
fn unfolded_state_is_seen_through_a_flush_in_flight_and_gone_after_a_consolidate() {
    // Between flush_begin and
    // flush_finish the delta is empty and no run exists yet, and a dirty
    // derived from those counts said false with a build in flight.
    let (tmp, mut disk) = folded(50);
    assert!(
        !disk.has_unfolded_state(),
        "a freshly folded index owes nothing"
    );
    disk.set_auto_flush(false);
    for id in 1_000..1_020u64 {
        disk.insert(id, &corpus(1)).unwrap();
    }
    assert!(disk.has_unfolded_state(), "rows in the delta");
    let job = disk.flush_begin().unwrap().expect("a delta to flush");
    assert_eq!(disk.delta_len(), 0, "the delta moved to flushing");
    assert_eq!(disk.run_count(), 0, "and no run is published yet");
    assert!(
        disk.has_unfolded_state(),
        "the flush in flight is unfolded state"
    );
    let built = job.build(tmp.path()).unwrap();
    let outcome = disk.flush_finish(built).unwrap();
    assert!(matches!(outcome, skeg_vector::FinishOutcome::Committed));
    assert!(disk.run_count() > 0);
    assert!(disk.has_unfolded_state(), "a run not merged into the base");
    let job = disk
        .consolidate_begin()
        .unwrap()
        .expect("something to consolidate");
    let built = job.build(tmp.path()).unwrap();
    let outcome = disk.consolidate_finish(built).unwrap();
    assert!(matches!(outcome, skeg_vector::FinishOutcome::Committed));
    assert!(!disk.has_unfolded_state(), "folded: nothing owed");
    disk.delete(1_000).unwrap();
    assert!(
        disk.has_unfolded_state(),
        "a tombstone against the base is owed work"
    );
}

/// Every window of a walk, resumed at its `next`, sorted: each id once.
fn walked(
    window: impl Fn(usize, &mut Vec<(usize, u64, VectorVersion)>) -> skeg_vector::LiveWindow,
    max: usize,
) -> Vec<(u64, VectorVersion)> {
    let (mut at, mut got) = (0usize, Vec::new());
    loop {
        let mut taken = Vec::new();
        let w = window(at, &mut taken);
        assert!(w.next - at <= max && (w.next > at || w.next == w.len));
        assert!(
            taken.iter().all(|&(p, _, _)| p >= at && p < w.next),
            "positions inside the window"
        );
        got.extend(taken.into_iter().map(|(_, id, v)| (id, v)));
        if w.next == w.len {
            break;
        }
        at = w.next;
    }
    let n = got.len();
    got.sort_unstable();
    got.dedup();
    assert_eq!(got.len(), n, "window {max}: an id taken twice");
    got
}

#[test]
fn a_flat_index_walks_its_live_rows_in_windows() {
    let mut flat = skeg_vector::FlatIndex::new(DIM, QuantKind::Int8);
    for id in 0..50u64 {
        flat.insert_versioned(id, &corpus(1), VectorVersion::new(id + 1));
    }
    for id in (0..50u64).step_by(2) {
        flat.delete(id);
    }
    flat.insert_versioned(7, &corpus(1), VectorVersion::new(99));
    let mut want = flat.live_ids_with_versions();
    want.sort_unstable();
    for max in [1, 4, 1000] {
        assert_eq!(
            walked(|at, out| flat.live_window(at, max, out), max),
            want,
            "window {max}"
        );
    }
}

#[test]
fn a_flush_in_flight_is_walked_once_beside_the_delta() {
    let (_tmp, mut disk) = folded(50);
    disk.set_auto_flush(false);
    for id in 50..60u64 {
        disk.insert_versioned(id, &corpus(1), VectorVersion::new(100 + id))
            .unwrap();
    }
    let _job = disk.flush_begin().unwrap().expect("a delta to flush");
    // Rewrites of rows now in the flushing layer and in the base.
    for id in [52u64, 53, 4] {
        disk.insert_versioned(id, &corpus(1), VectorVersion::new(300 + id))
            .unwrap();
    }
    disk.delete_versioned(55, VectorVersion::new(400)).unwrap();
    let mut want: Vec<(u64, VectorVersion)> = disk
        .live_ids()
        .into_iter()
        .map(|id| (id, disk.version_of(id)))
        .collect();
    want.sort_unstable();
    for max in [1, 3, 1000] {
        assert_eq!(
            walked(|at, out| disk.live_window(at, max, out), max),
            want,
            "window {max}"
        );
    }
}
