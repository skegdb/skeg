// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A flush begun after a background consolidate began, against the rows the
//! consolidate had already taken. The consolidate's snapshot holds the
//! delta's rows at its begin; a flush begun later takes the whole delta,
//! those rows included. If both publish, the new base and the flush's run
//! hold the same `(id, version)`: a copy nothing needs, that no rule
//! removes, and that every query walks.
//!
//! What may overlap and what may not: a run row with a NEWER version than
//! the base's is an overwrite and must stay; a run row with the SAME version
//! as the base's is a duplicate. The oracle checks content, versions, the
//! logical count and the physical layers, on the live object and after a
//! reopen, and then a delete, a maintenance and a reopen on top.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::Path;

use skeg_vector::failpoint::{self, WriteFailpoint};
use skeg_vector::{DiskVamanaIndex, QuantKind, VectorVersion};

const DIM: usize = 8;

fn vec_of(id: u64, version: u64) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((id as usize * 8 + j + version as usize * 13) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

/// `id -> version` for every live row the index must serve.
type Want = BTreeMap<u64, u64>;

struct Store {
    idx: DiskVamanaIndex,
    want: Want,
    next: u64,
}

impl Store {
    fn new(dir: &Path) -> Self {
        // As the server creates an index (a V3 WAL, which carries versions),
        // with a base of 64 rows folded in.
        let mut idx = DiskVamanaIndex::create_empty_with_tier(
            dir,
            DIM,
            64,
            QuantKind::TurboQuant { bits: 2 },
        )
        .unwrap();
        idx.set_auto_flush(false);
        let mut s = Self {
            idx,
            want: Want::new(),
            next: 1,
        };
        for id in 0..64 {
            s.put(id);
        }
        s.idx.consolidate().unwrap().expect_clean();
        assert_eq!(
            (s.idx.main_len(), s.idx.delta_len()),
            (64, 0),
            "fixture: the base is folded"
        );
        s
    }

    fn put(&mut self, id: u64) {
        let v = self.next;
        self.next += 1;
        self.idx
            .insert_versioned(id, &vec_of(id, v), VectorVersion::new(v))
            .unwrap();
        self.want.insert(id, v);
    }

    fn del(&mut self, id: u64) {
        let v = self.next;
        self.next += 1;
        self.idx
            .delete_versioned(id, VectorVersion::new(v))
            .unwrap();
        self.want.remove(&id);
    }
}

/// Run and delta rows whose `(id, version)` the base also holds. A copy in
/// the delta is served no differently, but the next flush makes it a run.
fn duplicates(idx: &DiskVamanaIndex) -> usize {
    let (base, runs, delta) = idx.layers_for_tests();
    let base: std::collections::HashSet<(u64, u64)> = base.into_iter().collect();
    runs.iter()
        .flatten()
        .chain(delta.iter())
        .filter(|r| base.contains(r))
        .count()
}

/// Content, versions, count and layers of `idx` against `want`.
fn check(idx: &DiskVamanaIndex, want: &Want, what: &str) {
    let mut live = idx.live_ids();
    live.sort_unstable();
    assert_eq!(
        live,
        want.keys().copied().collect::<Vec<_>>(),
        "{what}: live ids"
    );
    assert_eq!(idx.len(), want.len(), "{what}: logical count");
    for (&id, &v) in want {
        assert_eq!(idx.version_of(id).get(), v, "{what}: version of {id}");
        assert_eq!(
            idx.get(id).unwrap().as_deref(),
            Some(&vec_of(id, v)[..]),
            "{what}: vector of {id}"
        );
    }
    assert_eq!(
        duplicates(idx),
        0,
        "{what}: copies duplicating the base's version: runs {:?} delta {:?}",
        idx.layers_for_tests().1,
        idx.layers_for_tests().2
    );
}

/// `check` on the live object, then after a reopen, then after a delete of
/// a few ids, a consolidate and another reopen.
fn check_through(mut s: Store, dir: &Path, what: &str) {
    check(&s.idx, &s.want, &format!("{what}, live"));
    drop(s.idx);
    s.idx = DiskVamanaIndex::open(dir).unwrap();
    s.idx.set_auto_flush(false);
    check(&s.idx, &s.want, &format!("{what}, reopened"));
    for id in [1000, 1005, 2003, 7] {
        if s.want.contains_key(&id) {
            s.del(id);
        }
    }
    s.idx.consolidate().unwrap().expect_clean();
    drop(s.idx);
    s.idx = DiskVamanaIndex::open(dir).unwrap();
    check(
        &s.idx,
        &s.want,
        &format!("{what}, after deletes, a consolidate and a reopen"),
    );
}

/// Case 1. The flush holds only rows the consolidate took: the same versions.
fn fully_covered(consolidate_first: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = Store::new(&dir);
    for i in 0..10 {
        s.put(1000 + i);
    }
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    let fjob = s.idx.flush_begin().unwrap();
    let cbuilt = cjob.build(&dir).unwrap();
    let fbuilt = fjob.map(|j| j.build(&dir).unwrap());
    if consolidate_first {
        s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
        if let Some(f) = fbuilt
            && let Ok(o) = s.idx.flush_finish(f)
        {
            o.expect_clean();
        }
    } else {
        if let Some(f) = fbuilt {
            s.idx.flush_finish(f).unwrap().expect_clean();
        }
        s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    }
    check_through(
        s,
        &dir,
        if consolidate_first {
            "covered, fold first"
        } else {
            "covered, flush first"
        },
    );
}

#[test]
fn a_flush_of_rows_the_fold_took_publishes_no_copy_fold_first() {
    fully_covered(true);
}

#[test]
fn a_flush_of_rows_the_fold_took_publishes_no_copy_flush_first() {
    fully_covered(false);
}

/// Case 2. After the fold's begin: new rows, an overwrite of a row it
/// took, a delete of a row it took and of a new one; then the flush.
fn mixed(consolidate_first: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = Store::new(&dir);
    for i in 0..10 {
        s.put(1000 + i);
    }
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    for i in 0..10 {
        s.put(2000 + i);
    }
    s.put(1003); // overwrite of a row the fold took
    s.del(1004); // delete of a row the fold took
    s.del(2004); // delete of a new row
    s.put(5); // overwrite of a base row
    let fjob = s.idx.flush_begin().unwrap().expect("new rows to flush");
    // An overwrite of a row the fold took, after the flush began: it stays in
    // the delta, the fold's replay must keep it.
    s.put(1006);
    let cbuilt = cjob.build(&dir).unwrap();
    let fbuilt = fjob.build(&dir).unwrap();
    if consolidate_first {
        s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
        if let Ok(o) = s.idx.flush_finish(fbuilt) {
            o.expect_clean();
        }
    } else {
        s.idx.flush_finish(fbuilt).unwrap().expect_clean();
        s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    }
    check_through(
        s,
        &dir,
        if consolidate_first {
            "mixed, fold first"
        } else {
            "mixed, flush first"
        },
    );
}

#[test]
fn writes_after_the_fold_began_survive_a_flush_fold_first() {
    mixed(true);
}

#[test]
fn writes_after_the_fold_began_survive_a_flush_flush_first() {
    mixed(false);
}

/// Case 3a. The fold fails before its commit: nothing it took may be lost, and
/// the flush publishes everything it holds, once.
#[test]
fn a_fold_failing_before_its_commit_loses_nothing_to_the_flush() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = Store::new(&dir);
    for i in 0..10 {
        s.put(1000 + i);
    }
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    s.put(2000);
    let fjob = s.idx.flush_begin().unwrap();
    failpoint::arm(WriteFailpoint::VersionsSidecarWrite);
    let cbuilt = cjob.build(&dir);
    failpoint::disarm_all();
    assert!(
        failpoint::fired(WriteFailpoint::VersionsSidecarWrite),
        "fixture: the fold's build did not fail"
    );
    assert!(cbuilt.is_err(), "fixture: the fold's build did not fail");
    drop(cbuilt);
    if let Some(j) = fjob {
        let f = j.build(&dir).unwrap();
        s.idx.flush_finish(f).unwrap().expect_clean();
    }
    // Whatever the flush did not take is still pending: flush it.
    if let Some(j) = s.idx.flush_begin().unwrap() {
        let f = j.build(&dir).unwrap();
        s.idx.flush_finish(f).unwrap().expect_clean();
    }
    // A failed fold publishes nothing: the rows it had taken must not stay
    // held back from the flush.
    assert_eq!(
        s.idx.delta_len(),
        0,
        "rows a failed fold had taken were never flushed"
    );
    check_through(s, &dir, "fold failed before its commit");
}

/// Case 3b. The flush fails before its commit, after the fold committed.
#[test]
fn a_flush_failing_before_its_commit_after_the_fold_loses_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = Store::new(&dir);
    for i in 0..10 {
        s.put(1000 + i);
    }
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    s.put(2000);
    s.put(1003);
    let fjob = s.idx.flush_begin().unwrap().expect("rows to flush");
    let cbuilt = cjob.build(&dir).unwrap();
    let fbuilt = fjob.build(&dir).unwrap();
    s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    failpoint::arm(WriteFailpoint::RunMarkerSync);
    let r = s.idx.flush_finish(fbuilt);
    failpoint::disarm_all();
    if failpoint::fired(WriteFailpoint::RunMarkerSync) {
        assert!(r.is_err(), "the flush's failure was not reported");
    }
    if let Some(j) = s.idx.flush_begin().unwrap() {
        let f = j.build(&dir).unwrap();
        s.idx.flush_finish(f).unwrap().expect_clean();
    }
    check_through(s, &dir, "flush failed before its commit");
}

/// Case 3c. The fold's publication is not certified (the directory sync after
/// CURRENT fails): the flush must not publish on an uncertified base, and
/// once certified everything is served once.
#[test]
fn a_flush_after_an_uncertified_fold_waits_and_then_publishes_once() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = Store::new(&dir);
    for i in 0..10 {
        s.put(1000 + i);
    }
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    s.put(2000);
    let fjob = s.idx.flush_begin().unwrap();
    let cbuilt = cjob.build(&dir).unwrap();
    let fbuilt = fjob.map(|j| j.build(&dir).unwrap());
    failpoint::arm(WriteFailpoint::BaseCurrentDirSync);
    let fin = s.idx.consolidate_finish(cbuilt).unwrap();
    assert!(
        failpoint::fired(WriteFailpoint::BaseCurrentDirSync),
        "fixture: the certification was not refused"
    );
    drop(fin);
    if let Some(f) = fbuilt {
        // Still refused: the base is not certified.
        let _ = s.idx.flush_finish(f);
    }
    failpoint::disarm_all();
    if let Some(j) = s.idx.flush_begin().unwrap() {
        let f = j.build(&dir).unwrap();
        s.idx.flush_finish(f).unwrap().expect_clean();
    }
    check_through(s, &dir, "flush after an uncertified fold");
}

/// A fold running while a flush compacts the WAL: rows deleted before the
/// fold began, the fold's base, and rows written after its begin that the
/// flush takes.
fn fold_under_a_wal_compaction(dir: &Path) -> Store {
    let mut s = Store::new(dir);
    for id in 0..20 {
        s.del(id);
    }
    assert_eq!(
        s.idx.tombstone_count(),
        20,
        "fixture: the deleted base rows are tombstoned"
    );
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    // Written after the fold began: the flush takes them, and compacts the
    // WAL while the fold is still building.
    for i in 0..5 {
        s.put(1000 + i);
    }
    let fjob = s
        .idx
        .flush_begin()
        .unwrap()
        .expect("rows the fold did not take");
    let cbuilt = cjob.build(dir).unwrap();
    let fbuilt = fjob.build(dir).unwrap();
    s.idx.flush_finish(fbuilt).unwrap().expect_clean();
    s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    s
}

/// No deleted row comes back: the live rows, their versions and vectors are
/// the model's, on the live object, after a reopen, and after further
/// deletes, a fold and a reopen.
#[test]
fn a_fold_under_a_wal_compaction_brings_no_deleted_row_back() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let s = fold_under_a_wal_compaction(&dir);
    check_through(s, &dir, "fold under a WAL compaction");
}

/// The fold reclaims the tombstones of the rows it drops; the compacted WAL
/// must not give them back, live or on a reopen. They mask nothing - no
/// layer holds those rows - but each is counted as a dead row, rewritten
/// into every compaction and weighs on the next fold's trigger.
#[test]
fn a_fold_under_a_wal_compaction_keeps_the_tombstones_it_reclaimed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let s = fold_under_a_wal_compaction(&dir);
    let live = s.idx.tombstone_count();
    drop(s);
    let reopened = DiskVamanaIndex::open(&dir).unwrap().tombstone_count();
    assert_eq!(
        (live, reopened),
        (0, 0),
        "tombstones of rows no layer holds (live, reopened)"
    );
}

/// The tombstones that do mask something stay: rows of the fold's base
/// deleted AFTER its begin are in the new base, and only their tombstones,
/// carried by the WAL the flush compacted, keep them out - live, on a
/// reopen, and after a further fold.
#[test]
fn a_fold_under_a_wal_compaction_keeps_the_deletes_made_after_its_begin() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = Store::new(&dir);
    for id in 0..20 {
        s.del(id);
    }
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    for id in 30..36 {
        s.del(id);
    }
    // Written and deleted after the begin: the delete masks the insert.
    s.put(2000);
    s.del(2000);
    s.put(1000);
    let fjob = s
        .idx
        .flush_begin()
        .unwrap()
        .expect("rows the fold did not take");
    let cbuilt = cjob.build(&dir).unwrap();
    let fbuilt = fjob.build(&dir).unwrap();
    s.idx.flush_finish(fbuilt).unwrap().expect_clean();
    // Appended to the compacted WAL before the fold finishes: an insert and
    // the delete that masks it, both in the suffix it replays.
    s.put(4000);
    s.del(4000);
    s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    assert!(
        s.idx.tombstone_count() >= 6,
        "the deletes made after the begin"
    );
    check_through(s, &dir, "deletes after the fold's begin");
}

/// A flush still in flight when the fold finishes: its run is not published
/// yet, and the rule keeps every tombstone - nothing is dropped on a guess.
#[test]
fn a_fold_finishing_under_a_flush_in_flight_keeps_every_tombstone() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = fold_under_a_wal_compaction(&dir);
    for id in 20..23 {
        s.del(id);
    }
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    s.put(3000);
    let first = s.idx.flush_begin().unwrap().expect("a row to flush");
    let built = first.build(&dir).unwrap();
    s.idx.flush_finish(built).unwrap().expect_clean();
    s.put(3001);
    let in_flight = s.idx.flush_begin().unwrap().expect("a row to flush");
    let cbuilt = cjob.build(&dir).unwrap();
    s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    assert_eq!(
        s.idx.tombstone_count(),
        3,
        "the rule keeps what a flush in flight may need"
    );
    let fbuilt = in_flight.build(&dir).unwrap();
    s.idx.flush_finish(fbuilt).unwrap().expect_clean();
    check_through(s, &dir, "a fold under a flush in flight");
}

/// A flush begun before a fold: the fold takes the flush's rows whole, and
/// once it has committed the run the flush is building can never be
/// published.
fn flush_then_fold(s: &mut Store) -> (skeg_vector::FlushJob, skeg_vector::ConsolidateJob) {
    for i in 0..400 {
        s.put(1000 + i);
    }
    let fjob = s.idx.flush_begin().unwrap().expect("rows to flush");
    let cjob = s
        .idx
        .consolidate_begin()
        .unwrap()
        .expect("something to fold");
    (fjob, cjob)
}

#[test]
fn a_flush_a_committed_fold_took_over_stops_building() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = Store::new(&dir);
    let (fjob, cjob) = flush_then_fold(&mut s);
    let cbuilt = cjob.build(&dir).unwrap();
    s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    let err = fjob
        .build(&dir)
        .err()
        .expect("the flush built a run whose rows a committed fold already published");
    assert_eq!(err.kind(), std::io::ErrorKind::Interrupted, "{err}");
}

/// The stopped flush loses nothing and leaves no copy, with writes landing
/// while the fold builds, and with or without another flush after it.
fn stopped_flush(flush_again: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut s = Store::new(&dir);
    let (fjob, cjob) = flush_then_fold(&mut s);
    // Writes while the fold builds: an overwrite of a row it took, a new one,
    // and a delete of a row it took.
    s.put(1003);
    s.put(5000);
    s.del(1010);
    let cbuilt = cjob.build(&dir).unwrap();
    s.idx.consolidate_finish(cbuilt).unwrap().expect_clean();
    assert!(fjob.build(&dir).is_err(), "fixture: the flush is stopped");
    if flush_again && let Some(job) = s.idx.flush_begin().unwrap() {
        let built = job.build(&dir).unwrap();
        s.idx.flush_finish(built).unwrap().expect_clean();
    }
    check_through(
        s,
        &dir,
        if flush_again {
            "stopped flush, another flush after it"
        } else {
            "stopped flush, nothing after it"
        },
    );
}

#[test]
fn a_stopped_flush_loses_nothing() {
    stopped_flush(false);
}

#[test]
fn a_stopped_flush_loses_nothing_with_a_flush_after_it() {
    stopped_flush(true);
}
