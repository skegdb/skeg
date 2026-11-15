// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! `diag-timing` against what a trace has to support: who waited for what,
//! which request a stamp belongs to, and how a search ended. The record is
//! process-wide: these tests run one at a time and start from an empty one,
//! and find their own requests by the index name the merge record carries,
//! since the crate's other tests search at the same time.
//!
//! Stamps are compared only where one causes the other. Across shards, and
//! between a send returning and the shard receiving, events overlap.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use crate::diag_timing::{self, Record};
use crate::failpoint::{
    SearchFailpoint, arm_search_gate_at, release_search_gate_at, wait_search_reached,
};
use crate::shard::ShardSet;

const HOLD: Duration = Duration::from_millis(300);
const HOLD_NS: u64 = 250_000_000;

static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn v(i: u64) -> Vec<f32> {
    vec![1.0, i as f32 * 0.01, 0.5, 0.25]
}

async fn index(s: &ShardSet, name: &str) {
    s.vindex_create(name, 4, 1, 1).await.unwrap();
    for id in 0..40u64 {
        s.vset(name, id, v(id), 0, None, None).await.unwrap();
    }
}

type Coord = (u64, u64, u64, &'static str);
/// `(received, read_from, read_acquired, wait_from, reply_ready, outcome)`.
type Task = (u64, u64, u64, u64, u64, &'static str);
type Walk = (u64, u64, u64);

/// One request of the test's index: every record that names it, by shard.
#[derive(Default, Debug)]
struct Seen {
    coord: BTreeMap<u32, Coord>,
    task: BTreeMap<u32, Task>,
    walk: BTreeMap<u32, Walk>,
    /// `(targets, start, merge_start, merge_end, outcome)`.
    merge: Option<(u32, u64, u64, u64, &'static str)>,
}

/// A shard with two records of one kind for one request is a confusion.
fn once<T: std::fmt::Debug>(m: &mut BTreeMap<u32, T>, shard: u32, t: T) {
    if let Some(old) = m.insert(shard, t) {
        panic!("shard {shard} recorded twice for one request: {old:?}");
    }
}

/// Everything recorded so far, drained, grouped by request; only requests
/// whose merge record names `name` are kept.
fn requests_of(name: &str, all: &mut Vec<Record>) -> BTreeMap<u64, Seen> {
    let (records, counts) = diag_timing::drain();
    assert_eq!(counts.dropped, 0, "records were dropped");
    all.extend(records);
    let tag = diag_timing::index_tag(name);
    let mut out: BTreeMap<u64, Seen> = BTreeMap::new();
    for r in all.iter() {
        if let Record::Merge {
            req,
            index,
            targets,
            start,
            merge_start,
            merge_end,
            outcome,
        } = *r
            && index == tag
        {
            out.entry(req).or_default().merge =
                Some((targets, start, merge_start, merge_end, outcome));
        }
    }
    for r in all.iter() {
        match *r {
            Record::Coord {
                req,
                shard,
                send_start,
                send_accepted,
                collected,
                end,
            } => {
                if let Some(s) = out.get_mut(&req) {
                    once(
                        &mut s.coord,
                        shard,
                        (send_start, send_accepted, collected, end),
                    );
                }
            }
            Record::Task {
                req,
                shard,
                received,
                read_from,
                read_acquired,
                wait_from,
                reply_ready,
                outcome,
            } => {
                if let Some(s) = out.get_mut(&req) {
                    once(
                        &mut s.task,
                        shard,
                        (
                            received,
                            read_from,
                            read_acquired,
                            wait_from,
                            reply_ready,
                            outcome,
                        ),
                    );
                }
            }
            Record::Walk {
                req,
                shard,
                dequeued,
                lock_acquired,
                search_end,
            } => {
                if let Some(s) = out.get_mut(&req) {
                    once(&mut s.walk, shard, (dequeued, lock_acquired, search_end));
                }
            }
            Record::Merge { .. } | Record::Job { .. } => {}
        }
    }
    out
}

/// The requests of `name`, once each holds a task record per shard asked
/// or a bounded wait has passed: a shard task can end after its
/// coordinator has.
async fn requests_ended(name: &str) -> BTreeMap<u64, Seen> {
    let mut all = Vec::new();
    for _ in 0..200 {
        let reqs = requests_of(name, &mut all);
        if !reqs.is_empty()
            && reqs
                .values()
                .all(|s| s.task.len() == s.merge.unwrap().0 as usize)
        {
            return reqs;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    requests_of(name, &mut all)
}

fn ordered(chain: &[u64]) -> bool {
    chain.windows(2).all(|w| w[0] <= w[1])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_shard_of_every_search_is_stamped_once_in_causal_order() {
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = tempfile::tempdir().unwrap();
    let s = Arc::new(ShardSet::open(dir.path(), 2).unwrap());
    index(&s, "order").await;
    // Two at once, so a stamp given to the wrong request shows.
    let (a, b) = (Arc::clone(&s), Arc::clone(&s));
    let (ra, rb) = tokio::join!(
        async move { a.vsearch("order", v(3), 5, 0, 0, false, None).await },
        async move { b.vsearch("order", v(9), 5, 0, 0, false, None).await },
    );
    ra.unwrap();
    rb.unwrap();
    let reqs = requests_ended("order").await;
    assert_eq!(reqs.len(), 2, "{reqs:?}");
    for seen in reqs.values() {
        let (targets, start, merge_start, merge_end, outcome) = seen.merge.unwrap();
        assert_eq!((targets, outcome), (2, "ok"), "{seen:?}");
        assert_eq!(
            (seen.coord.len(), seen.task.len(), seen.walk.len()),
            (2, 2, 2),
            "{seen:?}"
        );
        for shard in 0..2u32 {
            let (send_start, send_accepted, collected, end) = seen.coord[&shard];
            let (received, read_from, read_acquired, wait_from, reply_ready, task_outcome) =
                seen.task[&shard];
            let (dequeued, lock_acquired, search_end) = seen.walk[&shard];
            assert_eq!(
                (end, task_outcome, dequeued),
                ("reply", "ok", 0),
                "{seen:?}"
            );
            assert!(
                start > 0 && ordered(&[start, send_start, send_accepted]),
                "{seen:?}"
            );
            assert!(
                ordered(&[
                    send_start,
                    received,
                    read_from,
                    read_acquired,
                    wait_from,
                    lock_acquired,
                    search_end,
                    reply_ready,
                    collected,
                    merge_start,
                    merge_end
                ]),
                "shard {shard}: {seen:?}"
            );
        }
    }
}

fn pooled(dir: &std::path::Path, shards: usize) -> Arc<ShardSet> {
    Arc::new(
        ShardSet::open_mode_with_workers(
            dir,
            shards,
            false,
            skeg_vector::QuantKind::TurboQuant { bits: 2 },
            2,
        )
        .unwrap(),
    )
}

/// Park one walk on `name` with the index's write lock held, run `second`
/// meanwhile, release after `HOLD`, and wait for both.
async fn park_then<F>(s: &Arc<ShardSet>, name: &'static str, second: F)
where
    F: std::future::Future + Send + 'static,
    F::Output: Send + 'static,
{
    arm_search_gate_at(SearchFailpoint::WalkHoldsTheIndexLock, name);
    let first = {
        let s = Arc::clone(s);
        tokio::spawn(async move { s.vsearch(name, v(1), 5, 0, 0, false, None).await })
    };
    wait_search_reached(SearchFailpoint::WalkHoldsTheIndexLock, name).await;
    let second = tokio::spawn(second);
    tokio::time::sleep(HOLD).await;
    release_search_gate_at(SearchFailpoint::WalkHoldsTheIndexLock, name);
    first.await.unwrap().unwrap();
    second.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_search_waiting_for_the_lock_is_counted_waiting_not_searching() {
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = tempfile::tempdir().unwrap();
    let s = pooled(dir.path(), 1);
    index(&s, "wait").await;
    let other = Arc::clone(&s);
    park_then(&s, "wait", async move {
        other
            .vsearch("wait", v(2), 5, 0, 0, false, None)
            .await
            .unwrap()
    })
    .await;
    let reqs = requests_ended("wait").await;
    assert_eq!(reqs.len(), 2, "{reqs:?}");
    // The held one searched through the hold; the other waited through it,
    // at the read lock, at the walk's, or across both.
    let (mut held, mut waited) = (0, 0);
    for seen in reqs.values() {
        let (received, read_from, read_acquired, wait_from, reply_ready, _) = seen.task[&0];
        let (dequeued, lock_acquired, search_end) = seen.walk[&0];
        assert!(
            ordered(&[
                received,
                read_from,
                read_acquired,
                wait_from,
                dequeued,
                lock_acquired,
                search_end,
                reply_ready
            ]),
            "{seen:?}"
        );
        let wait = (read_acquired - read_from) + (lock_acquired - wait_from);
        if search_end - lock_acquired >= HOLD_NS {
            held += 1;
            assert!(wait < HOLD_NS, "the held walk also waited: {seen:?}");
        } else {
            waited += 1;
            assert!(
                wait >= HOLD_NS,
                "the wait was not counted as waiting: {seen:?}"
            );
            // And nothing else in the task took the hold's time.
            assert!(reply_ready - received - wait < HOLD_NS, "{seen:?}");
        }
    }
    assert_eq!((held, waited), (1, 1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_walk_waiting_for_its_write_lock_is_counted_waiting_not_searching() {
    // A CHECK holds the index's READ lock: the search's dimension check
    // passes, and its walk waits for the write lock. Pooled and inline.
    let _one = SERIAL.lock().await;
    for workers in [2, 0] {
        diag_timing::drain();
        let dir = tempfile::tempdir().unwrap();
        let s = Arc::new(
            ShardSet::open_mode_with_workers(
                dir.path(),
                1,
                false,
                skeg_vector::QuantKind::TurboQuant { bits: 2 },
                workers,
            )
            .unwrap(),
        );
        index(&s, "walkwait").await;
        arm_search_gate_at(SearchFailpoint::CheckHoldsTheIndexLock, "walkwait");
        let checking = {
            let s = Arc::clone(&s);
            tokio::spawn(async move { s.check("walkwait").await })
        };
        wait_search_reached(SearchFailpoint::CheckHoldsTheIndexLock, "walkwait").await;
        let search = {
            let s = Arc::clone(&s);
            tokio::spawn(async move { s.vsearch("walkwait", v(2), 5, 0, 0, false, None).await })
        };
        tokio::time::sleep(HOLD).await;
        release_search_gate_at(SearchFailpoint::CheckHoldsTheIndexLock, "walkwait");
        checking.await.unwrap().unwrap();
        search.await.unwrap().unwrap();
        let reqs = requests_ended("walkwait").await;
        assert_eq!(reqs.len(), 1, "workers {workers}: {reqs:?}");
        let seen = reqs.values().next().unwrap();
        let (_, read_from, read_acquired, wait_from, _, _) = seen.task[&0];
        let (_, lock_acquired, search_end) = seen.walk[&0];
        assert!(
            read_acquired - read_from < HOLD_NS,
            "workers {workers}: a read beside a read waited: {seen:?}"
        );
        assert!(
            lock_acquired - wait_from >= HOLD_NS,
            "workers {workers}: the write lock's wait not counted: {seen:?}"
        );
        assert!(
            search_end - lock_acquired < HOLD_NS,
            "workers {workers}: the wait counted as search: {seen:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_reply_ready_before_its_turn_is_counted_ready_not_collected() {
    // The coordinator collects in shard order: shard 1's reply, ready while
    // shard 0 is still reading a payload, waits to be collected. The gate
    // holds the read of one row, so only the shard that owns it.
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = tempfile::tempdir().unwrap();
    let s = Arc::new(ShardSet::open(dir.path(), 2).unwrap());
    s.vindex_create("turn", 4, 1, 1).await.unwrap();
    for id in 0..40u64 {
        s.vset(
            "turn",
            id,
            v(id),
            0,
            None,
            Some(bytes::Bytes::from(vec![1u8; 8])),
        )
        .await
        .unwrap();
    }
    // Reopened: a blob still cached is answered without the read the gate
    // parks.
    s.shutdown().await.unwrap();
    drop(s);
    let s = Arc::new(ShardSet::open(dir.path(), 2).unwrap());
    // A row shard 0 answers with: the search is run once to see which.
    let hits = s
        .vsearch("turn", v(1), 10, 0, 0, false, None)
        .await
        .unwrap();
    let on_0 = hits
        .iter()
        .map(|h| h.0)
        .find(|id| crate::shard::shard_for(&id.to_le_bytes(), 2) == 0)
        .unwrap();
    diag_timing::drain();
    let key = on_0.to_string();
    arm_search_gate_at(SearchFailpoint::PayloadReadHolds, &key);
    let search = {
        let s = Arc::clone(&s);
        tokio::spawn(async move { s.vsearch("turn", v(1), 10, 0, 0, true, None).await })
    };
    wait_search_reached(SearchFailpoint::PayloadReadHolds, &key).await;
    tokio::time::sleep(HOLD).await;
    release_search_gate_at(SearchFailpoint::PayloadReadHolds, &key);
    search.await.unwrap().unwrap();
    let reqs = requests_ended("turn").await;
    assert_eq!(reqs.len(), 1, "{reqs:?}");
    let seen = reqs.values().next().unwrap();
    let ready_to_collected = |sh: u32| seen.coord[&sh].2 - seen.task[&sh].4;
    assert!(
        ready_to_collected(1) >= HOLD_NS,
        "shard 1 waited for its turn uncounted: {seen:?}"
    );
    assert!(
        ready_to_collected(0) < HOLD_NS,
        "shard 0 was collected as soon as it was ready: {seen:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_search_is_recorded_ended_not_in_flight() {
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = tempfile::tempdir().unwrap();
    let s = ShardSet::open(dir.path(), 2).unwrap();
    index(&s, "refused").await;
    s.vsearch("refused", vec![1.0; 3], 5, 0, 0, false, None)
        .await
        .unwrap_err();
    let reqs = requests_ended("refused").await;
    assert_eq!(reqs.len(), 1, "{reqs:?}");
    let seen = reqs.values().next().unwrap();
    assert_eq!(seen.merge.unwrap().4, "err", "{seen:?}");
    for shard in 0..2u32 {
        let (_, _, _, _, reply_ready, outcome) = seen.task[&shard];
        assert!(reply_ready > 0 && outcome == "refused", "{seen:?}");
        assert_eq!(seen.coord[&shard].3, "reply", "{seen:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_shard_past_the_deadline_is_recorded_expired() {
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = tempfile::tempdir().unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    index(&s, "late").await;
    s.set_vsearch_deadline(Duration::from_millis(100));
    arm_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "late");
    s.vsearch("late", v(1), 5, 0, 0, false, None)
        .await
        .unwrap_err();
    release_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "late");
    let reqs = requests_ended("late").await;
    assert_eq!(reqs.len(), 1, "{reqs:?}");
    let seen = reqs.values().next().unwrap();
    assert_eq!(seen.merge.unwrap().4, "err", "{seen:?}");
    let (_, _, collected, end) = seen.coord[&0];
    assert_eq!((collected, end), (0, "expired"), "{seen:?}");
    // The shard finished its work; nobody took the answer.
    assert_eq!(seen.task[&0].5, "ok", "{seen:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_search_dropped_before_its_answer_is_recorded_cancelled() {
    let _one = SERIAL.lock().await;
    diag_timing::drain();
    let dir = tempfile::tempdir().unwrap();
    let s = ShardSet::open(dir.path(), 1).unwrap();
    index(&s, "dropped").await;
    arm_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "dropped");
    let gone = tokio::time::timeout(
        Duration::from_millis(100),
        s.vsearch("dropped", v(1), 5, 0, 0, false, None),
    )
    .await;
    assert!(gone.is_err(), "the search was to be dropped mid-flight");
    release_search_gate_at(SearchFailpoint::ShardHoldsTheReply, "dropped");
    let reqs = requests_ended("dropped").await;
    assert_eq!(reqs.len(), 1, "{reqs:?}");
    let seen = reqs.values().next().unwrap();
    assert_eq!(seen.merge.unwrap().4, "cancelled", "{seen:?}");
    let (_, _, collected, end) = seen.coord[&0];
    assert_eq!((collected, end), (0, "abandoned"), "{seen:?}");
    assert!(
        seen.task.contains_key(&0),
        "the shard task ended too: {seen:?}"
    );
}

#[test]
fn the_record_is_bounded_and_counts_what_it_drops() {
    let _one = SERIAL.blocking_lock();
    diag_timing::drain();
    let walk = |i| Record::Walk {
        req: 0,
        shard: 0,
        dequeued: i,
        lock_acquired: i,
        search_end: i,
    };
    for i in 0..(diag_timing::CAPACITY as u64 + 10) {
        diag_timing::record(walk(i));
    }
    let (records, counts) = diag_timing::drain();
    assert!(records.len() <= diag_timing::CAPACITY);
    assert!(counts.dropped >= 10, "{counts:?}");
    let (_, counts) = diag_timing::drain();
    assert_eq!(counts.dropped, 0, "a drain starts the count again");
}

#[test]
fn the_capacity_is_read_from_its_variable_or_left_at_the_default() {
    assert_eq!(diag_timing::capacity_from(None), diag_timing::CAPACITY);
    assert_eq!(diag_timing::capacity_from(Some("5000000")), 5_000_000);
    for bad in ["", "0", "-1", "lots", "1e6"] {
        assert_eq!(
            diag_timing::capacity_from(Some(bad)),
            diag_timing::CAPACITY,
            "{bad:?}"
        );
    }
}

#[test]
fn a_dump_is_one_line_per_record_then_the_counts() {
    let text = diag_timing::render(
        &[
            Record::Coord {
                req: 1,
                shard: 0,
                send_start: 1,
                send_accepted: 2,
                collected: 9,
                end: "reply",
            },
            Record::Merge {
                req: 1,
                index: 5,
                targets: 1,
                start: 0,
                merge_start: 10,
                merge_end: 11,
                outcome: "ok",
            },
        ],
        diag_timing::Counts {
            dropped: 3,
            contended: 4,
            open: 0,
            capacity: 7,
        },
    );
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines,
        [
            "C 1 0 1 2 9 reply",
            "M 1 5 1 0 10 11 ok",
            "dropped 3",
            "contended 4",
            "open 0",
            "capacity 7"
        ]
    );
}
