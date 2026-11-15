// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The folds against the replays they stand for, on generated histories:
//! base, runs and log with versions in and out of order, ties, deletes,
//! reinserts and every payload reference. A vector names where it came from,
//! so the location a fold picks reads back as the vector the replay kept.

use std::collections::BTreeMap;
use std::path::Path;

use super::*;
use crate::convert::source072::{Base, Wal, WalFormat, WalOp, WalRecord, replay, replay_versioned};
use crate::convert::test_store::Rng;

struct History {
    base: Base,
    runs: Vec<(u64, Base)>,
    wal: Wal,
}

/// The vector of a segment row or a log record: where it came from.
fn tag(layer: u32, position: u64, id: u64) -> Vec<u32> {
    vec![layer, position as u32, id as u32]
}

fn segment(rng: &mut Rng, layer: u32, ids: u64, versioned: bool) -> Base {
    let mut chosen: Vec<u64> = (0..ids).filter(|_| rng.below(3) == 0).collect();
    // Row order is not id order.
    chosen.sort_by_key(|i| (i * 7919) % 101);
    let rows: Vec<(u64, Vec<u32>)> = chosen
        .iter()
        .enumerate()
        .map(|(r, &id)| (id, tag(layer, r as u64, id)))
        .collect();
    let versions = rows
        .iter()
        .map(|_| if versioned { rng.below(6) } else { 0 })
        .collect();
    Base {
        dim: 3,
        rows,
        versions,
    }
}

fn history(rng: &mut Rng, versioned: bool) -> History {
    let ids = 12;
    let base = segment(rng, 0, ids, versioned);
    let runs = if versioned {
        let mut seq = 0;
        (0..rng.below(3))
            .map(|i| {
                seq += 1 + rng.below(4);
                (seq, segment(rng, i as u32 + 1, ids, true))
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut records = Vec::new();
    let mut offset = 5;
    for _ in 0..rng.below(25) {
        let id = rng.below(ids);
        let version = if versioned { rng.below(8) } else { 0 };
        let op = if rng.below(3) == 0 {
            WalOp::Delete { id }
        } else {
            WalOp::Insert {
                id,
                vector: tag(u32::MAX, offset, id),
            }
        };
        let payload_ref =
            (versioned && matches!(op, WalOp::Insert { .. })).then(|| match rng.below(4) {
                0 => PayloadRef::Unchanged,
                1 => PayloadRef::Cleared,
                _ => PayloadRef::Blob(version),
            });
        records.push(WalRecord {
            offset,
            len: 40,
            op,
            version,
            payload_ref,
        });
        offset += 40;
    }
    let format = if versioned {
        WalFormat::V3
    } else {
        WalFormat::V2
    };
    History {
        base,
        runs,
        wal: Wal {
            format,
            records,
            torn_tail: None,
        },
    }
}

/// Every fact of the history, by id, each in replay order.
fn facts(h: &History) -> BTreeMap<u64, Vec<Fact>> {
    let mut ordered: Vec<([u8; 16], Fact)> = Vec::new();
    for (row, ((id, _), version)) in h.base.rows.iter().zip(&h.base.versions).enumerate() {
        ordered.push((
            key(*id, order(0, row as u64).unwrap()),
            Fact::Row {
                run: None,
                row: row as u64,
                version: *version,
            },
        ));
    }
    for (rank, (seq, run)) in h.runs.iter().enumerate() {
        for (row, ((id, _), version)) in run.rows.iter().zip(&run.versions).enumerate() {
            let at = order(rank as u32 + 1, row as u64).unwrap();
            ordered.push((
                key(*id, at),
                Fact::Row {
                    run: Some(*seq),
                    row: row as u64,
                    version: *version,
                },
            ));
        }
    }
    for (i, r) in h.wal.records.iter().enumerate() {
        let (id, f) = match &r.op {
            WalOp::Insert { id, .. } => (
                *id,
                Fact::Insert {
                    offset: r.offset,
                    version: r.version,
                    payload: r.payload_ref,
                },
            ),
            WalOp::Delete { id } => (*id, Fact::Delete { version: r.version }),
        };
        ordered.push((key(id, order(LOG_RANK, i as u64).unwrap()), f));
    }
    // As the sort hands them out: by key bytes; and through the sort's
    // encoding.
    ordered.sort_by_key(|a| a.0);
    let mut by_id: BTreeMap<u64, Vec<Fact>> = BTreeMap::new();
    for (k, f) in ordered {
        let back = decode(&encode(&f)).expect("a fact reads back");
        assert_eq!(back, f);
        by_id.entry(id_of(&k).unwrap()).or_default().push(back);
    }
    by_id
}

fn vector_at(h: &History, at: Location) -> Vec<u32> {
    match at {
        Location::Segment { run: None, row } => h.base.rows[row as usize].1.clone(),
        Location::Segment {
            run: Some(seq),
            row,
        } => h.runs.iter().find(|(s, _)| *s == seq).unwrap().1.rows[row as usize]
            .1
            .clone(),
        Location::Log { offset } => match &h
            .wal
            .records
            .iter()
            .find(|r| r.offset == offset)
            .unwrap()
            .op
        {
            WalOp::Insert { vector, .. } => vector.clone(),
            WalOp::Delete { .. } => panic!("a delete as a location"),
        },
    }
}

#[test]
fn the_versioned_fold_decides_every_id_as_the_replay_does() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut agreed, mut refused) = (0, 0);
    for case in 0..3_000 {
        let h = history(&mut rng, true);
        let old = replay_versioned(Path::new("x"), &h.base, &h.runs, &h.wal);
        let folded: BTreeMap<u64, Result<IdState, FoldError>> = facts(&h)
            .into_iter()
            .map(|(id, f)| (id, fold_versioned(f)))
            .collect();
        let Ok(old) = old else {
            assert!(
                folded.values().any(Result::is_err),
                "case {case}: the replay refused, no fold did"
            );
            refused += 1;
            continue;
        };
        assert!(
            folded.values().all(Result::is_ok),
            "case {case}: a fold refused, the replay did not"
        );
        for (id, state) in &folded {
            let state = state.unwrap();
            let live = state.live.map(|(at, v)| (vector_at(&h, at), v));
            assert_eq!(
                live.as_ref(),
                old.rows.get(id),
                "case {case} id {id}: live row"
            );
            assert_eq!(
                state.tombstone.as_ref(),
                old.tombstones.get(id),
                "case {case} id {id}: tombstone"
            );
            assert_eq!(
                state.payload.as_ref(),
                old.refs.get(id),
                "case {case} id {id}: payload reference"
            );
        }
        // No id the replay keeps is missing from the facts.
        for id in old.rows.keys().chain(old.tombstones.keys()) {
            assert!(folded.contains_key(id), "case {case}: id {id} has no facts");
        }
        agreed += 1;
    }
    assert!(
        agreed > 500 && refused > 100,
        "agreed {agreed}, refused {refused}"
    );
}

#[test]
fn the_legacy_fold_keeps_what_the_replay_keeps() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for case in 0..3_000 {
        let h = history(&mut rng, false);
        let old = replay(&h.base.rows, &h.wal);
        let folded: BTreeMap<u64, Vec<u32>> = facts(&h)
            .into_iter()
            .filter_map(|(id, f)| fold_legacy(f).unwrap().map(|at| (id, vector_at(&h, at))))
            .collect();
        assert_eq!(folded, old, "case {case}");
    }
}

#[test]
fn a_sort_key_orders_as_id_then_replay_order() {
    let mut keys = [
        (key(2, order(0, 9).unwrap()), (2, 0, 9)),
        (key(1, order(LOG_RANK, 0).unwrap()), (1, LOG_RANK, 0)),
        (key(1, order(0, 300).unwrap()), (1, 0, 300)),
        (key(1, order(2, 0).unwrap()), (1, 2, 0)),
        (key(u64::MAX, order(1, 1).unwrap()), (u64::MAX, 1, 1)),
    ];
    keys.sort_by_key(|a| a.0);
    let got: Vec<_> = keys.iter().map(|k| k.1).collect();
    assert_eq!(
        got,
        vec![
            (1, 0, 300),
            (1, 2, 0),
            (1, LOG_RANK, 0),
            (2, 0, 9),
            (u64::MAX, 1, 1)
        ]
    );
}

#[test]
fn an_order_past_its_range_is_refused_not_wrapped() {
    assert_eq!(order(LOG_RANK + 1, 0), None);
    assert_eq!(order(0, 1 << 40), None);
    assert!(order(LOG_RANK, (1 << 40) - 1).is_some());
}

#[test]
fn bytes_that_are_not_a_fact_do_not_read_as_one() {
    for junk in [
        &[][..],
        &[9u8][..],
        &[ROW, 2][..],
        &[INSERT, 0, 0][..],
        &[DELETE][..],
    ] {
        assert_eq!(decode(junk), None, "{junk:?}");
    }
    let mut row = encode(&Fact::Row {
        run: Some(3),
        row: 4,
        version: 5,
    });
    row.push(0);
    assert_eq!(decode(&row), None, "a trailing byte");
}

#[test]
fn a_sort_key_is_sixteen_bytes_exactly() {
    let k = key(7, order(0, 1).unwrap());
    assert_eq!(split_key(&k), Some((7, order(0, 1).unwrap())));
    assert_eq!(split_key(&k[..8]), None, "an id alone");
    assert_eq!(split_key(&k[..15]), None, "one byte short");
    let mut long = k.to_vec();
    long.push(0);
    assert_eq!(split_key(&long), None, "one byte more");
}

#[test]
fn the_log_rank_is_the_log_s_alone() {
    // A segment's rank is its place among the runs, the base first; it can
    // never reach the log's, however many runs; usize places are checked.
    assert_eq!(segment_order(0, 5), order(0, 5));
    assert_eq!(segment_order(3, 5), order(3, 5));
    assert_eq!(
        segment_order((LOG_RANK - 1) as usize, 0),
        order(LOG_RANK - 1, 0)
    );
    assert_eq!(
        segment_order(LOG_RANK as usize, 0),
        None,
        "a segment at the log's rank"
    );
    assert_eq!(segment_order(usize::MAX, 0), None, "a place past u32");
    assert_eq!(log_order(9), order(LOG_RANK, 9));
}

#[test]
fn versions_at_their_extremes_fold_as_the_replay_decides() {
    let seg = |version| Fact::Row {
        run: None,
        row: 0,
        version,
    };
    let ins = |version| Fact::Insert {
        offset: 5,
        version,
        payload: Some(PayloadRef::Blob(version)),
    };
    // The last version there is: a tie applies, nothing is above it.
    let s = fold_versioned([seg(u64::MAX), ins(u64::MAX)]).unwrap();
    assert_eq!(s.live, Some((Location::Log { offset: 5 }, u64::MAX)));
    let s = fold_versioned([seg(u64::MAX), ins(u64::MAX - 1)]).unwrap();
    assert_eq!(
        s.live,
        Some((Location::Segment { run: None, row: 0 }, u64::MAX)),
        "an older insert applied"
    );
    let s = fold_versioned([ins(u64::MAX), Fact::Delete { version: u64::MAX }]).unwrap();
    assert_eq!((s.live, s.tombstone), (None, Some(u64::MAX)));
    // Version zero: the floor, applied on a tie, below anything.
    let s = fold_versioned([seg(0), Fact::Delete { version: 0 }]).unwrap();
    assert_eq!((s.live, s.tombstone), (None, Some(0)));
    let s = fold_versioned([ins(1), ins(0)]).unwrap();
    assert_eq!(s.live, Some((Location::Log { offset: 5 }, 1)));
}

#[test]
fn two_rows_of_one_segment_for_an_id_are_damage_whatever_follows() {
    // The whole-file decoder refused a segment naming an id twice before
    // any replay; the folds see both copies and must refuse them the same,
    // whichever versions they carry and whatever the log does after.
    let row = |run, row, version| Fact::Row { run, row, version };
    for run in [None, Some(4)] {
        for (a, b) in [(3, 3), (3, 5), (5, 3)] {
            let twice = [row(run, 0, a), row(run, 7, b)];
            assert_eq!(
                fold_versioned(twice),
                Err(FoldError::Duplicate { run, row: 7 }),
                "{run:?} {a}/{b}"
            );
            assert_eq!(
                fold_legacy(twice),
                Err(FoldError::Duplicate { run, row: 7 }),
                "{run:?} {a}/{b} legacy"
            );
            let hidden = [row(run, 0, a), row(run, 7, b), Fact::Delete { version: 9 }];
            assert_eq!(
                fold_versioned(hidden),
                Err(FoldError::Duplicate { run, row: 7 }),
                "{run:?} deleted after"
            );
            assert_eq!(
                fold_legacy(hidden),
                Err(FoldError::Duplicate { run, row: 7 }),
                "{run:?} deleted after, legacy"
            );
        }
    }
    // One copy in the base and one in a run, or in two runs: a newer layer.
    let s = fold_versioned([row(None, 0, 3), row(Some(4), 2, 5), row(Some(6), 1, 5)]).unwrap();
    assert_eq!(
        s.live,
        Some((
            Location::Segment {
                run: Some(6),
                row: 1
            },
            5
        ))
    );
    assert_eq!(
        fold_legacy([row(None, 0, 0), row(Some(4), 2, 0)]),
        Ok(Some(Location::Segment {
            run: Some(4),
            row: 2
        }))
    );
}
