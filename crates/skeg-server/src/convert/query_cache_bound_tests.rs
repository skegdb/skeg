// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The floor's process query-cache term against what a conversion's row
//! caches can hold: each segment's table and rows, at most
//! `row_cache_bound(rows, dim)`, summed over the indexes the verdict counts,
//! capped by the process limit read when the floor is charged.
//!
//! The cases that look at the caches flush every index before the
//! destination closes (`FLUSH_BEFORE_CLOSE`), so every row is in a segment
//! the verification reopens and reads whole: the caches are full by
//! construction, not by the maintenance tick's timing. Each such case runs
//! in a child process of its own, its process cache and limit its own.

use std::collections::BTreeMap;
use std::path::Path;

use skeg_vector::query_cache::probe::{self, Event};

use super::*;
use crate::convert::budget::floor_bytes;
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_reopened};
use crate::shard::shard_for;

const N: usize = 3;
const CHILD: &str = "SKEG_QCB_CHILD";

/// `(name, dim, rows)` of each index of a source.
type Shape = &'static [(&'static str, u32, u64)];

const TWO_WIDTHS: Shape = &[("narrow", 4, 3_000), ("wide", 64, 3_000)];

fn row(id: u64, dim: u32) -> Vec<f32> {
    (0..dim)
        .map(|d| ((id * 31 + u64::from(d) * 7) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

/// A 0.7 source of these indexes, rows spread by id, a record on each shard.
async fn source(root: &Path, shape: Shape) {
    let made: Vec<Index<'_>> = shape
        .iter()
        .map(|&(name, dim, rows)| {
            let mut shards = vec![Vec::new(); N];
            for id in 0..rows {
                shards[shard_for(&id.to_le_bytes(), N)].push((id, row(id, dim)));
            }
            Index { name, dim, shards }
        })
        .collect();
    test_store::write(root, N, &made);
    for s in 0..N {
        let key = (0..)
            .map(|i| format!("record-{i}").into_bytes())
            .find(|k| shard_for(k, N) == s)
            .unwrap();
        test_store::put(root, s, &[(key, b"v".to_vec())]).await;
    }
}

/// The bound the floor must charge for these indexes under `limit`.
fn bound(shape: Shape, limit: u64) -> u64 {
    let sum = shape
        .iter()
        .try_fold(0u64, |a, &(_, dim, rows)| {
            a.checked_add(skeg_vector::row_cache_bound(rows, dim as usize)?)
        })
        .unwrap();
    sum.min(limit)
}

/// What the floor the verdict counts charges for the process query cache:
/// the floor without its key tables, less the value caches.
fn query_cache_term(locks: &SourceLocks, rt: &tokio::runtime::Runtime) -> u64 {
    let budget = Budget::new(1 << 32).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let counts = rt
        .block_on(counted_verdict(
            locks,
            &budget,
            scratch.path(),
            PrefixedKeys::Undeclared,
        ))
        .unwrap()
        .unwrap();
    let (floor, _) = counts.floor().expect("a floor");
    floor_bytes(&floor, &[]).unwrap() - floor.shards * floor.value_cache_per_shard
}

/// Whether a child's output shows it ran exactly one test, and it passed.
pub(crate) fn ran_one_test(stdout: &str) -> bool {
    stdout
        .lines()
        .any(|l| l.starts_with("test result: ok. 1 passed; 0 failed;"))
}

/// Run this test again in a child of its own with `env`, within
/// [`ALONE_LIMIT`](crate::convert::ALONE_LIMIT), its group gone however it
/// ends, and return the child's `QCB ` lines. The child must have run
/// exactly this one test and printed a line starting `expect`.
fn in_child(test: &str, env: &[(&str, &str)], expect: &str) -> Vec<String> {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args([
        test,
        "--exact",
        "--include-ignored",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD, "1");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let (code, stdout, stderr, _) = crate::test_child::run_within(cmd, crate::convert::ALONE_LIMIT);
    assert!(code == 0, "{test} in its child failed\n{stdout}\n{stderr}");
    assert!(
        ran_one_test(&stdout),
        "{test} in its child ran not exactly one test\n{stdout}\n{stderr}"
    );
    let lines: Vec<String> = stdout
        .lines()
        .filter_map(|l| l.find("QCB ").map(|at| l[at..].to_owned()))
        .collect();
    assert!(
        lines.iter().any(|l| l.starts_with(expect)),
        "{test} in its child printed no `{expect}` line\n{stdout}"
    );
    for l in &lines {
        println!("{l}");
    }
    lines
}

/// A selector no test answers runs nothing and exits 0: the child check
/// refuses it.
#[test]
fn a_child_that_runs_no_test_is_refused() {
    let refused = std::panic::catch_unwind(|| {
        in_child(
            "convert::copy::query_cache_bound_tests::no_such_test",
            &[],
            "QCB ",
        )
    })
    .expect_err("a child that ran nothing passed");
    let msg = refused
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(
        msg.contains("ran not exactly one test") && msg.contains("0 passed"),
        "{msg}"
    );
}

/// What the log of one conversion says: the most credit its own
/// reservations held at once, and each table the verification made, by
/// index and shard, with its rows.
struct Seen {
    peak: u64,
    verify_tables: BTreeMap<(String, usize), u64>,
    rows_cached: u64,
    refused: u64,
}

fn seen(events: &[Event]) -> Seen {
    let mut credits: BTreeMap<u64, u64> = BTreeMap::new();
    let mut phases: Vec<String> = Vec::new();
    let (mut live, mut peak, mut refused, mut rows_cached) = (0u64, 0u64, 0u64, 0u64);
    let mut verify_tables = BTreeMap::new();
    for e in events {
        match e {
            Event::Mark { what, .. } => {
                if let Some(name) = what
                    .strip_prefix("phase ")
                    .and_then(|w| w.strip_suffix(" start"))
                {
                    phases.push(name.to_owned());
                } else if what.starts_with("phase ") && what.contains(" end") {
                    phases.pop();
                }
            }
            Event::Reserve {
                credit,
                bytes,
                granted,
                ..
            } => {
                if *granted {
                    credits.insert(*credit, *bytes);
                    live += bytes;
                    peak = peak.max(live);
                } else {
                    refused += 1;
                }
            }
            Event::Release { credit, .. } => {
                if let Some(bytes) = credits.remove(credit) {
                    live -= bytes;
                }
            }
            Event::Label { what, .. } => {
                if what.starts_with("row ") {
                    rows_cached += 1;
                } else if what.starts_with("table ") && phases.iter().any(|p| p == "verify") {
                    let field = |f: &str| {
                        what.split(' ')
                            .find_map(|w| w.strip_prefix(f))
                            .unwrap()
                            .to_owned()
                    };
                    let dir = field("dir=");
                    let index = dir
                        .split('/')
                        .find_map(|p| p.strip_prefix("vindex-"))
                        .unwrap()
                        .to_owned();
                    let shard: usize = dir
                        .split('/')
                        .find_map(|p| p.strip_prefix("shard-"))
                        .unwrap()
                        .parse()
                        .unwrap();
                    *verify_tables.entry((index, shard)).or_insert(0) +=
                        field("rows=").parse::<u64>().unwrap();
                }
            }
        }
    }
    Seen {
        peak,
        verify_tables,
        rows_cached,
        refused,
    }
}

/// A conversion of `src` with every index flushed before it closes, logged
/// on the process governor from its start to its destination's drop.
fn converted_logged(src: &Path, out: &Path, rt: &tokio::runtime::Runtime) -> Seen {
    let locks = lock_reopened(src).unwrap();
    let dest = create_destination(&locks, &out.join("converted")).unwrap();
    let budget = Budget::new(1 << 32).unwrap();
    FLUSH_BEFORE_CLOSE.store(true, std::sync::atomic::Ordering::Release);
    probe::arm();
    let outcome = rt.block_on(convert(&locks, &dest, PrefixedKeys::Undeclared, &budget));
    drop(dest);
    let events = probe::take();
    FLUSH_BEFORE_CLOSE.store(false, std::sync::atomic::Ordering::Release);
    assert!(matches!(outcome, Ok(Converted::Verified(_))), "{outcome:?}");
    seen(&events)
}

/// Every index of `shape` has, on each shard holding its rows, one segment
/// the verification reopened holding all of them, and every row was read
/// into a cache: the precondition every comparison below rests on.
fn every_cache_full(shape: Shape, s: &Seen) {
    for &(name, _, rows) in shape {
        let mut on = [0u64; N];
        for id in 0..rows {
            on[shard_for(&id.to_le_bytes(), N)] += 1;
        }
        for (shard, &want) in on.iter().enumerate().filter(|(_, r)| **r > 0) {
            assert_eq!(
                s.verify_tables.get(&(name.to_owned(), shard)),
                Some(&want),
                "{name} on shard {shard}: {:?}",
                s.verify_tables
            );
        }
    }
    let rows: u64 = shape.iter().map(|&(_, _, r)| r).sum();
    assert_eq!(s.rows_cached, rows, "every row read into a cache");
}

/// No index, an index declared but empty, and two indexes of different
/// widths: the term is the bound of their rows, 0 where there are none.
#[test]
fn the_floor_charges_the_row_caches_the_rows_can_fill() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let limit = skeg_vector::process_query_cache().stats().limit;
    for (case, shape) in [
        ("kv-only", &[][..]),
        ("empty-index", &[("docs", 8u32, 0u64)][..]),
        ("two-widths", TWO_WIDTHS),
    ] {
        let d = tempfile::TempDir::new().unwrap();
        let src = d.path().join("data");
        if shape.is_empty() {
            rt.block_on(test_store::put(
                &src,
                0,
                &[(b"only-a-record".to_vec(), b"v".to_vec())],
            ));
        } else {
            rt.block_on(source(&src, shape));
        }
        let locks = lock_reopened(&src).unwrap();
        assert_eq!(query_cache_term(&locks, &rt), bound(shape, limit), "{case}");
    }
}

/// Every cache of both widths full: the most the conversion's caches held
/// at once is the term the floor charged, to the byte.
#[test]
#[ignore = "measured in a child process of its own: --include-ignored --test-threads=1"]
fn the_floor_is_the_full_caches_of_every_index() {
    const TEST: &str =
        "convert::copy::query_cache_bound_tests::the_floor_is_the_full_caches_of_every_index";
    if std::env::var_os(CHILD).is_none() {
        in_child(TEST, &[], "QCB full ");
        return;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let src = d.path().join("data");
    rt.block_on(source(&src, TWO_WIDTHS));
    let term = query_cache_term(&lock_reopened(&src).unwrap(), &rt);
    let s = converted_logged(&src, d.path(), &rt);
    println!(
        "QCB full term={term} peak={} rows_cached={} tables={:?}",
        s.peak, s.rows_cached, s.verify_tables
    );
    every_cache_full(TWO_WIDTHS, &s);
    assert!(
        s.peak <= term,
        "the caches held {} past the floor's {term}",
        s.peak
    );
    assert_eq!(
        s.peak, term,
        "the floor's term is not the caches' full credit"
    );
}

/// The process limit below the rows' bound: the term is the limit, and
/// the caches stay within it.
#[test]
#[ignore = "measured in a child process of its own: --include-ignored --test-threads=1"]
fn the_floor_is_the_process_limit_when_the_rows_pass_it() {
    const TEST: &str = "convert::copy::query_cache_bound_tests::the_floor_is_the_process_limit_when_the_rows_pass_it";
    const LIMIT: u64 = 64 << 10;
    if std::env::var_os(CHILD).is_none() {
        in_child(TEST, &[], "QCB limit ");
        return;
    }
    skeg_vector::install_query_cache_budget(LIMIT)
        .expect("the child's first use of the process cache");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let src = d.path().join("data");
    rt.block_on(source(&src, TWO_WIDTHS));
    assert!(
        bound(TWO_WIDTHS, u64::MAX) > LIMIT,
        "the rows' bound must pass the limit"
    );
    let term = query_cache_term(&lock_reopened(&src).unwrap(), &rt);
    let s = converted_logged(&src, d.path(), &rt);
    println!(
        "QCB limit term={term} peak={} refused={}",
        s.peak, s.refused
    );
    assert_eq!(term, LIMIT);
    assert!(s.peak <= term, "the caches held {} past the limit", s.peak);
    assert!(
        s.refused > 0,
        "the limit refused nothing: the case does not reach it"
    );
}

/// Credit other caches already hold is not taken off the term: it may go
/// before the caches the conversion fills need it.
#[test]
#[ignore = "measured in a child process of its own: --include-ignored --test-threads=1"]
fn the_floor_does_not_count_on_credit_others_hold() {
    const TEST: &str =
        "convert::copy::query_cache_bound_tests::the_floor_does_not_count_on_credit_others_hold";
    const LIMIT: u64 = 4 << 20;
    const HELD: u64 = 3 << 20;
    const SHAPE: Shape = &[("wide", 64, 6_000)];
    if std::env::var_os(CHILD).is_none() {
        in_child(TEST, &[], "QCB occupied ");
        return;
    }
    skeg_vector::install_query_cache_budget(LIMIT)
        .expect("the child's first use of the process cache");
    let held =
        skeg_vector::QueryCacheGovernor::try_reserve(skeg_vector::process_query_cache(), HELD)
            .expect("fits");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let src = d.path().join("data");
    rt.block_on(source(&src, SHAPE));
    let want = bound(SHAPE, LIMIT);
    assert!(
        want > LIMIT - HELD && want < LIMIT,
        "the bound must sit between the free room and the limit: {want}"
    );
    let term = query_cache_term(&lock_reopened(&src).unwrap(), &rt);
    println!("QCB occupied term={term} want={want}");
    assert_eq!(term, want);
    drop(held);
}

/// A budget between the derived floor and the process limit admits a small
/// conversion the limit alone refused.
#[test]
fn a_budget_below_the_process_limit_converts_a_small_source() {
    const CAP: u64 = 48 << 20;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    assert!(
        skeg_vector::process_query_cache().stats().limit > CAP,
        "the case needs the limit above its budget"
    );
    let d = tempfile::TempDir::new().unwrap();
    let src = d.path().join("data");
    rt.block_on(source(&src, TWO_WIDTHS));
    let locks = lock_reopened(&src).unwrap();
    let dest = create_destination(&locks, &d.path().join("converted")).unwrap();
    let budget = Budget::new(CAP).unwrap();
    let outcome = rt
        .block_on(convert(&locks, &dest, PrefixedKeys::Undeclared, &budget))
        .unwrap();
    assert!(matches!(outcome, Converted::Verified(_)), "{outcome:?}");
    assert_eq!(budget.reserved(), 0);
}

/// Routed copies, and a current index's versions and tombstones (0.8-pre
/// `M-ab`): the rows the destination's segments hold are at most what the
/// verdict counts, and the caches stay within the term.
#[test]
#[ignore = "measured in a child process of its own: --include-ignored --test-threads=1"]
fn copies_versions_and_tombstones_stay_within_the_counted_rows() {
    const TEST: &str = "convert::copy::query_cache_bound_tests::copies_versions_and_tombstones_stay_within_the_counted_rows";
    let Some(case) = std::env::var_os(CHILD).and(std::env::var("SKEG_QCB_CASE").ok()) else {
        for case in ["routed", "current"] {
            in_child(TEST, &[("SKEG_QCB_CASE", case)], &format!("QCB {case} "));
        }
        return;
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let src = if case == "routed" {
        let src = d.path().join("data");
        super::classify_tests::routed_rows(&src, 2_000, false);
        src
    } else {
        let tgz = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/store-0.8pre-mixed.tgz");
        assert!(
            std::process::Command::new("tar")
                .arg("-xzf")
                .arg(tgz)
                .arg("-C")
                .arg(d.path())
                .status()
                .unwrap()
                .success()
        );
        d.path().join("M-ab").join("data")
    };
    let locks = lock_reopened(&src).unwrap();
    let budget = Budget::new(1 << 32).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let counts = rt
        .block_on(counted_verdict(
            &locks,
            &budget,
            scratch.path(),
            PrefixedKeys::Undeclared,
        ))
        .unwrap()
        .unwrap();
    let counted: BTreeMap<String, u64> = counts.rows.iter().map(|(n, r)| (n.clone(), *r)).collect();
    drop((counts, locks));
    let term = query_cache_term(&lock_reopened(&src).unwrap(), &rt);
    let s = converted_logged(&src, d.path(), &rt);
    let mut held: BTreeMap<String, u64> = BTreeMap::new();
    for ((index, _), rows) in &s.verify_tables {
        *held.entry(index.clone()).or_insert(0) += rows;
    }
    println!(
        "QCB {case} term={term} peak={} counted={counted:?} held={held:?}",
        s.peak
    );
    assert!(
        !held.is_empty(),
        "{case}: no segment reopened, nothing compared"
    );
    for (index, rows) in &held {
        let scoped = counted
            .iter()
            .find(|(n, _)| n.ends_with(index.as_str()))
            .map(|(_, r)| *r);
        assert!(
            scoped.is_some_and(|c| *rows <= c),
            "{case}: {index} holds {rows} rows, the verdict counted {scoped:?}"
        );
    }
    assert!(
        s.peak <= term,
        "{case}: the caches held {} past the floor's {term}",
        s.peak
    );
}
