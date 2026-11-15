// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What a conversion takes from the process query cache, attributed: every
//! reservation and release on the process governor during `convert`, each
//! credit named (a segment's row-cache table, a cached row, or credit held
//! before the run), each placed in the conversion phase it was made and
//! released in. One case per child process, so the process cache and its
//! limit are the case's own.

use std::collections::BTreeMap;
use std::path::Path;

use skeg_vector::query_cache::probe::{self, Event};

use super::*;
use crate::convert::test_store::{self, Index};
use crate::convert::{create_destination, lock_reopened};
use crate::shard::shard_for;

const N: usize = 3;
const CASE: &str = "SKEG_QC_CASE";
const MAINT_MS: &str = "20";
const TEST: &str =
    "convert::copy::query_cache_floor_tests::the_conversions_query_cache_credit_attributed";

/// `(case, query-cache limit installed in the child, credit held before the run)`.
const CASES: [(&str, Option<u64>, u64); 8] = [
    ("kv-only", None, 0),
    ("empty-index", None, 0),
    ("small", None, 0),
    ("flush", None, 0),
    ("fold", None, 0),
    ("dims", None, 0),
    ("limit", Some(256 << 10), 0),
    ("occupied", Some(4 << 20), 3 << 20),
];

/// Indexes of a case: `(name, dim, rows)`, rows spread over the source's
/// shards by id.
fn indexes(case: &str) -> Vec<(&'static str, u32, u64)> {
    match case {
        "kv-only" => vec![],
        "empty-index" => vec![("docs", 8, 0)],
        "small" => vec![("docs", 8, 30)],
        "flush" => vec![("docs", 8, 15_000)],
        "fold" | "limit" | "occupied" => vec![("docs", 8, 60_000)],
        "dims" => vec![("narrow", 4, 15_000), ("wide", 64, 15_000)],
        other => panic!("no case {other}"),
    }
}

async fn source(root: &Path, case: &str) {
    let ixs = indexes(case);
    if ixs.is_empty() {
        test_store::put(root, 0, &[(b"only-a-record".to_vec(), b"v".to_vec())]).await;
        return;
    }
    let made: Vec<Index<'_>> = ixs
        .iter()
        .map(|&(name, dim, rows)| {
            let mut shards = vec![Vec::new(); N];
            for id in 0..rows {
                let row: Vec<f32> = (0..dim)
                    .map(|d| ((id * 31 + u64::from(d) * 7) % 97) as f32 / 97.0 + 0.01)
                    .collect();
                shards[shard_for(&id.to_le_bytes(), N)].push((id, row));
            }
            Index { name, dim, shards }
        })
        .collect();
    test_store::write(root, N, &made);
    // A shard's store needs a segment to open: one record on each, on the
    // shard its key routes to.
    for s in 0..N {
        let key = (0..)
            .map(|i| format!("record-{i}").into_bytes())
            .find(|k| shard_for(k, N) == s)
            .unwrap();
        test_store::put(root, s, &[(key, b"v".to_vec())]).await;
    }
}

/// One credit's life in the log.
struct Credit {
    bytes: u64,
    what: String,
    made_in: String,
    released_in: Option<String>,
}

/// What the log of one run says.
fn attribute(case: &str, events: &[Event], dest: &Path, src: &Path) -> String {
    let mut credits: BTreeMap<u64, Credit> = BTreeMap::new();
    let mut phases: Vec<String> = vec!["before-convert".to_owned()];
    let (mut live, mut live_tables, mut live_table_bytes, mut live_row_bytes) =
        (0u64, 0u64, 0u64, 0u64);
    let mut peak = (0u64, 0u64, 0u64, 0u64);
    let (mut max_tables, mut refused, mut baseline) = (0u64, 0u64, None);
    let kind = |what: &str| what.split(' ').next().unwrap_or("").to_owned();
    for e in events {
        match e {
            Event::Mark { what, used } => {
                baseline.get_or_insert(*used);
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
                if !granted {
                    refused += 1;
                    continue;
                }
                live += bytes;
                credits.insert(
                    *credit,
                    Credit {
                        bytes: *bytes,
                        what: String::new(),
                        made_in: phases.join("/"),
                        released_in: None,
                    },
                );
            }
            Event::Label { credit, what } => {
                let Some(c) = credits.get_mut(credit) else {
                    continue;
                };
                c.what.clone_from(what);
                match kind(what).as_str() {
                    "table" => {
                        live_tables += 1;
                        live_table_bytes += c.bytes;
                        max_tables = max_tables.max(live_tables);
                    }
                    "row" => live_row_bytes += c.bytes,
                    _ => {}
                }
            }
            Event::Release { credit, bytes, .. } => {
                // Credit held before the log began is the baseline's, not the run's.
                if let Some(c) = credits.get_mut(credit) {
                    live -= bytes;
                    c.released_in = Some(phases.join("/"));
                    match kind(&c.what).as_str() {
                        "table" => {
                            live_tables -= 1;
                            live_table_bytes -= c.bytes;
                        }
                        "row" => live_row_bytes -= c.bytes,
                        _ => {}
                    }
                }
            }
        }
        if live > peak.0 {
            peak = (live, live_tables, live_table_bytes, live_row_bytes);
        }
    }
    let tables: Vec<&Credit> = credits
        .values()
        .filter(|c| kind(&c.what) == "table")
        .collect();
    let rows = credits.values().filter(|c| kind(&c.what) == "row").count();
    let unlabeled = credits.values().filter(|c| c.what.is_empty()).count();
    let mut out = format!(
        "QC-CASE case={case} baseline={} attributable_peak={} live_tables_at_peak={} table_bytes_at_peak={} row_bytes_at_peak={} max_live_tables={max_tables} tables_made={} rows_cached={rows} refused={refused} unlabeled={unlabeled} live_after={live}",
        baseline.unwrap_or(0),
        peak.0,
        peak.1,
        peak.2,
        peak.3,
        tables.len(),
    );
    for t in tables {
        let side = if t.what.contains(&dest.display().to_string()) {
            "dest"
        } else if t.what.contains(&src.display().to_string()) {
            "source"
        } else {
            "other"
        };
        out.push_str(&format!(
            "\nQC-TABLE case={case} side={side} bytes={} made_in={} released_in={} {}",
            t.bytes,
            t.made_in,
            t.released_in.as_deref().unwrap_or("never"),
            t.what
        ));
    }
    out
}

/// measure-1 of the floor's query-cache term: no assertion on the term,
/// only on the run (verified) and the log (complete). Read the `QC-` lines.
#[test]
#[ignore = "measurement: --include-ignored; one child process per case"]
fn the_conversions_query_cache_credit_attributed() {
    let Some(case) = std::env::var_os(CASE).map(|c| c.to_string_lossy().into_owned()) else {
        let only = std::env::var("SKEG_QC_ONLY").ok();
        for (case, _, _) in CASES {
            if only.as_deref().is_some_and(|o| o != case) {
                continue;
            }
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args([
                    TEST,
                    "--exact",
                    "--include-ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CASE, case)
                // The store a conversion writes flushes on the maintenance
                // tick alone: ticked often, every case's write meets it.
                .env("SKEG_IDLE_MAINT_MS", MAINT_MS);
            let (code, stdout, stderr, _) =
                crate::test_child::run_within(child, crate::convert::ALONE_LIMIT);
            assert!(code == 0, "{case} in its child failed\n{stdout}\n{stderr}");
            assert!(
                super::query_cache_bound_tests::ran_one_test(&stdout),
                "{case} in its child ran not exactly one test\n{stdout}\n{stderr}"
            );
            // A child's first line shares its row with the harness's `test ... `.
            let lines: Vec<&str> = stdout
                .lines()
                .filter_map(|l| l.find("QC-").map(|at| &l[at..]))
                .collect();
            assert!(
                lines
                    .iter()
                    .any(|l| l.starts_with(&format!("QC-CASE case={case} "))),
                "{case}: no QC-CASE line\n{stdout}"
            );
            for l in lines {
                println!("{l}");
            }
        }
        return;
    };
    let &(_, limit, held) = CASES
        .iter()
        .find(|(c, _, _)| *c == case)
        .expect("a declared case");
    if let Some(limit) = limit {
        skeg_vector::install_query_cache_budget(limit)
            .expect("the child's first use of the process cache");
    }
    let process = skeg_vector::process_query_cache();
    let preexisting = (held > 0).then(|| {
        skeg_vector::QueryCacheGovernor::try_reserve(process, held).expect("the held credit fits")
    });
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let (src, dst) = (d.path().join("data"), d.path().join("converted"));
    rt.block_on(source(&src, &case));
    let locks = lock_reopened(&src).unwrap();
    let budget = Budget::new(1 << 32).unwrap();
    // What the floor charges for the process cache today, from its own counts.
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
    let (floor, _) = counts.floor().expect("a floor");
    let term = if floor.segments == 0 {
        0
    } else {
        floor.query_cache_process
    };
    let rows: Vec<String> = counts
        .rows
        .iter()
        .map(|(n, r)| format!("{n}:{r}"))
        .collect();
    drop(counts);
    let dest = create_destination(&locks, &dst).unwrap();
    probe::arm();
    probe::mark("convert start");
    let outcome = rt.block_on(convert(&locks, &dest, PrefixedKeys::Undeclared, &budget));
    probe::mark("convert end");
    drop(dest);
    drop(locks);
    probe::mark("dropped");
    let events = probe::take();
    assert!(
        matches!(outcome, Ok(Converted::Verified(_))),
        "{case}: {outcome:?}"
    );
    drop(preexisting);
    println!(
        "QC-FLOOR case={case} limit={} held_before={held} segments={} current_term={term} rows={}",
        process.stats().limit,
        floor.segments,
        rows.join(",")
    );
    println!("{}", attribute(&case, &events, &dst, &src));
    if let Some(dir) = std::env::var_os("SKEG_QC_LOG_DIR") {
        let text: String = events.iter().map(|e| format!("{e:?}\n")).collect();
        std::fs::write(Path::new(&dir).join(format!("{case}.events")), text).unwrap();
    }
}

const CONVERSION_CHILD: &str = "SKEG_QC_CONVERSION_PROCESS";

/// The process `skeg convert` runs in: its query cache installed at
/// `CONVERSION_QUERY_CACHE_BYTES`, a store whose index flushes converted and
/// verified with no credit asked of the process cache - no table, no row -
/// and the floor's query-cache term none, as the memory gates assume.
#[test]
fn a_conversion_s_process_caches_no_row_and_its_floor_charges_none() {
    const TEST_NAME: &str = "convert::copy::query_cache_floor_tests::a_conversion_s_process_caches_no_row_and_its_floor_charges_none";
    if std::env::var_os(CONVERSION_CHILD).is_none() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([TEST_NAME, "--exact", "--nocapture", "--test-threads=1"])
            .env(CONVERSION_CHILD, "1")
            .env("SKEG_IDLE_MAINT_MS", MAINT_MS);
        let (code, stdout, stderr, _) =
            crate::test_child::run_within(child, crate::convert::ALONE_LIMIT);
        assert!(code == 0, "the child failed\n{stdout}\n{stderr}");
        assert!(
            super::query_cache_bound_tests::ran_one_test(&stdout),
            "the child ran not exactly one test\n{stdout}\n{stderr}"
        );
        return;
    }
    skeg_vector::install_query_cache_budget(crate::convert::CONVERSION_QUERY_CACHE_BYTES)
        .expect("the child's first use of the process cache");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let (src, dst) = (d.path().join("data"), d.path().join("converted"));
    rt.block_on(source(&src, "flush"));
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
    let (floor, _) = counts.floor().expect("a floor");
    assert!(
        floor.segments > 0,
        "a case with no segment proves nothing of the term"
    );
    assert_eq!(floor.query_cache_process, 0, "the floor's query-cache term");
    drop(counts);
    let dest = create_destination(&locks, &dst).unwrap();
    probe::arm();
    let outcome = rt.block_on(convert(&locks, &dest, PrefixedKeys::Undeclared, &budget));
    drop((dest, locks));
    let events = probe::take();
    assert!(matches!(outcome, Ok(Converted::Verified(_))), "{outcome:?}");
    let asked: Vec<&Event> = events
        .iter()
        .filter(|e| matches!(e, Event::Reserve { .. }))
        .collect();
    assert!(
        asked.is_empty(),
        "credit asked of the process cache: {asked:?}"
    );
    let stats = skeg_vector::process_query_cache().stats();
    assert_eq!(
        (stats.used, stats.skipped_tables, stats.skipped_rows),
        (0, 0, 0),
        "{stats:?}"
    );
}
