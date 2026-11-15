// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The conversion's integral memory gates. Ignored in the ordinary suite;
//! each runs alone with `--include-ignored`.
//!
//! The conversion's memory, measured outside the ledger: each case runs alone
//! in a child process, where the allocator's process-wide count is the
//! conversion's own, every thread included. The oracle is the heap the whole
//! run held at once against the budget it was given.
//!
//! The budget is the engine's floor for the fixture plus a margin for the
//! destination's own resident index (its delta up to a flush, graph and
//! tier) and the run's windows, so a run that holds a file, a shard or the
//! source whole cannot stay under it.

use std::path::Path;

use super::budget::{Floor, KeyTable, floor_bytes};
use super::copy::PrefixedKeys;
use super::test_store;
use crate::counting_allocator::{process_live_bytes, process_peak_bytes, process_reset_peak};

const CHILD: &str = "SKEG_TEST_CONVERSION_MEMORY";
const MIB: u64 = 1 << 20;
/// What a run may hold beyond the engine's floor when its index is small.
const MARGIN: u64 = 4 * MIB;
/// The same, for a fixture whose index takes a flush of rows: the
/// destination's delta and its staging, graph and tier, and the windows.
const INDEX_MARGIN: u64 = 24 * MIB;

#[derive(Debug)]
struct Measured {
    outcome: String,
    /// The most the process held at once during the run, above what it held
    /// before.
    heap_peak: u64,
    cap: u64,
}

/// Run `test` alone in a child process, with `env`: whether it exited
/// well, and what it printed.
fn run_child(test: &str, env: &[(&str, String)]) -> (bool, String, String) {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args([
        &format!("convert::memory_tests::{test}"),
        "--exact",
        "--include-ignored",
        "--nocapture",
        "--test-threads=1",
    ]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let output = cmd.output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The parent's verdict on a child's run: it exited well and printed
/// exactly one measure, whole - an outcome, the heap's peak and the cap,
/// each once and nothing else - or no measure is taken from it.
fn judge(succeeded: bool, stdout: &str) -> Result<Measured, String> {
    if !succeeded {
        return Err("the child failed".to_owned());
    }
    // Every line that names the marker is an attempt at a measure, one cut
    // short included.
    let mut lines = Vec::new();
    for l in stdout.lines().filter(|l| l.contains("CONVERSION-MEMORY")) {
        lines.push(
            l.split_once("CONVERSION-MEMORY ")
                .map(|(_, m)| m)
                .ok_or_else(|| format!("a measure cut short: {l:?}"))?,
        );
    }
    let line = match lines.as_slice() {
        [one] => *one,
        [] => return Err("no measure".to_owned()),
        many => return Err(format!("{} measures", many.len())),
    };
    let mut fields = std::collections::BTreeMap::new();
    for f in line.split(' ') {
        let (k, v) = f
            .split_once('=')
            .ok_or_else(|| format!("a field not understood: {f:?} in {line}"))?;
        if !matches!(k, "outcome" | "heap_peak" | "cap") {
            return Err(format!("a field not asked for: {k} in {line}"));
        }
        if fields.insert(k, v).is_some() {
            return Err(format!("{k} twice in {line}"));
        }
    }
    let get = |k: &str| {
        fields
            .get(k)
            .copied()
            .ok_or_else(|| format!("no {k} in {line}"))
    };
    let number = |k: &str| {
        get(k)?
            .parse::<u64>()
            .map_err(|_| format!("{k} is not a measure in {line}"))
    };
    let outcome = get("outcome")?;
    if !outcome_reads(outcome) {
        return Err(format!("an outcome not understood: {outcome:?} in {line}"));
    }
    Ok(Measured {
        outcome: outcome.to_owned(),
        heap_peak: number("heap_peak")?,
        cap: number("cap")?,
    })
}

/// An outcome as [`measure`] prints it: `verified`, `incomplete:` and a
/// count, or `failed:` or `resources:` and their reason.
fn outcome_reads(outcome: &str) -> bool {
    if outcome == "verified" {
        return true;
    }
    if let Some(n) = outcome.strip_prefix("incomplete:") {
        return !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    }
    ["failed:", "resources:"]
        .iter()
        .any(|p| outcome.strip_prefix(p).is_some_and(|why| !why.is_empty()))
}

/// Run `test` alone in a child process and read what it measured.
fn in_child(test: &str) -> Measured {
    let (succeeded, stdout, stderr) = run_child(test, &[(CHILD, "1".to_owned())]);
    judge(succeeded, &stdout).unwrap_or_else(|why| panic!("{test}: {why}\n{stdout}\n{stderr}"))
}

const JUDGE_CHILD: &str = "SKEG_TEST_MEMORY_JUDGE_CHILD";

/// The verdict on a child's output, one way of not being one whole measure
/// at a time.
#[test]
fn the_judge_takes_exactly_one_whole_measure_from_a_child_that_exited_well() {
    let good = "CONVERSION-MEMORY outcome=verified heap_peak=1 cap=2\n";
    let m = judge(true, good).unwrap();
    assert_eq!((m.outcome.as_str(), m.heap_peak, m.cap), ("verified", 1, 2));
    for outcome in [
        "incomplete:3",
        "failed:the_log_is_damaged",
        "resources:memory_budget:_a_charge",
    ] {
        let m = judge(
            true,
            &format!("CONVERSION-MEMORY outcome={outcome} heap_peak=1 cap=2\n"),
        )
        .unwrap();
        assert_eq!(m.outcome, outcome);
    }
    for (what, succeeded, out) in [
        ("a failed child", false, good.to_owned()),
        ("no output", true, String::new()),
        ("no measure", true, "test ... ok\n".to_owned()),
        (
            "a second, contradicting measure",
            true,
            format!("{good}CONVERSION-MEMORY outcome=failed heap_peak=999 cap=2\n"),
        ),
        ("the same measure twice", true, format!("{good}{good}")),
        (
            "a measure cut short",
            true,
            "CONVERSION-MEMORY outcome=verified heap_peak=1\n".to_owned(),
        ),
        (
            "a peak that is not a number",
            true,
            "CONVERSION-MEMORY outcome=verified heap_peak=-1 cap=2\n".to_owned(),
        ),
        (
            "a field twice",
            true,
            "CONVERSION-MEMORY outcome=verified heap_peak=1 heap_peak=0 cap=2\n".to_owned(),
        ),
        (
            "a field not asked for",
            true,
            "CONVERSION-MEMORY outcome=verified heap_peak=1 cap=2 extra=3\n".to_owned(),
        ),
        (
            "an empty outcome",
            true,
            "CONVERSION-MEMORY outcome= heap_peak=1 cap=2\n".to_owned(),
        ),
        (
            "a second marker cut short",
            true,
            format!("{good}CONVERSION-MEMORY\n"),
        ),
        (
            "a second marker cut short, mid-line",
            true,
            format!("{good}xCONVERSION-MEMORYoutcome=failed\n"),
        ),
        (
            "an outcome no run prints",
            true,
            "CONVERSION-MEMORY outcome=ok heap_peak=1 cap=2\n".to_owned(),
        ),
        (
            "a count that is not one",
            true,
            "CONVERSION-MEMORY outcome=incomplete:x heap_peak=1 cap=2\n".to_owned(),
        ),
        (
            "a refusal with no reason",
            true,
            "CONVERSION-MEMORY outcome=resources: heap_peak=1 cap=2\n".to_owned(),
        ),
    ] {
        assert!(
            judge(succeeded, &out).is_err(),
            "{what} was taken as a measure"
        );
    }
}

/// Real children: one prints a good measure and then fails, one prints a
/// good measure and then a contradicting one and exits well. Neither is a
/// measure.
#[test]
fn a_child_that_fails_or_contradicts_itself_after_a_good_measure_is_no_measure() {
    let test = "a_child_that_fails_or_contradicts_itself_after_a_good_measure_is_no_measure";
    match std::env::var(JUDGE_CHILD).as_deref() {
        Ok("fails") => {
            println!("CONVERSION-MEMORY outcome=verified heap_peak=1 cap=2");
            std::process::exit(7);
        }
        Ok("contradicts") => {
            println!("CONVERSION-MEMORY outcome=verified heap_peak=1 cap=2");
            println!("CONVERSION-MEMORY outcome=failed heap_peak=999 cap=2");
            return;
        }
        _ => {}
    }
    let (succeeded, stdout, _) = run_child(test, &[(JUDGE_CHILD, "fails".to_owned())]);
    assert!(!succeeded, "the failing child exited well");
    assert_eq!(judge(succeeded, &stdout).unwrap_err(), "the child failed");
    let (succeeded, stdout, _) = run_child(test, &[(JUDGE_CHILD, "contradicts".to_owned())]);
    assert!(succeeded, "the contradicting child failed");
    assert_eq!(judge(succeeded, &stdout).unwrap_err(), "2 measures");
}

/// In the child: the source is built first, then only the run is measured.
fn measure(cap: u64, build: impl FnOnce(&Path)) {
    // The process `skeg convert` runs in, as the floor above assumes.
    skeg_vector::install_query_cache_budget(super::CONVERSION_QUERY_CACHE_BYTES)
        .expect("the child's first use of the process cache");
    assert_ne!(
        skeg_vector::install_entry_cache(false),
        Err(true),
        "the child's first index is not yet made"
    );
    crate::shard::install_promise_step(super::CONVERSION_PROMISE_STEP);
    // The sorts' ceilings at the small size, the budget unchanged: every
    // sort that holds more than that goes the disk's way.
    if std::env::var_os("SKEG_TEST_SMALL_SORTS").is_some() {
        super::classify::SMALL_SORTS.store(true, std::sync::atomic::Ordering::Release);
    }
    let src = tempfile::TempDir::new().unwrap();
    build(src.path());
    let out = tempfile::TempDir::new().unwrap();
    let before = process_live_bytes();
    let spilled = super::spill::RUNS_SPILLED.load(std::sync::atomic::Ordering::Relaxed);
    process_reset_peak();
    let started = std::time::Instant::now();
    let report = super::run_with(
        src.path(),
        &out.path().join("converted"),
        PrefixedKeys::Undeclared,
        cap,
    );
    let heap_peak = u64::try_from(process_peak_bytes() - before)
        .expect("a peak below what was held before is not a measure");
    // What the run left: runs its sorts spilled, scratch beside the
    // destination, heap still live past what was before it.
    let left: Vec<_> = std::fs::read_dir(out.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|n| n != "converted")
        .collect();
    println!(
        "CONVERSION-LEFT runs_spilled={} scratch_left={left:?} live_after={}",
        super::spill::RUNS_SPILLED.load(std::sync::atomic::Ordering::Relaxed) - spilled,
        i128::from(process_live_bytes() as i64) - i128::from(before as i64),
    );
    {
        use super::source_kv::{SOURCE_BYTES_READ, SOURCE_OPENS, SOURCE_PARTITIONS_MOST};
        use std::sync::atomic::Ordering::Relaxed;
        println!(
            "CONVERSION-SOURCE opens={} recovery_bytes_read={} partitions_most={} seconds={:.1}",
            SOURCE_OPENS.load(Relaxed),
            SOURCE_BYTES_READ.load(Relaxed),
            SOURCE_PARTITIONS_MOST.load(Relaxed),
            started.elapsed().as_secs_f64(),
        );
    }
    let outcome = match &report.outcome {
        super::Outcome::Verified(_) => "verified".to_owned(),
        super::Outcome::Incomplete(why) => format!("incomplete:{}", why.total),
        super::Outcome::Failed => format!("failed:{}", report.stopped.1.replace(' ', "_")),
        super::Outcome::OutOfBudget(r) => format!("resources:{}", r.to_string().replace(' ', "_")),
    };
    println!("CONVERSION-MEMORY outcome={outcome} heap_peak={heap_peak} cap={cap}");
}

/// The engine's floor for a store with these indexes and these records, as
/// the converter computes it: one key table per shard.
fn floor(n_shards: u64, rows: &[u64], keys: &[Vec<u8>]) -> u64 {
    let flush = crate::shard::CONVERSION_FLUSH_ROWS as u64;
    let mut tables = vec![KeyTable::default(); n_shards as usize];
    for k in keys {
        let t = &mut tables[crate::shard::shard_for(k, n_shards as usize)];
        t.keys += 1;
        t.key_bytes += k.len() as u64;
    }
    floor_bytes(
        &Floor {
            shards: n_shards,
            value_cache_per_shard: 0,
            segments: rows.iter().map(|r| 2 * n_shards + r / flush).sum(),
            // No row cache in the conversion's process: `measure` installs
            // `CONVERSION_QUERY_CACHE_BYTES`, as `skeg convert` does.
            query_cache_process: super::CONVERSION_QUERY_CACHE_BYTES,
        },
        &tables,
    )
    .unwrap()
}

/// Records written each on the shard its key routes to, one log open per
/// shard.
fn put_routed(root: &Path, n_shards: usize, records: Vec<(Vec<u8>, Vec<u8>)>) {
    let mut by_shard = vec![Vec::new(); n_shards];
    for r in records {
        by_shard[crate::shard::shard_for(&r.0, n_shards)].push(r);
    }
    let rt = tokio::runtime::Runtime::new().unwrap();
    for (s, records) in by_shard.iter().enumerate() {
        rt.block_on(test_store::put(root, s, records));
    }
}

/// `rows` rows of `dim` over `n_shards`, each on the shard its id routes to.
fn index_rows(n_shards: usize, rows: u64, dim: u32) -> Vec<Vec<(u64, Vec<f32>)>> {
    let mut shards = vec![Vec::new(); n_shards];
    for id in 0..rows {
        let s = crate::shard::shard_for(&id.to_le_bytes(), n_shards);
        shards[s].push((
            id,
            (0..dim)
                .map(|k| ((id * 31 + u64::from(k)) % 97) as f32 / 97.0 + 0.01)
                .collect(),
        ));
    }
    shards
}

fn one_index(root: &Path, n_shards: usize, rows: u64, dim: u32) {
    test_store::write(
        root,
        n_shards,
        &[test_store::Index {
            name: "docs",
            dim,
            shards: index_rows(n_shards, rows, dim),
        }],
    );
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(test_store::ensure_logs(root, n_shards));
}

/// Oversize: a vectors file several times what the budget leaves past
/// the floor. Read in windows it fits; read whole it cannot.
#[test]
#[ignore = "integral memory gate, measured alone in a child process; run serially: cargo test -p skeg-server --lib convert::memory_tests -- --include-ignored --test-threads=1"]
fn a_vectors_file_larger_than_the_budget_leaves_is_converted_within_it() {
    const ROWS: u64 = 16_384;
    if std::env::var(CHILD).is_ok() {
        measure(floor(1, &[ROWS], &[]) + INDEX_MARGIN, |root| {
            one_index(root, 1, ROWS, 256)
        });
        return;
    }
    let m = in_child("a_vectors_file_larger_than_the_budget_leaves_is_converted_within_it");
    assert_eq!(m.outcome, "verified", "{m:?}");
    assert!(
        m.heap_peak <= m.cap,
        "the run held {} B at once under a budget of {} B",
        m.heap_peak,
        m.cap
    );
}

/// Oversize record: one value larger than all the budget leaves is
/// refused by name before it is read, never read and then found too big.
#[test]
#[ignore = "integral memory gate, measured alone in a child process; run serially: cargo test -p skeg-server --lib convert::memory_tests -- --include-ignored --test-threads=1"]
fn a_record_larger_than_the_budget_leaves_is_refused_before_it_is_read() {
    if std::env::var(CHILD).is_ok() {
        measure(floor(1, &[16], &[b"big".to_vec()]) + MARGIN, |root| {
            one_index(root, 1, 16, 16);
            let big = vec![7u8; (2 * MARGIN) as usize];
            tokio::runtime::Runtime::new()
                .unwrap()
                .block_on(test_store::put(root, 0, &[(b"big".to_vec(), big)]));
        });
        return;
    }
    let m = in_child("a_record_larger_than_the_budget_leaves_is_refused_before_it_is_read");
    assert!(m.outcome.starts_with("resources:"), "{m:?}");
    assert!(
        m.heap_peak <= m.cap,
        "the run held {} B at once under a budget of {} B",
        m.heap_peak,
        m.cap
    );
}

/// Scale: the same small records, ten and a hundred times as many: past
/// the engine's floor, which holds the destination's key index and grows with
/// it, what the run holds does not grow with the source.
#[test]
#[ignore = "integral memory gate, measured alone in a child process; run serially: cargo test -p skeg-server --lib convert::memory_tests -- --include-ignored --test-threads=1"]
fn ten_and_a_hundred_times_the_source_fit_the_same_budget() {
    if let Ok(scale) = std::env::var("SKEG_TEST_CONVERSION_SCALE") {
        let scale: u64 = scale.parse().unwrap();
        let keys = scale_keys(scale);
        measure(scale_floor(&keys) + MARGIN, |root| {
            one_index(root, 2, 16, 16);
            put_routed(
                root,
                2,
                keys.into_iter()
                    .enumerate()
                    .map(|(i, k)| (k, vec![(i % 251) as u8; 64]))
                    .collect(),
            );
        });
        return;
    }
    for scale in [1u64, 10, 100] {
        let (succeeded, stdout, stderr) = run_child(
            "ten_and_a_hundred_times_the_source_fit_the_same_budget",
            &[("SKEG_TEST_CONVERSION_SCALE", scale.to_string())],
        );
        let Measured {
            outcome,
            heap_peak,
            cap,
        } = judge(succeeded, &stdout)
            .unwrap_or_else(|why| panic!("scale {scale}: {why}\n{stdout}\n{stderr}"));
        assert_eq!(outcome, "verified", "scale {scale}: {stdout}");
        assert!(
            heap_peak <= cap,
            "scale {scale}: the run held {heap_peak} B at once under a budget of {cap} B"
        );
    }
}

/// The scale gate's source keys: nine bytes, short enough that no
/// declaration decides them.
fn scale_keys(scale: u64) -> Vec<Vec<u8>> {
    (0..2_000 * scale)
        .map(|i| format!("k{i:08}").into_bytes())
        .collect()
}

/// The scale gate's floor: the destination's key index holds each key
/// under the anonymous owner, sixteen zero bytes before it, on the shard
/// that longer key routes to.
fn scale_floor(keys: &[Vec<u8>]) -> u64 {
    let stored: Vec<Vec<u8>> = keys.iter().map(|k| [&[0u8; 16][..], k].concat()).collect();
    floor(2, &[16], &stored)
}

#[test]
fn the_scale_gate_s_floor_holds_the_destination_s_keys() {
    for scale in [1u64, 10, 100] {
        let keys = scale_keys(scale);
        let mut tables = vec![KeyTable::default(); 2];
        for k in &keys {
            let mut stored = vec![0u8; 16];
            stored.extend_from_slice(k);
            assert_eq!(stored.len(), 25);
            let t = &mut tables[crate::shard::shard_for(&stored, 2)];
            t.keys += 1;
            t.key_bytes += 25;
        }
        assert_eq!(
            tables.iter().map(|t| t.key_bytes).sum::<u64>(),
            25 * 2_000 * scale
        );
        let flush = crate::shard::CONVERSION_FLUSH_ROWS as u64;
        let expected = floor_bytes(
            &Floor {
                shards: 2,
                value_cache_per_shard: 0,
                segments: 4 + 16 / flush,
                query_cache_process: super::CONVERSION_QUERY_CACHE_BYTES,
            },
            &tables,
        )
        .unwrap();
        assert_eq!(scale_floor(&keys), expected, "scale {scale}");
        println!(
            "SCALE-FLOOR scale={scale} destination={expected} source_keys={}",
            floor(2, &[16], &keys)
        );
    }
}

/// Two shards together: one budget for both, not one each.
#[test]
#[ignore = "integral memory gate, measured alone in a child process; run serially: cargo test -p skeg-server --lib convert::memory_tests -- --include-ignored --test-threads=1"]
fn two_shards_converted_together_stay_under_one_budget() {
    const ROWS: u64 = 16_384;
    if std::env::var(CHILD).is_ok() {
        measure(floor(2, &[ROWS], &[]) + INDEX_MARGIN, |root| {
            one_index(root, 2, ROWS, 256)
        });
        return;
    }
    let m = in_child("two_shards_converted_together_stay_under_one_budget");
    assert_eq!(m.outcome, "verified", "{m:?}");
    assert!(
        m.heap_peak <= m.cap,
        "the run held {} B at once under a budget of {} B",
        m.heap_peak,
        m.cap
    );
}

/// What the payload fixture may hold beyond the engine's floor: its sorts
/// at their ceiling and the records in flight beside them.
const PAYLOAD_MARGIN: u64 = 18 * MIB;

/// Rows with payloads, which A and B have none of: 16 rows, each with a
/// payload of 160 KiB under its 0.7 key, so the KV records' sort, the
/// payloads read with their rows and the records read back are all on the
/// heap the gate measures.
#[test]
#[ignore = "integral memory gate, measured alone in a child process; run serially: cargo test -p skeg-server --lib convert::memory_tests -- --include-ignored --test-threads=1"]
fn rows_with_payloads_are_converted_within_the_budget() {
    const ROWS: u64 = 16;
    if std::env::var(CHILD).is_ok() {
        let keys: Vec<Vec<u8>> = (0..ROWS)
            .map(|id| test_store::payload_key("docs", id))
            .collect();
        measure(floor(1, &[ROWS], &keys) + PAYLOAD_MARGIN, |root| {
            one_index(root, 1, ROWS, 16);
            let payloads: Vec<(Vec<u8>, Vec<u8>)> = keys
                .iter()
                .map(|k| (k.clone(), vec![7u8; 160 << 10]))
                .collect();
            tokio::runtime::Runtime::new()
                .unwrap()
                .block_on(test_store::put(root, 0, &payloads));
        });
        return;
    }
    let m = in_child("rows_with_payloads_are_converted_within_the_budget");
    assert_eq!(m.outcome, "verified", "{m:?}");
    assert!(
        m.heap_peak <= m.cap,
        "the run held {} B at once under a budget of {} B",
        m.heap_peak,
        m.cap
    );
}

/// Rows of the scale fixture's index on each of its `n_shards` source shards.
fn rows_per_shard(n_shards: usize, rows: u64) -> Vec<usize> {
    let mut on = vec![0; n_shards];
    for id in 0..rows {
        on[crate::shard::shard_for(&id.to_le_bytes(), n_shards)] += 1;
    }
    on
}

/// The writer's pipeline for one source shard's index, full: its channel and
/// its writes in flight.
const PIPELINE_FULL: usize = 2 * super::writer::IN_FLIGHT;

/// Rows of the index each source shard needs to reach the pipeline's bound
/// and stay at it for a while: two full pipelines. With one, the rows run out
/// before the producer is a whole pipeline ahead.
const SHARD_ROWS_AT_BOUND: usize = 2 * PIPELINE_FULL;

/// The judge's 1x scale: the fewest thousands of rows that give every source
/// shard [`SHARD_ROWS_AT_BOUND`] rows of the index, so both scales run its
/// pipeline at its bound (observed by the judge) and what grows between them
/// grows with the rows.
fn scale_rows() -> u64 {
    (1..)
        .map(|k| k * 1_000)
        .find(|&rows| rows_per_shard(8, rows).into_iter().min().unwrap() >= SHARD_ROWS_AT_BOUND)
        .unwrap()
}

#[test]
fn the_scale_fixture_fills_the_writers_pipeline_on_every_shard() {
    let rows = scale_rows();
    let on = rows_per_shard(8, rows);
    println!("SCALE-FIXTURE rows={rows} per_shard={on:?} at_bound={SHARD_ROWS_AT_BOUND}");
    assert!(
        on.iter().all(|&n| n >= SHARD_ROWS_AT_BOUND),
        "{rows} rows: {on:?} per shard, {SHARD_ROWS_AT_BOUND} wanted"
    );
    let fewer = rows_per_shard(8, rows - 1_000);
    assert!(
        fewer.iter().any(|&n| n < SHARD_ROWS_AT_BOUND),
        "{} rows already reach it on every shard: {fewer:?}",
        rows - 1_000
    );
}
/// Records besides the rows, the same at every scale.
const SCALE_RECORDS: u64 = 1_000;
const SCALE_CHILD: &str = "SKEG_TEST_CONVERSION_ROWS";
/// Set in the child: the writer keeps a copy of every row (the judge's own
/// counterexample).
const RETAIN_CHILD: &str = "SKEG_TEST_RETAIN_COPY";
/// The phases a streamed run traces, each once: the judge compares these at
/// both scales and nothing else. A slice that removes a phase removes it here.
const SCALE_PHASES: [&str; 11] = [
    "lock",
    "digest-first",
    "convert",
    "read-source",
    "write",
    "write-kv",
    "write-indexes",
    "write-vectors-streamed",
    "verify",
    "digest-second",
    "publish",
];
/// Written to stderr by the child before the measured run: the phases
/// before it are the first run's.
const SCALE_MEASURED: &str = "conversion-scale-measured-run";
/// Set in the reference's own child: the rows the engine builds.
const REFERENCE_CHILD: &str = "SKEG_TEST_REFERENCE_ROWS";

/// One measure of the scale fixture: the run's line, and each phase's.
#[derive(Debug)]
struct Scaled {
    run: std::collections::BTreeMap<String, i64>,
    /// `{side}_w{k}` -> each shard's WAL at that checkpoint, `shard:bytes:ops;...`.
    maps: std::collections::BTreeMap<String, String>,
    /// Phase name -> (`heap_peak`, `heap_start`).
    phases: std::collections::BTreeMap<String, (i64, i64)>,
}

/// The reference: the destination the conversion builds, built by the
/// engine itself - the same eight shards opened as a conversion opens them,
/// the same records first (the reached 0.7 payload keys among them), then the
/// index, then its rows with their payloads, as many in flight at once -
/// from data of its own, no buffer of the converter's. Measured from its
/// first write to its drain; what it holds once its records are written and
/// once its index exists, the destination alive at both - the points the
/// conversion's nested write phases start at.
fn engine_build(rows: u64) -> EngineBuilt {
    let out = tempfile::TempDir::new().unwrap();
    let built = engine_build_at(&out.path().join("built"), rows, None);
    drop(out);
    built
}

/// [`engine_build`] into `to`, which outlives it.
fn engine_build_at(to: &Path, rows: u64, hold_after: Option<u64>) -> EngineBuilt {
    use bytes::Bytes;
    use futures_util::{StreamExt, TryStreamExt, stream};
    use skeg_core::keyspace::stored;
    const N: usize = 8;
    const DIM: u32 = 8;
    let rt = tokio::runtime::Runtime::new().unwrap();
    std::fs::create_dir_all(to).unwrap();
    // Marked as a conversion's destination is: opened the way it is opened.
    std::fs::write(to.join(crate::conversion_marker::CONVERTING), b"").unwrap();
    let budget = super::budget::Budget::new(1 << 32).unwrap();
    let (mut after_records, mut after_index) = (0, 0);
    let mut held = None;
    let before = process_live_bytes();
    process_reset_peak();
    // Made inside the watch, one at a time as they are written: a record the
    // destination keeps is counted when it is made.
    let records = (0..rows)
        .step_by(2)
        .filter_map(|id| {
            let key = test_store::payload_key("docs", id);
            (crate::shard::shard_for(&key, N) == crate::shard::shard_for(&id.to_le_bytes(), N))
                .then(|| (stored(0, &key), vec![id as u8; 64]))
        })
        .chain((0..SCALE_RECORDS).map(|i| {
            (
                stored(0, format!("record-{i:08}").as_bytes()),
                vec![i as u8; 32],
            )
        }));
    rt.block_on(async {
        let s =
            crate::shard::ShardSet::open_for_conversion(to, N, false, budget.governor()).unwrap();
        let (s, budget) = (&s, &budget);
        // Read where the run reads its phases: the writes returned and their
        // tasks reaped.
        stream::iter(records)
            .map(|(k, v)| async move {
                let credit = budget
                    .charge_size(
                        "a record in flight",
                        crate::shard::kv_write_bytes(k.len(), v.len()),
                    )
                    .unwrap();
                s.set_converted(Bytes::from(k), Bytes::from(v), credit.into_reservation())
                    .await
            })
            .buffer_unordered(super::copy::WRITES_IN_FLIGHT)
            .try_collect::<Vec<()>>()
            .await
            .unwrap();
        super::trace::drained(budget).await;
        after_records = process_live_bytes() - before;
        s.vindex_create_scoped(
            "docs",
            DIM,
            super::copy::DEFAULT_KIND,
            super::copy::DISK_BACKEND,
        )
        .await
        .unwrap();
        super::trace::drained(budget).await;
        after_index = process_live_bytes() - before;
        // Held after `hold_after` rows, measured at the fixpoint by a thread
        // of its own: this one drives the writes.
        let watcher = hold_after.map(|k| {
            crate::shard::hold::arm_after("docs", usize::try_from(k).unwrap());
            let budget = std::sync::Arc::clone(budget);
            std::thread::spawn(move || {
                write_fixpoint(
                    &|| crate::shard::hold::waiting("docs") == super::copy::WRITES_IN_FLIGHT,
                    before,
                    Some(&budget),
                )
            })
        });
        // In the conversion's order: each source shard's rows in turn, as
        // the writer replays them, so the same rows are written by any
        // point.
        stream::iter((0..SOURCE_SHARDS).flat_map(move |shard| {
            (0..rows).filter(move |id| {
                crate::shard::shard_for(&id.to_le_bytes(), SOURCE_SHARDS) == shard
            })
        }))
        .map(|id| async move {
            let vector: Vec<f32> = (0..DIM)
                .map(|k| ((id * 31 + u64::from(k)) % 97) as f32 / 97.0 + 0.01)
                .collect();
            let payload = (id % 2 == 0).then(|| Bytes::from(vec![id as u8; 64]));
            let credit = budget
                .charge_size(
                    "a row in flight",
                    crate::shard::row_write_bytes(
                        "docs",
                        DIM as usize,
                        payload.as_ref().map(Bytes::len),
                    ),
                )
                .unwrap();
            s.vset_converted(
                "docs",
                id,
                vector,
                0,
                None,
                payload,
                credit.into_reservation(),
            )
            .await
        })
        .buffer_unordered(super::copy::WRITES_IN_FLIGHT)
        .try_collect::<Vec<()>>()
        .await
        .unwrap();
        held = watcher.map(|w| w.join().unwrap());
        s.shutdown().await.unwrap();
    });
    let built = EngineBuilt {
        held,
        peak: process_peak_bytes() - before,
        after: process_live_bytes() - before,
        after_records,
        after_index,
    };
    // The fixtures outlive the measure: nothing of them is freed inside it.
    drop((budget, rt));
    built
}

/// The engine-built destination at `to`, closed, reopened as the
/// conversion's verify reopens it: `open_destination` read-only, its own
/// budget. Bytes from the live heap at entry: the open's peak, what the open
/// set holds (resident), the peak and the live heap once it is closed,
/// dropped and its reservations settled; the credit held while open and the
/// budget's own peak.
fn engine_reopen(to: &Path) -> Reopened {
    const N: usize = 8;
    let rt = tokio::runtime::Runtime::new().unwrap();
    let budget = super::budget::Budget::new(1 << 32).unwrap();
    // Traced by site when `SKEG_SITE_TRACE=reopen`: a diagnosis, as a
    // conversion phase's trace is.
    let traced = std::env::var("SKEG_SITE_TRACE").is_ok_and(|v| v == "reopen");
    let entry = process_live_bytes();
    process_reset_peak();
    if traced {
        crate::counting_allocator::site_trace::open();
    }
    let (open_peak, resident, credit) = rt.block_on(async {
        let (set, charge) = super::copy::open_destination(to, N, true, &budget)
            .await
            .unwrap();
        let open = (
            process_peak_bytes() - entry,
            process_live_bytes() - entry,
            budget.reserved(),
        );
        set.shutdown().await.unwrap();
        drop((set, charge));
        super::trace::drained(&budget).await;
        open
    });
    if traced {
        crate::counting_allocator::site_trace::close("reopen");
    }
    let reopened = Reopened {
        entry,
        open_peak,
        resident,
        peak: process_peak_bytes() - entry,
        after: process_live_bytes() - entry,
        credit,
        budget_peak: budget.peak(),
    };
    drop((budget, rt));
    reopened
}

/// What the process holds with every shard's index reopen stopped at one
/// checkpoint: the live heap above `entry`, the budget's reservation when
/// there is a budget to read, and each shard's WAL (bytes, operations), read
/// once exactly the expected shards are there and before any goes on.
#[derive(Debug, Clone)]
struct AtPoint {
    point: skeg_vector::failpoint::ReopenCheckpoint,
    live: isize,
    reserved: Option<u64>,
    wal: std::collections::BTreeMap<usize, (usize, usize)>,
}

/// The shard a reopened index lives in: the `shard-<k>` component of its
/// directory.
fn shard_of(dir: &Path) -> Option<usize> {
    dir.components()
        .find_map(|c| c.as_os_str().to_str()?.strip_prefix("shard-")?.parse().ok())
}

/// Holds the read-only index reopens at each checkpoint in turn until every
/// expected shard is there, once, measures, lets them on. Set before the
/// reopen starts. A duplicate, a shard not expected or one missing past the
/// deadline is a failure, never a measure. Dropped, it cancels: every held
/// reopen goes on and the coordinator is joined.
struct Checkpoints {
    gate: std::sync::Arc<(parking_lot::Mutex<Gate>, parking_lot::Condvar)>,
    coordinator: Option<std::thread::JoinHandle<Result<Vec<AtPoint>, String>>>,
}

#[derive(Default)]
struct Gate {
    arrived: Vec<skeg_vector::failpoint::AtCheckpoint>,
    released: Vec<skeg_vector::failpoint::ReopenCheckpoint>,
    cancelled: bool,
}

impl Checkpoints {
    fn hold(
        shards: std::collections::BTreeSet<usize>,
        entry: isize,
        budget: Option<std::sync::Arc<super::budget::Budget>>,
        wait: std::time::Duration,
    ) -> Self {
        use skeg_vector::failpoint::ReopenCheckpoint::{WalDecoded, WalReplayed};
        let gate = std::sync::Arc::new((
            parking_lot::Mutex::new(Gate::default()),
            parking_lot::Condvar::new(),
        ));
        let seen = gate.clone();
        skeg_vector::failpoint::observe(move |at| {
            if !at.read_only {
                return;
            }
            let (m, cv) = &*seen;
            let mut g = m.lock();
            g.arrived.push(at.clone());
            cv.notify_all();
            while !g.cancelled && !g.released.contains(&at.point) {
                cv.wait(&mut g);
            }
        });
        let coord = gate.clone();
        let n = shards.len();
        let coordinator = std::thread::spawn(move || {
            let (m, cv) = &*coord;
            let mut out = Vec::new();
            let mut g = m.lock();
            let result = (|| {
                for point in [WalDecoded, WalReplayed] {
                    let deadline = std::time::Instant::now() + wait;
                    let here = |g: &Gate| g.arrived.iter().filter(|a| a.point == point).count();
                    while here(&g) < n && !g.cancelled {
                        if cv.wait_until(&mut g, deadline).timed_out() {
                            return Err(format!("{} of {n} reopens at {point:?}", here(&g)));
                        }
                    }
                    if g.cancelled {
                        return Err("cancelled".to_owned());
                    }
                    // None past this point, and exactly the expected shards
                    // here: a duplicate does not stand in for a missing one.
                    if g.arrived.len() != out.len() * n + n {
                        return Err(format!(
                            "{} arrivals measuring {point:?}: a reopen was not held",
                            g.arrived.len()
                        ));
                    }
                    let mut wal = std::collections::BTreeMap::new();
                    for a in g.arrived.iter().filter(|a| a.point == point) {
                        let shard = shard_of(&a.dir).ok_or_else(|| {
                            format!("a reopen outside any shard: {}", a.dir.display())
                        })?;
                        if !shards.contains(&shard) {
                            return Err(format!(
                                "shard-{shard} reopened at {point:?}, not expected"
                            ));
                        }
                        if wal.insert(shard, (a.wal_bytes, a.wal_ops)).is_some() {
                            return Err(format!("shard-{shard} twice at {point:?}"));
                        }
                    }
                    // Every reopen waits here: nothing of theirs moves while read.
                    let live = process_live_bytes() - entry;
                    let reserved = budget.as_ref().map(|b| b.reserved());
                    out.push(AtPoint {
                        point,
                        live,
                        reserved,
                        wal,
                    });
                    g.released.push(point);
                    cv.notify_all();
                }
                Ok(())
            })();
            // Whatever ended the wait, nothing stays held by it.
            g.released.extend([WalDecoded, WalReplayed]);
            cv.notify_all();
            drop(g);
            drop(budget);
            result.map(|()| out)
        });
        Self {
            gate,
            coordinator: Some(coordinator),
        }
    }

    /// The measures, once the reopens are done; and no arrival beyond them.
    fn join(mut self) -> Result<Vec<AtPoint>, String> {
        let r = self.coordinator.take().unwrap().join().unwrap()?;
        let arrivals = self.gate.0.lock().arrived.len();
        let n = r[0].wal.len();
        if arrivals != 2 * n {
            return Err(format!(
                "{arrivals} checkpoint arrivals, {} expected",
                2 * n
            ));
        }
        Ok(r)
    }
}

impl Drop for Checkpoints {
    fn drop(&mut self) {
        skeg_vector::failpoint::unobserve();
        {
            let (m, cv) = &*self.gate;
            m.lock().cancelled = true;
            cv.notify_all();
        }
        // Outside the lock: the coordinator takes it to end.
        if let Some(c) = self.coordinator.take() {
            let _ = c.join();
        }
    }
}

/// Set in the checkpoint gate test's child.
const GATE_CHILD: &str = "SKEG_TEST_CHECKPOINT_GATE";

/// The checkpoint gate on synthetic arrivals: the expected shards once each
/// give a measure; a duplicate standing in for a missing shard, or one not
/// expected, gives none; dropped before or part way, every held arrival goes
/// on and the coordinator and its budget are gone.
#[test]
fn the_checkpoint_gate_takes_each_expected_shard_once_and_drops_clean() {
    use skeg_vector::failpoint::{AtCheckpoint, ReopenCheckpoint, checkpoint};
    // The observer is the process's: in a child, no other test's reopen
    // reaches it.
    if std::env::var_os(GATE_CHILD).is_none() {
        let (ok, out, err) = run_child(
            "the_checkpoint_gate_takes_each_expected_shard_once_and_drops_clean",
            &[(GATE_CHILD, "1".to_owned())],
        );
        assert!(ok, "{out}\n{err}");
        return;
    }
    let at = |shard: usize, point: ReopenCheckpoint| AtCheckpoint {
        point,
        dir: std::path::PathBuf::from(format!("/d/shard-{shard}/vindex-docs")),
        read_only: true,
        wal_bytes: 100 + shard,
        wal_ops: shard,
    };
    let arrive = |shards: Vec<usize>| {
        std::thread::spawn(move || {
            for point in [ReopenCheckpoint::WalDecoded, ReopenCheckpoint::WalReplayed] {
                for &s in &shards {
                    let a = at(s, point);
                    std::thread::spawn(move || checkpoint(a)).join().unwrap();
                }
            }
        })
    };
    let expected: std::collections::BTreeSet<usize> = [0, 1].into();
    let wait = std::time::Duration::from_secs(2);
    // Held at once: each arrival on a thread of its own, both points.
    let together = |shards: Vec<usize>| {
        shards
            .into_iter()
            .map(|s| {
                std::thread::spawn(move || {
                    checkpoint(at(s, ReopenCheckpoint::WalDecoded));
                    checkpoint(at(s, ReopenCheckpoint::WalReplayed));
                })
            })
            .collect::<Vec<_>>()
    };
    let budget = super::budget::Budget::new(1 << 20).unwrap();
    let held = Checkpoints::hold(
        expected.clone(),
        process_live_bytes(),
        Some(budget.clone()),
        wait,
    );
    for t in together(vec![0, 1]) {
        t.join().unwrap();
    }
    let got = held.join().unwrap();
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].wal, [(0, (100, 0)), (1, (101, 1))].into());
    let held = Checkpoints::hold(expected.clone(), process_live_bytes(), None, wait);
    let threads = together(vec![0, 0]);
    let err = held.join().unwrap_err();
    for t in threads {
        t.join().unwrap();
    }
    assert!(err.contains("shard-0 twice"), "{err}");
    let held = Checkpoints::hold(expected.clone(), process_live_bytes(), None, wait);
    let threads = together(vec![0, 7]);
    let err = held.join().unwrap_err();
    for t in threads {
        t.join().unwrap();
    }
    assert!(
        err.contains("shard-7") && err.contains("not expected"),
        "{err}"
    );
    // Dropped before any arrival: back at once, nothing left holding the budget.
    let started = std::time::Instant::now();
    drop(Checkpoints::hold(
        expected.clone(),
        process_live_bytes(),
        Some(budget.clone()),
        std::time::Duration::from_secs(60),
    ));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "the drop waited for the coordinator's deadline"
    );
    assert_eq!(
        std::sync::Arc::strong_count(&budget),
        1,
        "the coordinator kept the budget"
    );
    // Dropped part way: the one held arrival goes on.
    let held = Checkpoints::hold(
        expected,
        process_live_bytes(),
        Some(budget.clone()),
        std::time::Duration::from_secs(60),
    );
    let one = arrive(vec![0]);
    std::thread::sleep(std::time::Duration::from_millis(100));
    let started = std::time::Instant::now();
    drop(held);
    one.join().unwrap();
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "a held arrival or the coordinator outlived the drop"
    );
    assert_eq!(
        std::sync::Arc::strong_count(&budget),
        1,
        "the coordinator kept the budget"
    );
}

/// The engine-built destination at `to` reopened as verify reopens it, its
/// `n` index reopens held at each checkpoint and measured there.
fn engine_reopen_checkpointed(to: &Path, n: usize) -> Result<Vec<AtPoint>, String> {
    const N: usize = 8;
    let rt = tokio::runtime::Runtime::new().unwrap();
    let budget = super::budget::Budget::new(1 << 32).unwrap();
    let entry = process_live_bytes();
    let held = Checkpoints::hold(
        (0..n).collect(),
        entry,
        Some(budget.clone()),
        std::time::Duration::from_secs(60),
    );
    rt.block_on(async {
        let (set, charge) = super::copy::open_destination(to, N, true, &budget)
            .await
            .unwrap();
        set.shutdown().await.unwrap();
        drop((set, charge));
        super::trace::drained(&budget).await;
    });
    let r = held.join();
    drop((budget, rt));
    r
}

/// One side's checkpoint measures: numbers on the scale line's fields, the
/// WALs per shard on a line of their own.
fn print_checkpoints(side: &str, at: &[AtPoint]) {
    for (i, a) in at.iter().enumerate() {
        let wal_bytes: usize = a.wal.values().map(|w| w.0).sum();
        println!(
            "CHECKPOINT side={side} w={} live={} wal_bytes={wal_bytes}",
            i + 1,
            a.live
        );
        let map: Vec<String> = a
            .wal
            .iter()
            .map(|(s, (b, o))| format!("{s}:{b}:{o}"))
            .collect();
        println!(
            "CHECKPOINT-MAP side={side} w={} map={}",
            i + 1,
            map.join(";")
        );
        eprintln!(
            "CHECKPOINT-WAL side={side} point={:?} {:?} reserved={:?}",
            a.point, a.wal, a.reserved
        );
    }
}

/// Set in the checkpoint test's child.
const CHECKPOINT_CHILD: &str = "SKEG_TEST_REOPEN_CHECKPOINTS";

/// The reopen's checkpoints are states, not moments: the engine-built
/// destination of a small fixture, reopened in two processes of their own,
/// holds the same at each checkpoint within the judge's slack, every index
/// reopen there at once.
#[test]
fn a_reopen_held_at_its_checkpoints_holds_the_same_twice() {
    const SLACK: isize = 64 << 10;
    if let Ok(rows) = std::env::var(CHECKPOINT_CHILD) {
        let first = tempfile::TempDir::new().unwrap();
        let _ = engine_build_at(&first.path().join("built"), 64, None);
        let _ = engine_reopen(&first.path().join("built"));
        let out = tempfile::TempDir::new().unwrap();
        let to = out.path().join("built");
        let _ = engine_build_at(&to, rows.parse().unwrap(), None);
        let at = engine_reopen_checkpointed(&to, 8).unwrap();
        for a in at {
            println!(
                "REOPEN-CHECKPOINT point={:?} live={} reserved={} wal={:?}",
                a.point,
                a.live,
                a.reserved.unwrap(),
                a.wal
            );
        }
        return;
    }
    let child = || {
        let (ok, out, err) = run_child(
            "a_reopen_held_at_its_checkpoints_holds_the_same_twice",
            &[(CHECKPOINT_CHILD, "2000".to_owned())],
        );
        assert!(ok, "{out}\n{err}");
        let lines: Vec<String> = out
            .lines()
            .filter_map(|l| {
                l.split_once("REOPEN-CHECKPOINT ")
                    .map(|(_, m)| m.to_owned())
            })
            .collect();
        assert_eq!(lines.len(), 2, "{out}");
        println!("{lines:?}");
        lines
    };
    let field = |l: &str, k: &str| -> String {
        l.split(' ')
            .find_map(|f| f.strip_prefix(&format!("{k}=")))
            .unwrap()
            .to_owned()
    };
    let (a, b) = (child(), child());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(field(x, "point"), field(y, "point"));
        assert_eq!(
            x.split_once(" wal=").unwrap().1,
            y.split_once(" wal=").unwrap().1,
            "the reopens read other WALs"
        );
        let (lx, ly): (isize, isize) = (
            field(x, "live").parse().unwrap(),
            field(y, "live").parse().unwrap(),
        );
        assert!(
            (lx - ly).abs() <= SLACK,
            "the same state held {lx} and {ly} B: {x} | {y}"
        );
        assert_eq!(field(x, "reserved"), field(y, "reserved"));
    }
}

struct Reopened {
    entry: isize,
    open_peak: isize,
    resident: isize,
    peak: isize,
    after: isize,
    credit: u64,
    budget_peak: u64,
}

struct EngineBuilt {
    /// At the write checkpoint, when the build was held there.
    held: Option<Result<WriteAt, String>>,
    peak: isize,
    after: isize,
    after_records: isize,
    after_index: isize,
}

/// The source fixture's shards: its rows routed by id over this many.
const SOURCE_SHARDS: usize = 8;

/// The write checkpoint: the rows of the first half of the source's shards.
fn write_checkpoint_rows(rows: u64) -> u64 {
    (0..rows)
        .filter(|id| crate::shard::shard_for(&id.to_le_bytes(), SOURCE_SHARDS) < SOURCE_SHARDS / 2)
        .count() as u64
}

/// What the process holds with the converted row writes held after the
/// checkpoint's rows: live above `entry`, the budget's reservation where
/// there is one, the writes let through.
#[derive(Debug, Clone)]
struct WriteAt {
    live: isize,
    reserved: Option<u64>,
    passed: usize,
}

/// Wait for `fixpoint` (every owner at its bound, writes held), check it
/// stays, measure, release the hold - on every path.
fn write_fixpoint(
    fixpoint: &dyn Fn() -> bool,
    entry: isize,
    budget: Option<&super::budget::Budget>,
) -> Result<WriteAt, String> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(300);
    let r = (|| {
        while !fixpoint() {
            if std::time::Instant::now() > deadline {
                return Err("the held writes never reached their fixpoint".to_owned());
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // Held, nothing moves: the state stays while it is read.
        std::thread::sleep(std::time::Duration::from_millis(200));
        if !fixpoint() {
            return Err("the held state moved".to_owned());
        }
        Ok(WriteAt {
            live: process_live_bytes() - entry,
            reserved: budget.map(super::budget::Budget::reserved),
            passed: crate::shard::hold::passed("docs"),
        })
    })();
    crate::shard::hold::release("docs");
    r
}

/// In the reference's own child: a first build outside the measure (what a
/// first use sets up for the life of the process), then the measured one.
fn measure_reference(rows: u64) {
    let _ = engine_build(64);
    {
        let first = tempfile::TempDir::new().unwrap();
        let _ = engine_build_at(&first.path().join("built"), 64, None);
        let _ = engine_reopen(&first.path().join("built"));
    }
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("built");
    let b = engine_build_at(&to, rows, None);
    // Measured apart from the build: the build's set is closed and its
    // runtime gone before the reopen's entry is read.
    eprintln!("reference-reopen-measured");
    let r = engine_reopen(&to);
    // Again, held at the checkpoints: the states verify is compared at.
    let at = engine_reopen_checkpointed(&to, 8)
        .unwrap_or_else(|e| panic!("the reference's checkpoints: {e}"));
    print_checkpoints("ref", &at);
    // A third build, held at the write checkpoint.
    let k = write_checkpoint_rows(rows);
    let held_out = tempfile::TempDir::new().unwrap();
    let w = engine_build_at(&held_out.path().join("built"), rows, Some(k))
        .held
        .unwrap()
        .unwrap_or_else(|e| panic!("the reference's write checkpoint: {e}"));
    println!(
        "WRITE-CHECKPOINT side=ref live={} passed={} k={k}",
        w.live, w.passed
    );
    eprintln!("WRITE-CHECKPOINT-RESERVED side=ref {:?}", w.reserved);
    drop(held_out);
    println!(
        "REFERENCE-SCALE rows={rows} ref_peak={} ref_after={} ref_records={} ref_index={} reopen_entry={} reopen_open_peak={} reopen_resident={} reopen_peak={} reopen_after={} reopen_credit={} reopen_budget_peak={}",
        b.peak,
        b.after,
        b.after_records,
        b.after_index,
        r.entry,
        r.open_peak,
        r.resident,
        r.peak,
        r.after,
        r.credit,
        r.budget_peak
    );
    drop(out);
}

/// In the child: eight shards, one index of width 8, a 64-byte payload on
/// every other row and the same records at every scale; only the rows
/// change. The whole run, streamed, with the small sorts, to its drain;
/// then the published destination alone, opened read-only as a store serves
/// it: what holding it costs at this
/// scale, apart from the conversion's temporaries.
fn measure_scale(rows: u64) {
    const N: usize = 8;
    super::classify::SMALL_SORTS.store(true, std::sync::atomic::Ordering::Release);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let build = |root: &Path, rows: u64| {
        one_index(root, N, rows, 8);
        let mut by_shard: Vec<Vec<(Vec<u8>, Vec<u8>)>> = vec![Vec::new(); N];
        for id in (0..rows).step_by(2) {
            by_shard[crate::shard::shard_for(&id.to_le_bytes(), N)]
                .push((test_store::payload_key("docs", id), vec![id as u8; 64]));
        }
        for i in 0..SCALE_RECORDS {
            let k = format!("record-{i:08}").into_bytes();
            by_shard[crate::shard::shard_for(&k, N)].push((k, vec![i as u8; 32]));
        }
        for (s, records) in by_shard.iter().enumerate() {
            rt.block_on(test_store::put(root, s, records));
        }
    };
    // A first run outside the measure: whatever a first use sets up for the
    // life of the process.
    {
        let (src, out) = (
            tempfile::TempDir::new().unwrap(),
            tempfile::TempDir::new().unwrap(),
        );
        build(src.path(), 64);
        let report = super::run_with(
            src.path(),
            &out.path().join("converted"),
            PrefixedKeys::Undeclared,
            1 << 32,
        );
        assert!(
            matches!(report.outcome, super::Outcome::Verified(_)),
            "the first run: {:?}",
            report.stopped
        );
    }
    // The engine's process-wide WAL committer keeps its batch buffer at the
    // largest batch it has seen, up to one batch: a cost of the process,
    // which a 64-row first run does not reach. Brought to that bound and
    // drained here, kept attached until the measure is over.
    let warm = tempfile::TempDir::new().unwrap();
    let committer = rt
        .block_on(skeg_core::failpoint::batch_buffer::fill_to_bound(
            warm.path(),
        ))
        .unwrap_or_else(|e| panic!("the committer's warm-up: {e}"));
    super::unrecorded_everywhere(|| measured_scale(&rt, &build, rows));
    drop(committer);
}

/// [`measure_scale`]'s measured part, the test-only record of source events
/// off on every thread: it is not the run's memory.
fn measured_scale(rt: &tokio::runtime::Runtime, build: &dyn Fn(&Path, u64), rows: u64) {
    use crate::counting_allocator::{process_live_bytes, process_peak_bytes, process_reset_peak};
    const N: usize = 8;
    let src = tempfile::TempDir::new().unwrap();
    build(src.path(), rows);
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    eprintln!("{SCALE_MEASURED}");
    let retain = std::env::var_os(RETAIN_CHILD).is_some();
    super::writer::RETAIN_COPY.store(retain, std::sync::atomic::Ordering::Relaxed);
    let before = process_live_bytes();
    process_reset_peak();
    // Verify's reopen, the run's only read-only index reopens, held at the
    // checkpoints the reference is held at.
    let held = Checkpoints::hold(
        (0..N).collect(),
        before,
        None,
        std::time::Duration::from_secs(120),
    );
    // The writes held after the checkpoint's rows: at the fixpoint, the
    // writer of the next source shard has every owner at its bound.
    let k = write_checkpoint_rows(rows);
    for c in &super::writer::PIPELINE_SEEN {
        c.store(0, std::sync::atomic::Ordering::Release);
    }
    crate::shard::hold::arm_after("docs", usize::try_from(k).unwrap());
    let write_watch = std::thread::spawn(move || {
        use std::sync::atomic::Ordering::Acquire;
        let full = super::writer::IN_FLIGHT as u64;
        let fixpoint = move || {
            let [begun, done, taken] = &super::writer::PIPELINE_SEEN;
            let (begun, done, taken) =
                (begun.load(Acquire), done.load(Acquire), taken.load(Acquire));
            crate::shard::hold::waiting("docs") as u64 == full
                && taken == k + full
                && done - taken == full
                && begun - done == 1
        };
        write_fixpoint(&fixpoint, before, None)
    });
    let report = super::run_with(src.path(), &to, PrefixedKeys::Undeclared, 1 << 32);
    let w = write_watch
        .join()
        .unwrap()
        .unwrap_or_else(|e| panic!("the run's write checkpoint: {e}"));
    println!(
        "WRITE-CHECKPOINT side=conv live={} passed={} k={k}",
        w.live, w.passed
    );
    let heap_peak = process_peak_bytes() - before;
    let at = held
        .join()
        .unwrap_or_else(|e| panic!("verify's checkpoints: {e}"));
    print_checkpoints("conv", &at);
    let verified = matches!(report.outcome, super::Outcome::Verified(_));
    drop(report);
    super::writer::RETAIN_COPY.store(false, std::sync::atomic::Ordering::Relaxed);
    super::writer::RETAINED.lock().clear();
    super::writer::RETAINED.lock().shrink_to_fit();
    let heap_after = process_live_bytes() - before;
    // The source's shards, each opened as the writer opens one for its index
    // rows (one at a time): the most one of them holds once open.
    let src_kv = rt.block_on(async {
        let locks = super::lock_reopened(src.path()).unwrap();
        let budget = super::budget::Budget::new(1 << 32).unwrap();
        let mut most = 0;
        let mut at_checkpoint = 0;
        for shard in 0..N {
            let before = process_live_bytes();
            let kv = super::source_kv::SourceKv::open(&locks, shard, &budget)
                .await
                .unwrap();
            let held = process_live_bytes() - before;
            most = most.max(held);
            // The source shard whose writer the write checkpoint holds.
            if shard == SOURCE_SHARDS / 2 {
                at_checkpoint = held;
            }
            drop(kv);
        }
        (most, at_checkpoint)
    });
    let (src_kv, src_kv_held) = src_kv;
    // Declared with no auth and no quotas, as an operator activates it.
    let none = crate::conversion_marker::Security {
        auth: crate::conversion_marker::Declared::None,
        quotas: crate::conversion_marker::Declared::None,
    };
    super::declare(&to, &none).unwrap();
    let before = process_live_bytes();
    process_reset_peak();
    let s = crate::shard::ShardSet::open_mode(&to, N, true, skeg_vector::QuantKind::Int8).unwrap();
    let dest_held = process_live_bytes() - before;
    rt.block_on(s.shutdown()).unwrap();
    drop(s);
    let dest_peak = process_peak_bytes() - before;
    println!(
        "CONVERSION-SCALE rows={rows} verified={verified} heap_peak={heap_peak} heap_after={heap_after} dest_held={dest_held} dest_peak={dest_peak} src_kv={src_kv} src_kv_held={src_kv_held}"
    );
}

fn scaled(rows: u64, retain: bool) -> Scaled {
    let mut env = vec![
        (SCALE_CHILD, rows.to_string()),
        ("SKEG_CONVERT_TRACE", "1".to_owned()),
    ];
    if retain {
        env.push((RETAIN_CHILD, "1".to_owned()));
    }
    let (succeeded, stdout, stderr) = run_child("only_the_destination_grows_with_the_rows", &env);
    assert!(
        succeeded,
        "{rows} rows: the child failed\n{stdout}\n{stderr}"
    );
    let fields = |l: &str| -> std::collections::BTreeMap<String, String> {
        l.split(' ')
            .filter_map(|f| f.split_once('='))
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    };
    let lines: Vec<&str> = stdout
        .lines()
        .filter_map(|l| l.split_once("CONVERSION-SCALE ").map(|(_, m)| m))
        .collect();
    assert_eq!(lines.len(), 1, "{rows} rows: {stdout}");
    let mut run: std::collections::BTreeMap<String, i64> = fields(lines[0])
        .into_iter()
        .filter(|(k, _)| k != "verified")
        .map(|(k, v)| (k, v.parse().unwrap()))
        .collect();
    assert!(
        lines[0].contains(" verified=true "),
        "{rows} rows: {}",
        lines[0]
    );
    // The reference in a process of its own: what the conversion's run left
    // in its allocator is not the reference's.
    let (built, ref_out, ref_err) = run_child(
        "only_the_destination_grows_with_the_rows",
        &[(REFERENCE_CHILD, rows.to_string())],
    );
    assert!(
        built,
        "{rows} rows: the reference's child failed\n{ref_out}\n{ref_err}"
    );
    let refs: Vec<&str> = ref_out
        .lines()
        .filter_map(|l| l.split_once("REFERENCE-SCALE ").map(|(_, m)| m))
        .collect();
    assert_eq!(refs.len(), 1, "{rows} rows: {ref_out}");
    run.extend(
        fields(refs[0])
            .into_iter()
            .filter(|(k, _)| k != "rows")
            .map(|(k, v)| (k, v.parse().unwrap())),
    );
    // Each side's checkpoints: `{side}_w{k}_live`, `{side}_w{k}_wal_bytes`.
    for out in [&stdout, &ref_out] {
        for l in out
            .lines()
            .filter_map(|l| l.split_once("CHECKPOINT ").map(|(_, m)| m))
        {
            let f = fields(l);
            // WRITE-CHECKPOINT has no `w`: read below.
            if !f.contains_key("w") {
                continue;
            }
            for k in ["live", "wal_bytes"] {
                run.insert(
                    format!("{}_w{}_{k}", f["side"], f["w"]),
                    f[k].parse().unwrap(),
                );
            }
        }
    }
    let mut phases = std::collections::BTreeMap::new();
    let measured = stderr
        .split_once(SCALE_MEASURED)
        .unwrap_or_else(|| panic!("{rows} rows: no measured run\n{stderr}"))
        .1;
    for l in measured
        .lines()
        .filter_map(|l| l.strip_prefix("convert-phase "))
    {
        let f = fields(l);
        if f["name"] == "write-vectors-streamed" {
            run.insert(
                "pipeline_full_min".to_owned(),
                f["pipeline_full_min"].parse().unwrap(),
            );
        }
        let at = (
            f["heap_peak"].parse().unwrap(),
            f["heap_start"].parse().unwrap(),
        );
        assert!(
            phases.insert(f["name"].clone(), at).is_none(),
            "{rows} rows: phase {} twice",
            f["name"]
        );
    }
    let mut maps = std::collections::BTreeMap::new();
    for out in [&stdout, &ref_out] {
        for l in out
            .lines()
            .filter_map(|l| l.split_once("CHECKPOINT-MAP ").map(|(_, m)| m))
        {
            let f = fields(l);
            maps.insert(format!("{}_w{}", f["side"], f["w"]), f["map"].clone());
        }
        for l in out
            .lines()
            .filter_map(|l| l.split_once("WRITE-CHECKPOINT ").map(|(_, m)| m))
        {
            let f = fields(l);
            for k in ["live", "passed", "k"] {
                run.insert(format!("{}_write_{k}", f["side"]), f[k].parse().unwrap());
            }
        }
    }
    let m = Scaled { run, maps, phases };
    eprintln!("CONVERSION-SCALE {rows} {m:?}");
    m
}

/// The scale judge on a run at one and at ten times the rows: what grows past
/// the reference - the destination the engine builds of the same content,
/// measured the same way, in a process of its own - is the conversion's.
/// Nothing held after the drain; no heap carried from one phase into the
/// next, but for the destination itself already alive when a write phase
/// nested in its open begins - as much as the reference's destination holds
/// at the same point (records written; index made), named by phase; no
/// write or read phase's own peak growing past the build's growth. Verify is
/// judged at its reopen's checkpoints instead: what the run holds with every
/// index reopen held there grows no more than what the reference's identical
/// reopen holds at the same checkpoints. That is a claim about those states,
/// not about the run's free peak: the free peaks of verify, of the whole
/// conversion and of the run, the reopen's, the pipeline's occupancy and
/// `dest_peak` are reported, not judged - they depend on overlaps no run
/// controls (the writer's pipeline bound has its own fixture).
fn judged(one: &Scaled, ten: &Scaled) -> Vec<String> {
    const SLACK: i64 = 64 << 10;
    let grew = |k: &str| ten.run[k] - one.run[k];
    let (reference, dest_peak) = (grew("ref_peak"), grew("dest_peak"));
    // Compared states only: anything else is a failure, not a measure.
    let mut wrong: Vec<String> = [one, ten].into_iter().flat_map(comparable).collect();
    if !wrong.is_empty() {
        return wrong;
    }
    // Write at its checkpoint: what the run holds with the next source
    // shard's writer at its bound, against the reference's destination held
    // with the same rows; the open source shard's own growth named, measured
    // alone.
    let (conv, refd, kv) = (
        grew("conv_write_live"),
        grew("ref_write_live"),
        grew("src_kv_held"),
    );
    eprintln!(
        "WRITE-CHECKPOINT: the run grew {conv} B, the reference {refd} B, the open source shard {kv} B"
    );
    if conv - kv > refd + SLACK {
        wrong.push(format!("write at its checkpoint: {conv} B more held at ten times ({kv} of it the open source shard; the reference: {refd})"));
    }
    for m in [one, ten] {
        if m.run["heap_after"] > SLACK {
            wrong.push(format!("held after the drain: {:?}", m.run));
        }
    }
    // Reported: the bound itself is `a_held_pipeline_fills_to_its_bound_and_drains`'s.
    for m in [one, ten] {
        eprintln!(
            "PIPELINE {} rows: at most {} rows at once, {PIPELINE_FULL} when full",
            m.run["rows"], m.run["pipeline_full_min"]
        );
    }
    // Verify at its checkpoints, against the reference's identical reopen.
    for w in [1, 2] {
        let key = |side: &str| format!("{side}_w{w}_live");
        let (conv, refd) = (grew(&key("conv")), grew(&key("ref")));
        eprintln!(
            "CHECKPOINT w{w}: verify grew {conv} B, the reference's reopen {refd} B; WAL bytes grew {} / {}",
            grew(&format!("conv_w{w}_wal_bytes")),
            grew(&format!("ref_w{w}_wal_bytes"))
        );
        if conv > refd + SLACK {
            wrong.push(format!("verify at checkpoint {w}: {conv} B more held at ten times (the reference's reopen: {refd})"));
        }
    }
    let expected: std::collections::BTreeSet<&str> = SCALE_PHASES.into_iter().collect();
    for m in [one, ten] {
        let traced: std::collections::BTreeSet<&str> =
            m.phases.keys().map(String::as_str).collect();
        assert_eq!(
            traced, expected,
            "the phases traced at {} rows are not the expected ones",
            m.run["rows"]
        );
    }
    let start = |m: &Scaled| m.phases["convert"].1;
    // The destination alive as a nested write phase begins: owned by the
    // destination open in `write`, at the reference's same point.
    let destination_alive = |name: &str| match name {
        "write-indexes" => grew("ref_records"),
        "write-vectors-streamed" => grew("ref_index"),
        _ => 0,
    };
    for name in SCALE_PHASES {
        let ((peak, at), (peak10, at10)) = (&one.phases[name], &ten.phases[name]);
        // Carried: what was live as the phase began, past the conversion's
        // start. The destination is opened inside a phase (write, verify),
        // never held from one top-level phase into the next.
        let carried = (at10 - start(ten)) - (at - start(one));
        let admitted = destination_alive(name);
        if carried > admitted + SLACK {
            wrong.push(format!("{name}: {carried} B more carried into it at ten times (destination alive: {admitted})"));
        }
        if matches!(
            name,
            "verify" | "convert" | "write" | "write-vectors-streamed"
        ) {
            eprintln!(
                "FREE-PEAK {name}: {} B higher at ten times (reported; build reference {reference}, dest_peak {dest_peak})",
                peak10 - peak
            );
        } else if peak10 - peak > reference + SLACK {
            wrong.push(format!("{name}: its own peak {} B higher at ten times (reference {reference}, dest_peak {dest_peak})", peak10 - peak));
        }
    }
    // Reported, not admitted: a write phase's excess over the reference beside
    // what one open source shard grew by.
    for name in ["write", "write-vectors-streamed"] {
        let excess = (ten.phases[name].0 - one.phases[name].0) - reference;
        eprintln!(
            "SOURCE-ALIVE {name}: excess {excess} B, one open source shard grew {} B",
            grew("src_kv")
        );
    }
    // Reported, not admitted: verify's own peak beside what reopening the
    // engine-built destination the way verify does grew by.
    eprintln!(
        "REOPEN verify: grew {} B; reference reopen open_peak grew {} B, resident {} B, after {} B, credit {} B",
        ten.phases["verify"].0 - one.phases["verify"].0,
        grew("reopen_open_peak"),
        grew("reopen_resident"),
        grew("reopen_after"),
        grew("reopen_credit")
    );
    eprintln!(
        "FREE-PEAK run: {} B higher at ten times (reported; build reference {reference}, dest_peak {dest_peak})",
        grew("heap_peak")
    );
    wrong
}

/// Whether one scale's two sides were measured in comparable states: at each
/// verify checkpoint every shard's WAL (bytes, operations) the same in the
/// run and in the reference, and at the write checkpoint both let through
/// exactly the expected rows.
fn comparable(m: &Scaled) -> Vec<String> {
    let mut wrong = Vec::new();
    for w in [1, 2] {
        match (
            m.maps.get(&format!("conv_w{w}")),
            m.maps.get(&format!("ref_w{w}")),
        ) {
            (Some(c), Some(r)) if c == r => {}
            (c, r) => wrong.push(format!(
                "{} rows, checkpoint {w}: the run's WALs {c:?}, the reference's {r:?}",
                m.run["rows"]
            )),
        }
    }
    let at = |k: &str| m.run.get(k).copied();
    let k = at("conv_write_k");
    if k.is_none()
        || k != at("ref_write_k")
        || at("conv_write_passed") != k
        || at("ref_write_passed") != k
    {
        wrong.push(format!(
            "{} rows, write checkpoint: rows let through {:?} / {:?}, expected {:?} / {:?}",
            m.run["rows"],
            at("conv_write_passed"),
            at("ref_write_passed"),
            k,
            at("ref_write_k")
        ));
    }
    wrong
}

/// The comparability check refuses what differs: a shard's WAL bytes or
/// operations, a shard missing, rows let through other than expected.
#[test]
fn checkpoints_of_states_that_differ_are_not_compared() {
    let scale = |conv: &str, refd: &str, passed: i64| Scaled {
        run: [
            ("rows", 9000),
            ("conv_write_k", 10),
            ("ref_write_k", 10),
            ("conv_write_passed", passed),
            ("ref_write_passed", 10),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect(),
        maps: [
            ("conv_w1", conv),
            ("ref_w1", refd),
            ("conv_w2", conv),
            ("ref_w2", refd),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect(),
        phases: std::collections::BTreeMap::new(),
    };
    assert!(comparable(&scale("0:100:2;1:90:1", "0:100:2;1:90:1", 10)).is_empty());
    for (conv, refd, passed) in [
        ("0:100:2;1:90:1", "0:101:2;1:90:1", 10),
        ("0:100:2;1:90:1", "0:100:3;1:90:1", 10),
        ("0:100:2;2:90:1", "0:100:2;1:90:1", 10),
        ("0:100:2", "0:100:2;1:90:1", 10),
        ("0:100:2;1:90:1", "0:100:2;1:90:1", 9),
    ] {
        assert!(
            !comparable(&scale(conv, refd, passed)).is_empty(),
            "{conv} / {refd} / {passed} taken as comparable"
        );
    }
}

/// Set in the boundary test's child.
const BOUNDARY_CHILD: &str = "SKEG_TEST_REFERENCE_BOUNDARY";

/// The reference measures what its destination holds once its records are
/// written: the payload keys grow with the rows, and so does that point. An
/// input made before the watch and consumed inside it comes in unmeasured,
/// and its release lowers the delta.
#[test]
#[ignore = "reference boundary: cargo test -p skeg-server --lib convert::memory_tests::the_reference_counts_its_records_inside_the_watch -- --exact --include-ignored --nocapture --test-threads=1"]
fn the_reference_counts_its_records_inside_the_watch() {
    if std::env::var_os(BOUNDARY_CHILD).is_some() {
        let _ = engine_build(64);
        let (small, large) = (engine_build(500), engine_build(5_000));
        println!(
            "REFERENCE-BOUNDARY small={} large={}",
            small.after_records, large.after_records
        );
        return;
    }
    let (ok, out, err) = run_child(
        "the_reference_counts_its_records_inside_the_watch",
        &[(BOUNDARY_CHILD, "1".to_owned())],
    );
    assert!(ok, "{out}\n{err}");
    let line = out
        .lines()
        .find_map(|l| l.split_once("REFERENCE-BOUNDARY ").map(|(_, m)| m))
        .unwrap_or_else(|| panic!("{out}"));
    println!("REFERENCE-BOUNDARY {line}");
    let at: std::collections::BTreeMap<&str, i64> = line
        .split(' ')
        .filter_map(|f| f.split_once('='))
        .map(|(k, v)| (k, v.parse().unwrap()))
        .collect();
    assert!(
        at["large"] > at["small"],
        "ten times the rows, and the destination holds no more once its records are written: {line}"
    );
}

/// The scale judge: the same store at one and ten times the rows,
/// nothing else changed, compared with the engine-built reference at the
/// same states - write held at its checkpoint, verify's reopen at its two -
/// besides credit, what is carried into each phase and the drain. Free peaks
/// are reported, not judged. Small sorts: this is a diagnosis of copies held,
/// not of the production sizes.
#[test]
#[ignore = "scale judge: cargo test -p skeg-server --lib convert::memory_tests::only_the_destination_grows_with_the_rows -- --exact --include-ignored --nocapture --test-threads=1"]
fn only_the_destination_grows_with_the_rows() {
    if let Ok(rows) = std::env::var(REFERENCE_CHILD) {
        measure_reference(rows.parse().unwrap());
        return;
    }
    if let Ok(rows) = std::env::var(SCALE_CHILD) {
        measure_scale(rows.parse().unwrap());
        return;
    }
    let (one, ten) = (
        scaled(scale_rows(), false),
        scaled(10 * scale_rows(), false),
    );
    let wrong = judged(&one, &ten);
    assert!(
        wrong.is_empty(),
        "{}\none {one:?}\nten {ten:?}",
        wrong.join("\n")
    );
}

/// The judge still finds a copy held: the writer keeping every row it hands
/// on is past the reference's growth.
#[test]
#[ignore = "scale judge's own counterexample: cargo test -p skeg-server --lib convert::memory_tests::the_scale_judge_finds_a_copy_held -- --exact --include-ignored --nocapture --test-threads=1"]
fn the_scale_judge_finds_a_copy_held() {
    let (one, ten) = (scaled(scale_rows(), true), scaled(10 * scale_rows(), true));
    let wrong = judged(&one, &ten);
    println!("RETAINED-COPY {}", wrong.join(" | "));
    assert!(
        !wrong.is_empty(),
        "a copy of every row held, and the judge found nothing\none {one:?}\nten {ten:?}"
    );
}
