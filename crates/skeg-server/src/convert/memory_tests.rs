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
    cmd.args([&format!("convert::memory_tests::{test}"), "--exact", "--include-ignored", "--nocapture", "--test-threads=1"])
        .env("SKEG_RERANK_CACHE_MB", "0");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let output = cmd.output().unwrap();
    (output.status.success(), String::from_utf8_lossy(&output.stdout).into_owned(), String::from_utf8_lossy(&output.stderr).into_owned())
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
        lines.push(l.split_once("CONVERSION-MEMORY ").map(|(_, m)| m).ok_or_else(|| format!("a measure cut short: {l:?}"))?);
    }
    let line = match lines.as_slice() {
        [one] => *one,
        [] => return Err("no measure".to_owned()),
        many => return Err(format!("{} measures", many.len())),
    };
    let mut fields = std::collections::BTreeMap::new();
    for f in line.split(' ') {
        let (k, v) = f.split_once('=').ok_or_else(|| format!("a field not understood: {f:?} in {line}"))?;
        if !matches!(k, "outcome" | "heap_peak" | "cap") {
            return Err(format!("a field not asked for: {k} in {line}"));
        }
        if fields.insert(k, v).is_some() {
            return Err(format!("{k} twice in {line}"));
        }
    }
    let get = |k: &str| fields.get(k).copied().ok_or_else(|| format!("no {k} in {line}"));
    let number = |k: &str| get(k)?.parse::<u64>().map_err(|_| format!("{k} is not a measure in {line}"));
    let outcome = get("outcome")?;
    if !outcome_reads(outcome) {
        return Err(format!("an outcome not understood: {outcome:?} in {line}"));
    }
    Ok(Measured { outcome: outcome.to_owned(), heap_peak: number("heap_peak")?, cap: number("cap")? })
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
    ["failed:", "resources:"].iter().any(|p| outcome.strip_prefix(p).is_some_and(|why| !why.is_empty()))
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
    for outcome in ["incomplete:3", "failed:the_log_is_damaged", "resources:memory_budget:_a_charge"] {
        let m = judge(true, &format!("CONVERSION-MEMORY outcome={outcome} heap_peak=1 cap=2\n")).unwrap();
        assert_eq!(m.outcome, outcome);
    }
    for (what, succeeded, out) in [
        ("a failed child", false, good.to_owned()),
        ("no output", true, String::new()),
        ("no measure", true, "test ... ok\n".to_owned()),
        ("a second, contradicting measure", true, format!("{good}CONVERSION-MEMORY outcome=failed heap_peak=999 cap=2\n")),
        ("the same measure twice", true, format!("{good}{good}")),
        ("a measure cut short", true, "CONVERSION-MEMORY outcome=verified heap_peak=1\n".to_owned()),
        ("a peak that is not a number", true, "CONVERSION-MEMORY outcome=verified heap_peak=-1 cap=2\n".to_owned()),
        ("a field twice", true, "CONVERSION-MEMORY outcome=verified heap_peak=1 heap_peak=0 cap=2\n".to_owned()),
        ("a field not asked for", true, "CONVERSION-MEMORY outcome=verified heap_peak=1 cap=2 extra=3\n".to_owned()),
        ("an empty outcome", true, "CONVERSION-MEMORY outcome= heap_peak=1 cap=2\n".to_owned()),
        ("a second marker cut short", true, format!("{good}CONVERSION-MEMORY\n")),
        ("a second marker cut short, mid-line", true, format!("{good}xCONVERSION-MEMORYoutcome=failed\n")),
        ("an outcome no run prints", true, "CONVERSION-MEMORY outcome=ok heap_peak=1 cap=2\n".to_owned()),
        ("a count that is not one", true, "CONVERSION-MEMORY outcome=incomplete:x heap_peak=1 cap=2\n".to_owned()),
        ("a refusal with no reason", true, "CONVERSION-MEMORY outcome=resources: heap_peak=1 cap=2\n".to_owned()),
    ] {
        assert!(judge(succeeded, &out).is_err(), "{what} was taken as a measure");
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
    let src = tempfile::TempDir::new().unwrap();
    build(src.path());
    let out = tempfile::TempDir::new().unwrap();
    let before = process_live_bytes();
    process_reset_peak();
    let report = super::run_with(src.path(), &out.path().join("converted"), PrefixedKeys::Undeclared, cap);
    let heap_peak = u64::try_from(process_peak_bytes() - before).expect("a peak below what was held before is not a measure");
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
    let flush = crate::shard::FLUSH_ROWS as u64;
    let mut tables = vec![KeyTable::default(); n_shards as usize];
    for k in keys {
        let t = &mut tables[crate::shard::shard_for(k, n_shards as usize)];
        t.keys += 1;
        t.key_bytes += k.len() as u64;
    }
    floor_bytes(
        &Floor {
            shards: n_shards,
            value_cache_per_shard: crate::shard::CONVERSION_VALUE_CACHE as u64,
            segments: rows.iter().map(|r| 2 * n_shards + r / flush).sum(),
            row_cache_per_segment: 0,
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
        shards[s].push((id, (0..dim).map(|k| ((id * 31 + u64::from(k)) % 97) as f32 / 97.0 + 0.01).collect()));
    }
    shards
}

fn one_index(root: &Path, n_shards: usize, rows: u64, dim: u32) {
    test_store::write(root, n_shards, &[test_store::Index { name: "docs", dim, shards: index_rows(n_shards, rows, dim) }]);
    tokio::runtime::Runtime::new().unwrap().block_on(test_store::ensure_logs(root, n_shards));
}

/// Oversize: a vectors file several times what the budget leaves past
/// the floor. Read in windows it fits; read whole it cannot.
#[test]
#[ignore = "N-A3 integral memory gate currently red: materialised source and conversion scratch exceed the available budget; pending F5/F6: cargo test -p skeg-server --lib convert::memory_tests -- --include-ignored --test-threads=1"]
fn a_vectors_file_larger_than_the_budget_leaves_is_converted_within_it() {
    const ROWS: u64 = 16_384;
    if std::env::var(CHILD).is_ok() {
        measure(floor(1, &[ROWS], &[]) + INDEX_MARGIN, |root| one_index(root, 1, ROWS, 256));
        return;
    }
    let m = in_child("a_vectors_file_larger_than_the_budget_leaves_is_converted_within_it");
    assert_eq!(m.outcome, "verified", "{m:?}");
    assert!(m.heap_peak <= m.cap, "the run held {} B at once under a budget of {} B", m.heap_peak, m.cap);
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
            tokio::runtime::Runtime::new().unwrap().block_on(test_store::put(root, 0, &[(b"big".to_vec(), big)]));
        });
        return;
    }
    let m = in_child("a_record_larger_than_the_budget_leaves_is_refused_before_it_is_read");
    assert!(m.outcome.starts_with("resources:"), "{m:?}");
    assert!(m.heap_peak <= m.cap, "the run held {} B at once under a budget of {} B", m.heap_peak, m.cap);
}

/// Scale: the same small records, ten and a hundred times as many: past
/// the engine's floor, which holds the destination's key index and grows with
/// it, what the run holds does not grow with the source.
#[test]
#[ignore = "N-A3 integral memory gate currently red: fixed 16 MiB sort exceeds the 4 MiB working margin; pending F6/R5: cargo test -p skeg-server --lib convert::memory_tests -- --include-ignored --test-threads=1"]
fn ten_and_a_hundred_times_the_source_fit_the_same_budget() {
    if let Ok(scale) = std::env::var("SKEG_TEST_CONVERSION_SCALE") {
        let scale: u64 = scale.parse().unwrap();
        let records = 2_000 * scale;
        // Nine-byte keys: short enough that no declaration decides them.
        let keys: Vec<Vec<u8>> = (0..records).map(|i| format!("k{i:08}").into_bytes()).collect();
        measure(floor(2, &[16], &keys) + MARGIN, |root| {
            one_index(root, 2, 16, 16);
            put_routed(root, 2, keys.into_iter().enumerate().map(|(i, k)| (k, vec![(i % 251) as u8; 64])).collect());
        });
        return;
    }
    for scale in [1u64, 10, 100] {
        let (succeeded, stdout, stderr) = run_child("ten_and_a_hundred_times_the_source_fit_the_same_budget", &[("SKEG_TEST_CONVERSION_SCALE", scale.to_string())]);
        let Measured { outcome, heap_peak, cap } = judge(succeeded, &stdout).unwrap_or_else(|why| panic!("scale {scale}: {why}\n{stdout}\n{stderr}"));
        assert_eq!(outcome, "verified", "scale {scale}: {stdout}");
        assert!(heap_peak <= cap, "scale {scale}: the run held {heap_peak} B at once under a budget of {cap} B");
    }
}

/// Two shards together: one budget for both, not one each.
#[test]
#[ignore = "N-A3 integral memory gate currently red: materialised source and conversion scratch exceed the available budget; pending F5/F6: cargo test -p skeg-server --lib convert::memory_tests -- --include-ignored --test-threads=1"]
fn two_shards_converted_together_stay_under_one_budget() {
    const ROWS: u64 = 16_384;
    if std::env::var(CHILD).is_ok() {
        measure(floor(2, &[ROWS], &[]) + INDEX_MARGIN, |root| one_index(root, 2, ROWS, 256));
        return;
    }
    let m = in_child("two_shards_converted_together_stay_under_one_budget");
    assert_eq!(m.outcome, "verified", "{m:?}");
    assert!(m.heap_peak <= m.cap, "the run held {} B at once under a budget of {} B", m.heap_peak, m.cap);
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
    (1..).map(|k| k * 1_000).find(|&rows| rows_per_shard(8, rows).into_iter().min().unwrap() >= SHARD_ROWS_AT_BOUND).unwrap()
}

#[test]
fn the_scale_fixture_fills_the_writers_pipeline_on_every_shard() {
    let rows = scale_rows();
    let on = rows_per_shard(8, rows);
    println!("SCALE-FIXTURE rows={rows} per_shard={on:?} at_bound={SHARD_ROWS_AT_BOUND}");
    assert!(on.iter().all(|&n| n >= SHARD_ROWS_AT_BOUND), "{rows} rows: {on:?} per shard, {SHARD_ROWS_AT_BOUND} wanted");
    let fewer = rows_per_shard(8, rows - 1_000);
    assert!(fewer.iter().any(|&n| n < SHARD_ROWS_AT_BOUND), "{} rows already reach it on every shard: {fewer:?}", rows - 1_000);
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
    /// Phase name -> (heap_peak, heap_start).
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
    use bytes::Bytes;
    use futures_util::{StreamExt, TryStreamExt, stream};
    use skeg_core::keyspace::stored;
    const N: usize = 8;
    const DIM: u32 = 8;
    let rt = tokio::runtime::Runtime::new().unwrap();
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("built");
    std::fs::create_dir_all(&to).unwrap();
    // Marked as a conversion's destination is: opened the way it is opened.
    std::fs::write(to.join(crate::conversion_marker::CONVERTING), b"").unwrap();
    let budget = super::budget::Budget::new(1 << 32).unwrap();
    let (mut after_records, mut after_index) = (0, 0);
    let before = process_live_bytes();
    process_reset_peak();
    // Made inside the watch, one at a time as they are written: a record the
    // destination keeps is counted when it is made.
    let records = (0..rows)
        .step_by(2)
        .filter_map(|id| {
            let key = test_store::payload_key("docs", id);
            (crate::shard::shard_for(&key, N) == crate::shard::shard_for(&id.to_le_bytes(), N)).then(|| (stored(0, &key), vec![id as u8; 64]))
        })
        .chain((0..SCALE_RECORDS).map(|i| (stored(0, format!("record-{i:08}").as_bytes()), vec![i as u8; 32])));
    rt.block_on(async {
        let s = crate::shard::ShardSet::open_for_conversion(&to, N, false, budget.governor()).unwrap();
        let (s, budget) = (&s, &budget);
        // Read where the run reads its phases: the writes returned and their
        // tasks reaped.
        stream::iter(records)
            .map(|(k, v)| async move {
                let credit = budget.charge_size("a record in flight", crate::shard::kv_write_bytes(k.len(), v.len())).unwrap();
                s.set_converted(Bytes::from(k), Bytes::from(v), credit.into_reservation()).await
            })
            .buffer_unordered(super::copy::WRITES_IN_FLIGHT)
            .try_collect::<Vec<()>>()
            .await
            .unwrap();
        super::trace::drained(budget).await;
        after_records = process_live_bytes() - before;
        s.vindex_create_scoped("docs", DIM, super::copy::DEFAULT_KIND, super::copy::DISK_BACKEND).await.unwrap();
        super::trace::drained(budget).await;
        after_index = process_live_bytes() - before;
        stream::iter(0..rows)
            .map(|id| async move {
                let vector: Vec<f32> = (0..DIM).map(|k| ((id * 31 + u64::from(k)) % 97) as f32 / 97.0 + 0.01).collect();
                let payload = (id % 2 == 0).then(|| Bytes::from(vec![id as u8; 64]));
                let credit = budget.charge_size("a row in flight", crate::shard::row_write_bytes("docs", DIM as usize, payload.as_ref().map(Bytes::len))).unwrap();
                s.vset_converted("docs", id, vector, 0, None, payload, credit.into_reservation()).await
            })
            .buffer_unordered(super::copy::WRITES_IN_FLIGHT)
            .try_collect::<Vec<()>>()
            .await
            .unwrap();
        s.shutdown().await.unwrap();
    });
    let built = EngineBuilt {
        peak: process_peak_bytes() - before,
        after: process_live_bytes() - before,
        after_records,
        after_index,
    };
    // The fixtures outlive the measure: nothing of them is freed inside it.
    drop((out, budget, rt));
    built
}

struct EngineBuilt {
    peak: isize,
    after: isize,
    after_records: isize,
    after_index: isize,
}

/// In the reference's own child: a first build outside the measure (what a
/// first use sets up for the life of the process), then the measured one.
fn measure_reference(rows: u64) {
    let _ = engine_build(64);
    let b = engine_build(rows);
    println!(
        "REFERENCE-SCALE rows={rows} ref_peak={} ref_after={} ref_records={} ref_index={}",
        b.peak, b.after, b.after_records, b.after_index
    );
}

/// In the child: eight shards, one index of width 8, a 64-byte payload on
/// every other row and the same records at every scale; only the rows
/// change. The whole run, streamed, with the small sorts, to its drain;
/// then the published destination alone, opened read-only as a store serves
/// it: what holding it costs at this
/// scale, apart from the conversion's temporaries.
fn measure_scale(rows: u64) {
    use crate::counting_allocator::{process_live_bytes, process_peak_bytes, process_reset_peak};
    const N: usize = 8;
    super::classify::SMALL_SORTS.store(true, std::sync::atomic::Ordering::Release);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let build = |root: &Path, rows: u64| {
        one_index(root, N, rows, 8);
        let mut by_shard: Vec<Vec<(Vec<u8>, Vec<u8>)>> = vec![Vec::new(); N];
        for id in (0..rows).step_by(2) {
            by_shard[crate::shard::shard_for(&id.to_le_bytes(), N)].push((test_store::payload_key("docs", id), vec![id as u8; 64]));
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
        let (src, out) = (tempfile::TempDir::new().unwrap(), tempfile::TempDir::new().unwrap());
        build(src.path(), 64);
        let report = super::run_with(src.path(), &out.path().join("converted"), PrefixedKeys::Undeclared, 1 << 32);
        assert!(matches!(report.outcome, super::Outcome::Verified(_)), "the first run: {:?}", report.stopped);
    }
    let src = tempfile::TempDir::new().unwrap();
    build(src.path(), rows);
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    eprintln!("{SCALE_MEASURED}");
    let retain = std::env::var_os(RETAIN_CHILD).is_some();
    super::writer::RETAIN_COPY.store(retain, std::sync::atomic::Ordering::Relaxed);
    let before = process_live_bytes();
    process_reset_peak();
    let report = super::run_with(src.path(), &to, PrefixedKeys::Undeclared, 1 << 32);
    let heap_peak = process_peak_bytes() - before;
    let verified = matches!(report.outcome, super::Outcome::Verified(_));
    drop(report);
    super::writer::RETAIN_COPY.store(false, std::sync::atomic::Ordering::Relaxed);
    super::writer::RETAINED.lock().clear();
    super::writer::RETAINED.lock().shrink_to_fit();
    let heap_after = process_live_bytes() - before;
    // The source's shards, each opened as the writer opens one for its index
    // rows (one at a time): the most one of them holds once open.
    let src_kv = rt.block_on(async {
        let locks = super::lock_source(src.path()).unwrap();
        let budget = super::budget::Budget::new(1 << 32).unwrap();
        let mut most = 0;
        for shard in 0..N {
            let before = process_live_bytes();
            let kv = super::source_kv::SourceKv::open(&locks, shard, &budget).await.unwrap();
            most = most.max(process_live_bytes() - before);
            drop(kv);
        }
        most
    });
    // Declared with no auth and no quotas, as an operator activates it.
    let none = crate::conversion_marker::Security { auth: crate::conversion_marker::Declared::None, quotas: crate::conversion_marker::Declared::None };
    super::declare(&to, &none).unwrap();
    let before = process_live_bytes();
    process_reset_peak();
    let s = crate::shard::ShardSet::open_mode(&to, N, true, skeg_vector::QuantKind::Int8).unwrap();
    let dest_held = process_live_bytes() - before;
    rt.block_on(s.shutdown()).unwrap();
    drop(s);
    let dest_peak = process_peak_bytes() - before;
    println!("CONVERSION-SCALE rows={rows} verified={verified} heap_peak={heap_peak} heap_after={heap_after} dest_held={dest_held} dest_peak={dest_peak} src_kv={src_kv}");
}

fn scaled(rows: u64, retain: bool) -> Scaled {
    let mut env = vec![(SCALE_CHILD, rows.to_string()), ("SKEG_CONVERT_TRACE", "1".to_owned())];
    if retain {
        env.push((RETAIN_CHILD, "1".to_owned()));
    }
    let (succeeded, stdout, stderr) = run_child("only_the_destination_grows_with_the_rows", &env);
    assert!(succeeded, "{rows} rows: the child failed\n{stdout}\n{stderr}");
    let fields = |l: &str| -> std::collections::BTreeMap<String, String> {
        l.split(' ').filter_map(|f| f.split_once('=')).map(|(k, v)| (k.to_owned(), v.to_owned())).collect()
    };
    let lines: Vec<&str> = stdout.lines().filter_map(|l| l.split_once("CONVERSION-SCALE ").map(|(_, m)| m)).collect();
    assert_eq!(lines.len(), 1, "{rows} rows: {stdout}");
    let mut run: std::collections::BTreeMap<String, i64> =
        fields(lines[0]).into_iter().filter(|(k, _)| k != "verified").map(|(k, v)| (k, v.parse().unwrap())).collect();
    assert!(lines[0].contains(" verified=true "), "{rows} rows: {}", lines[0]);
    // The reference in a process of its own: what the conversion's run left
    // in its allocator is not the reference's.
    let (built, ref_out, ref_err) = run_child("only_the_destination_grows_with_the_rows", &[(REFERENCE_CHILD, rows.to_string())]);
    assert!(built, "{rows} rows: the reference's child failed\n{ref_out}\n{ref_err}");
    let refs: Vec<&str> = ref_out.lines().filter_map(|l| l.split_once("REFERENCE-SCALE ").map(|(_, m)| m)).collect();
    assert_eq!(refs.len(), 1, "{rows} rows: {ref_out}");
    run.extend(fields(refs[0]).into_iter().filter(|(k, _)| k != "rows").map(|(k, v)| (k, v.parse().unwrap())));
    let mut phases = std::collections::BTreeMap::new();
    let measured = stderr.split_once(SCALE_MEASURED).unwrap_or_else(|| panic!("{rows} rows: no measured run\n{stderr}")).1;
    for l in measured.lines().filter_map(|l| l.strip_prefix("convert-phase ")) {
        let f = fields(l);
        if f["name"] == "write-vectors-streamed" {
            run.insert("pipeline_full_min".to_owned(), f["pipeline_full_min"].parse().unwrap());
        }
        let at = (f["heap_peak"].parse().unwrap(), f["heap_start"].parse().unwrap());
        assert!(phases.insert(f["name"].clone(), at).is_none(), "{rows} rows: phase {} twice", f["name"]);
    }
    let m = Scaled { run, phases };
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
/// phase's own peak, nor the run's, growing past the reference's growth. The published destination
/// reopened read-only (`dest_peak`), the earlier reference, is reported: it
/// holds none of what building it costs (delta, flushes, staging, requests in
/// flight), so it measured another destination.
fn judged(one: &Scaled, ten: &Scaled) -> Vec<String> {
    const SLACK: i64 = 64 << 10;
    let grew = |k: &str| ten.run[k] - one.run[k];
    let (reference, dest_peak) = (grew("ref_peak"), grew("dest_peak"));
    let mut wrong = Vec::new();
    for m in [one, ten] {
        if m.run["heap_after"] > SLACK {
            wrong.push(format!("held after the drain: {:?}", m.run));
        }
    }
    // Both scales run every index's pipeline at its bound, observed: the
    // channel and the writes in flight full at once on every source shard.
    for m in [one, ten] {
        if m.run["pipeline_full_min"] != PIPELINE_FULL as i64 {
            wrong.push(format!("{} rows: an index's pipeline held at most {} rows at once, {PIPELINE_FULL} when full", m.run["rows"], m.run["pipeline_full_min"]));
        }
    }
    let expected: std::collections::BTreeSet<&str> = SCALE_PHASES.into_iter().collect();
    for m in [one, ten] {
        let traced: std::collections::BTreeSet<&str> = m.phases.keys().map(String::as_str).collect();
        assert_eq!(traced, expected, "the phases traced at {} rows are not the expected ones", m.run["rows"]);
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
        if peak10 - peak > reference + SLACK {
            wrong.push(format!("{name}: its own peak {} B higher at ten times (reference {reference}, dest_peak {dest_peak})", peak10 - peak));
        }
    }
    // Reported, not admitted: a write phase's excess over the reference beside
    // what one open source shard grew by.
    for name in ["write", "write-vectors-streamed"] {
        let excess = (ten.phases[name].0 - one.phases[name].0) - reference;
        eprintln!("SOURCE-ALIVE {name}: excess {excess} B, one open source shard grew {} B", grew("src_kv"));
    }
    if grew("heap_peak") > reference + SLACK {
        wrong.push(format!("the run's peak {} B higher at ten times (reference {reference}, dest_peak {dest_peak})", grew("heap_peak")));
    }
    wrong
}

/// Set in the boundary test's child.
const BOUNDARY_CHILD: &str = "SKEG_TEST_REFERENCE_BOUNDARY";

/// The reference measures what its destination holds once its records are
/// written: the payload keys grow with the rows, and so does that point. An
/// input made before the watch and consumed inside it comes in unmeasured,
/// and its release lowers the delta.
#[test]
#[ignore = "F6-0 reference boundary: cargo test -p skeg-server --lib convert::memory_tests::the_reference_counts_its_records_inside_the_watch -- --exact --include-ignored --nocapture --test-threads=1"]
fn the_reference_counts_its_records_inside_the_watch() {
    if std::env::var_os(BOUNDARY_CHILD).is_some() {
        let _ = engine_build(64);
        let (small, large) = (engine_build(500), engine_build(5_000));
        println!("REFERENCE-BOUNDARY small={} large={}", small.after_records, large.after_records);
        return;
    }
    let (ok, out, err) = run_child("the_reference_counts_its_records_inside_the_watch", &[(BOUNDARY_CHILD, "1".to_owned())]);
    assert!(ok, "{out}\n{err}");
    let line = out.lines().find_map(|l| l.split_once("REFERENCE-BOUNDARY ").map(|(_, m)| m)).unwrap_or_else(|| panic!("{out}"));
    println!("REFERENCE-BOUNDARY {line}");
    let at: std::collections::BTreeMap<&str, i64> = line.split(' ').filter_map(|f| f.split_once('=')).map(|(k, v)| (k, v.parse().unwrap())).collect();
    assert!(at["large"] > at["small"], "ten times the rows, and the destination holds no more once its records are written: {line}");
}

/// F6-0, the scale judge: the same store at one and ten times the rows,
/// nothing else changed. Small sorts: this is a diagnosis of copies held, not
/// of the production sizes (R5).
#[test]
#[ignore = "F6-0 scale judge: cargo test -p skeg-server --lib convert::memory_tests::only_the_destination_grows_with_the_rows -- --exact --include-ignored --nocapture --test-threads=1"]
fn only_the_destination_grows_with_the_rows() {
    if let Ok(rows) = std::env::var(REFERENCE_CHILD) {
        measure_reference(rows.parse().unwrap());
        return;
    }
    if let Ok(rows) = std::env::var(SCALE_CHILD) {
        measure_scale(rows.parse().unwrap());
        return;
    }
    let (one, ten) = (scaled(scale_rows(), false), scaled(10 * scale_rows(), false));
    let wrong = judged(&one, &ten);
    assert!(wrong.is_empty(), "{}\none {one:?}\nten {ten:?}", wrong.join("\n"));
}

/// The judge still finds a copy held: the writer keeping every row it hands
/// on is past the reference's growth.
#[test]
#[ignore = "F6-0 scale judge's own counterexample: cargo test -p skeg-server --lib convert::memory_tests::the_scale_judge_finds_a_copy_held -- --exact --include-ignored --nocapture --test-threads=1"]
fn the_scale_judge_finds_a_copy_held() {
    let (one, ten) = (scaled(scale_rows(), true), scaled(10 * scale_rows(), true));
    let wrong = judged(&one, &ten);
    println!("RETAINED-COPY {}", wrong.join(" | "));
    assert!(!wrong.is_empty(), "a copy of every row held, and the judge found nothing\none {one:?}\nten {ten:?}");
}
