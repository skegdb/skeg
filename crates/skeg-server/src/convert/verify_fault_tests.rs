// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A fault in the destination's enumeration ends the verification without
//! a verdict: before a shard's first record, in the middle, and after its
//! last record but before the answer that ends it. An I/O error and an
//! enumeration cut short are failures; the engine's refusal of memory is the
//! run's refusal, typed, so `convert` ends it out of budget.

use super::*;
use crate::convert::{create_destination, lock_reopened, lock_source};
use crate::failpoint::WriteFailpoint::{
    self, VerifyEnumerationError, VerifyEnumerationInterrupted, VerifyEnumerationRefused,
};
use crate::failpoint::{arm_at, disarm_at, fired_at};

use super::tests::unpack;

fn refusal(e: &io::Error) -> Option<&Refusal> {
    e.get_ref()
        .and_then(|inner| inner.downcast_ref::<Refusal>())
}

/// A failpoint armed for one key until dropped, a panicking test included.
pub(super) struct Armed(pub WriteFailpoint, pub String);

impl Armed {
    pub(super) fn new(fp: WriteFailpoint, key: String) -> Self {
        arm_at(fp, &key);
        Self(fp, key)
    }

    pub(super) fn fired(&self) -> bool {
        fired_at(self.0, &self.1)
    }
}

impl Drop for Armed {
    fn drop(&mut self) {
        disarm_at(self.0, &self.1);
    }
}

/// A placement gate armed for one key until dropped: released, a failing
/// assertion included, so the parked site never waits out its own timeout.
struct Gate(crate::failpoint::PlacementFailpoint, String);

impl Gate {
    fn arm(fp: crate::failpoint::PlacementFailpoint, key: String) -> Self {
        crate::failpoint::arm_gate_at(fp, &key);
        Self(fp, key)
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        crate::failpoint::release_gate_at(self.0, &self.1);
    }
}

/// The destination's enumeration in windows of `records` until dropped.
pub(super) struct Windows;

impl Windows {
    pub(super) fn of(records: usize) -> Self {
        WINDOW_RECORDS.store(records, std::sync::atomic::Ordering::Release);
        Self
    }
}

impl Drop for Windows {
    fn drop(&mut self) {
        WINDOW_RECORDS.store(0, std::sync::atomic::Ordering::Release);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fault_in_the_destinations_enumeration_never_verifies() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let budget = crate::convert::budget::test_budget();
    write(&locks, &dest, 8, &budget, PrefixedKeys::Undeclared, &|_| {
        true
    })
    .await
    .unwrap();
    assert!(
        verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &budget)
            .await
            .unwrap()
            .is_empty(),
        "the untouched destination"
    );
    // Each shard's records, in its enumeration's order: declarations, rows, keys.
    let counts: Vec<(usize, usize, usize)> = {
        let s = ShardSet::open_for_conversion(
            &to,
            8,
            true,
            crate::memory::MemoryGovernor::unlimited_for_tests(),
        )
        .unwrap();
        let held = s.contents().await.unwrap();
        s.shutdown().await.unwrap();
        held.iter()
            .map(|sh| {
                (
                    sh.indexes.len(),
                    sh.indexes.iter().map(|ix| ix.rows.len()).sum::<usize>(),
                    sh.keys.len(),
                )
            })
            .collect()
    };
    let last = counts.len() - 1;
    let ((decls, rows, keys), (ld, lr, lk)) = (counts[0], counts[last]);
    assert!(
        decls >= 1 && rows > 1 && keys > 1,
        "a shard with records of each kind to cut between: {counts:?}"
    );
    let at =
        |shard: usize, k: usize| format!("{}:{k}", to.join(format!("shard-{shard}")).display());
    let faults: [(WriteFailpoint, bool); 3] = [
        (VerifyEnumerationError, false),
        (VerifyEnumerationRefused, true),
        (VerifyEnumerationInterrupted, false),
    ];
    for window in [0usize, 4] {
        let _windows = (window > 0).then(|| Windows::of(window));
        // First record, first row, among the rows, first key, among the keys,
        // after the last before the end; with windows, each side of the
        // first window's edge and of a later one.
        let total = decls + rows + keys;
        let mut positions = vec![
            (0, 0),
            (0, decls),
            (0, decls + rows / 2),
            (0, decls + rows),
            (0, decls + rows + keys / 2),
            (0, total),
            (last, ld + lr + lk),
        ];
        if window > 0 {
            positions.extend([
                (0, window - 1),
                (0, window),
                (0, window + 1),
                (0, 3 * window),
                (0, total - total % window),
            ]);
        }
        for (fp, refused) in faults {
            for &(shard, k) in &positions {
                let armed = Armed::new(fp, at(shard, k));
                let r = verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &budget).await;
                assert!(
                    armed.fired(),
                    "{fp:?} at {} (window {window}) never reached",
                    armed.1
                );
                let e = r.expect_err(&format!(
                    "{fp:?} at {} (window {window}): a verdict from a cut enumeration",
                    armed.1
                ));
                assert_eq!(refusal(&e).is_some(), refused, "{fp:?} at {}: {e}", armed.1);
            }
        }
    }
    assert!(
        verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &budget)
            .await
            .unwrap()
            .is_empty(),
        "the destination after the faults"
    );
}

/// The run's outcome, not only the verification's error: the engine's
/// refusal ends the conversion out of budget, a read error fails it.
#[tokio::test(flavor = "multi_thread")]
async fn the_conversion_ends_out_of_budget_on_a_refusal_in_its_verification() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    for (fp, refused) in [
        (VerifyEnumerationRefused, true),
        (VerifyEnumerationError, false),
    ] {
        let out = tempfile::TempDir::new().unwrap();
        let to = out.path().join("converted");
        let locks = lock_reopened(&src.path().join("data")).unwrap();
        let dest = create_destination(&locks, &to).unwrap();
        let key = format!("{}:0", to.join("shard-0").display());
        let armed = Armed::new(fp, key);
        let r = convert(
            &locks,
            &dest,
            PrefixedKeys::Undeclared,
            &crate::convert::budget::test_budget(),
        )
        .await;
        assert!(armed.fired(), "{fp:?} never reached");
        drop(armed);
        match (r, refused) {
            (Ok(Converted::OutOfBudget(_)), true) | (Err(_), false) => {}
            (r, _) => panic!(
                "{fp:?}: {:?}",
                r.map(|c| matches!(c, Converted::Verified(_)))
            ),
        }
    }
}

/// The verification reads the destination in windows: no answer carries
/// more records than the window, so a shard takes several, and the
/// destination still verifies.
#[tokio::test(flavor = "multi_thread")]
async fn the_verification_reads_the_destination_in_windows() {
    use std::sync::atomic::Ordering::AcqRel;
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let budget = crate::convert::budget::test_budget();
    write(&locks, &dest, 8, &budget, PrefixedKeys::Undeclared, &|_| {
        true
    })
    .await
    .unwrap();
    for window in [1usize, 4, 7] {
        let windows = Windows::of(window);
        LARGEST_ANSWER.swap(0, AcqRel);
        ANSWERS.swap(0, AcqRel);
        let wrong = verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &budget).await;
        drop(windows);
        assert!(
            wrong.unwrap().is_empty(),
            "window {window}: the untouched destination"
        );
        let (largest, answers) = (
            LARGEST_ANSWER.load(std::sync::atomic::Ordering::Acquire),
            ANSWERS.load(std::sync::atomic::Ordering::Acquire),
        );
        assert!(
            largest <= window,
            "window {window}: an answer of {largest} records"
        );
        assert!(
            answers > 8,
            "window {window}: {answers} answers for 8 shards"
        );
    }
}

/// A payload larger than the window: the verification takes a window its
/// size when the budget holds it, and ends out of budget when it does not -
/// never with a verdict. Swept over caps: every outcome is the verdict or
/// the run's refusal, a refusal never below a cap that verified, and one cap
/// refuses at the window itself.
#[tokio::test(flavor = "multi_thread")]
async fn a_record_larger_than_the_window_widens_it_within_the_budget() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = tempfile::TempDir::new().unwrap();
    let mut shards = vec![Vec::new(); 8];
    let row = shard_for(&7u64.to_le_bytes(), 8);
    shards[row].push((7u64, vec![0.5f32, 0.25, 0.125, 1.0]));
    crate::convert::test_store::write(
        src.path(),
        8,
        &[crate::convert::test_store::Index {
            name: "docs",
            dim: 4,
            shards,
        }],
    );
    crate::convert::test_store::ensure_logs(src.path(), 8).await;
    let payload = vec![0xa5u8; WINDOW_BYTES + (44 << 10)];
    crate::convert::test_store::put(
        src.path(),
        row,
        &[(crate::convert::test_store::payload_key("docs", 7), payload)],
    )
    .await;
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_reopened(src.path()).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let budget = crate::convert::budget::test_budget();
    let content = read_source(&locks, &budget, scratch.path())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(content.payloads.len(), 1, "the large payload carried");
    write(&locks, &dest, 8, &budget, PrefixedKeys::Undeclared, &|_| {
        true
    })
    .await
    .unwrap();
    let wide = crate::convert::budget::Budget::new(budget.cap()).unwrap();
    assert!(
        verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &wide)
            .await
            .unwrap()
            .is_empty(),
        "verified through a wider window"
    );
    let peak = wide.peak();
    // One cap: its outcome, the verdict (`true`) or the run's refusal, by
    // what it refused.
    let at_cap = |cap: u64| {
        let (dest, locks) = (&dest, &locks);
        async move {
            let b = crate::convert::budget::Budget::new(cap).unwrap();
            let r = verify_streamed(locks, dest, 8, PrefixedKeys::Undeclared, &b).await;
            // The reopen admits the destination's indexes before it loads
            // them: nothing is ever held past the cap, refused or verified.
            assert!(
                b.peak() <= cap,
                "cap {cap}: the governor's peak {} over it",
                b.peak()
            );
            match r {
                Ok(wrong) => {
                    assert!(
                        wrong.is_empty(),
                        "cap {cap}: a verdict of {wrong:?} under a budget"
                    );
                    Ok(())
                }
                Err(e) => {
                    let r = refusal(&e)
                        .unwrap_or_else(|| {
                            panic!("cap {cap}: an error, not the run's refusal: {e}")
                        })
                        .to_string();
                    eprintln!("cap {cap}: refused: {r}");
                    Err(r)
                }
            }
        }
    };
    // Coarse to the edge between refused and verified, then every 8 KiB
    // across it: the outcomes step once, from refusals to verdicts.
    let (mut refused, mut verified) = (0u64, peak);
    for step in 1..=24u64 {
        let cap = peak * step / 24;
        if at_cap(cap).await.is_ok() {
            verified = cap;
            break;
        }
        refused = cap;
    }
    let mut seen_verified = false;
    let mut cap = refused;
    loop {
        match at_cap(cap).await {
            Ok(()) => seen_verified = true,
            Err(_) => assert!(
                !seen_verified,
                "cap {cap}: refused above a cap that verified"
            ),
        }
        if cap == verified {
            break;
        }
        cap = (cap + (8 << 10)).min(verified);
    }
    assert!(seen_verified, "no cap up to {verified} verified");
    // Every ask for credit the verification makes, refused in turn: each
    // ends the run refused, never with a verdict; among them the window and
    // its widening for the large record.
    use std::sync::atomic::Ordering::Acquire;
    let counted = crate::convert::budget::Budget::new(peak).unwrap();
    assert!(
        verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &counted)
            .await
            .unwrap()
            .is_empty()
    );
    let asks = counted.asks().seen.load(Acquire);
    // The sizes of the windows refused: the default, and the one widened
    // for the large record.
    let mut windows = BTreeSet::new();
    for ask in 0..asks {
        let b = crate::convert::budget::Budget::new(peak).unwrap();
        b.asks()
            .refuse
            .store(ask, std::sync::atomic::Ordering::Release);
        let e = verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &b)
            .await
            .expect_err(&format!("ask {ask} of {asks} refused: a verdict"));
        let r = refusal(&e)
            .unwrap_or_else(|| panic!("ask {ask}: an error, not the run's refusal: {e}"));
        eprintln!("ask {ask}: refused: {r}");
        if let Refusal::Exceeds {
            what, requested, ..
        } = r
            && what
                .to_string()
                .contains("a window of the destination's enumeration")
        {
            windows.insert(*requested);
        }
    }
    let first = crate::shard::window_bytes(window_records(), WINDOW_BYTES).unwrap()
        + crate::shard::request_bytes();
    assert!(
        windows.contains(&first) && windows.iter().any(|&w| w > first),
        "the window and its widening not both refused: {windows:?}"
    );
}

const MEMORY_CHILD: &str = "SKEG_TEST_VERIFY_MEMORY";
const LARGE_RECORD: usize = 512 << 10;
const WIDE_KEY: usize = 32 << 10;
const WIDE_KEYS: usize = 48;

/// A source of `scale` thousand rows (half with a payload) and as many KV
/// records, one large one and a few wide keys, converted from `root/src`:
/// the destination, what the source holds, its records.
async fn scaled(
    scale: u64,
    root: &std::path::Path,
) -> (
    crate::convert::destination::Destination,
    std::path::PathBuf,
    SourceContent,
    BTreeMap<Vec<u8>, Vec<u8>>,
) {
    let src = root.join("src");
    scaled_source(scale, &src, false).await;
    let to = root.join("converted");
    let locks = lock_reopened(&src).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let budget = crate::convert::budget::test_budget();
    let content = read_source(&locks, &budget, scratch.path())
        .await
        .unwrap()
        .unwrap();
    let (kv, _) = destination_kv(&content, PrefixedKeys::Undeclared).unwrap();
    write(&locks, &dest, 8, &budget, PrefixedKeys::Undeclared, &|_| {
        true
    })
    .await
    .unwrap();
    (dest, to, content, kv)
}

/// The records of [`scaled`]'s source that are not a row's payload: one per
/// row, the large one, the wide keys.
fn scaled_records(scale: u64) -> usize {
    scale as usize * 1000 + 1 + WIDE_KEYS
}

/// [`scaled`]'s source written at `src`; `altered`, every record not a
/// row's payload holds its bytes inverted: the same keys and rows, each such
/// record a finding.
async fn scaled_source(scale: u64, src: &std::path::Path, altered: bool) {
    let rows = scale * 1000;
    let flip = |v: Vec<u8>| {
        if altered {
            v.into_iter().map(|b| !b).collect()
        } else {
            v
        }
    };
    let mut shards = vec![Vec::new(); 8];
    for id in 0..rows {
        shards[shard_for(&id.to_le_bytes(), 8)]
            .push((id, (0..8).map(|d| (id * 8 + d) as f32 / 7.0).collect()));
    }
    crate::convert::test_store::write(
        src,
        8,
        &[crate::convert::test_store::Index {
            name: "docs",
            dim: 8,
            shards,
        }],
    );
    crate::convert::test_store::ensure_logs(src, 8).await;
    let mut by_shard: Vec<Vec<(Vec<u8>, Vec<u8>)>> = vec![Vec::new(); 8];
    for id in (0..rows).step_by(2) {
        by_shard[shard_for(&id.to_le_bytes(), 8)].push((
            crate::convert::test_store::payload_key("docs", id),
            vec![id as u8; 64],
        ));
    }
    for k in 0..rows {
        let key = format!("record-{k:08}").into_bytes();
        by_shard[shard_for(&key, 8)].push((key, flip(vec![k as u8; 32])));
    }
    // One record far past the rest: what reading it back holds is its own.
    by_shard[shard_for(b"record-large", 8)]
        .push((b"record-large".to_vec(), flip(vec![7; LARGE_RECORD])));
    // Keys far wider than the rest, enough of them on shard-0 to fill a
    // window while their records are read: the read is the window's too.
    // Anonymous: their first sixteen bytes are zero.
    let wide = (0u32..).map(|i| {
        let mut k = vec![0u8; 16];
        k.extend(format!("wide-{i:04}").bytes());
        k.resize(WIDE_KEY, b'w');
        k
    });
    for k in wide
        .filter(|k| shard_for(k, 8) == 0 && shard_for(&k[16..], 8) == 0)
        .take(WIDE_KEYS)
    {
        by_shard[0].push((k, flip(vec![1; 8])));
    }
    for (s, records) in by_shard.iter().enumerate() {
        crate::convert::test_store::put(src, s, records).await;
    }
}

/// Under `SKEG_TEST_SITE_TRACE=<phase>`, the site trace opened for that
/// phase of the gate: every allocating site, printed when it closes.
fn site_traced(phase: &str) -> bool {
    let on = std::env::var("SKEG_TEST_SITE_TRACE").is_ok_and(|p| p == phase);
    if on {
        crate::counting_allocator::site_trace::open();
    }
    on
}

/// The source stores opened since [`source_kv::watched::reset`]: how many,
/// the most at once, the most an open passed its admission, a store held
/// past its index's credit, a store held, and a closed one left.
fn source_stores() -> String {
    use std::sync::atomic::Ordering::Acquire;

    use crate::convert::source_kv::watched as w;
    format!(
        "source_opens={} source_live_most={} source_open_over={} source_held_over={} source_held_most={} source_left_most={}",
        w::OPENS.load(Acquire),
        w::LIVE_MOST.load(Acquire),
        w::OPEN_OVER.load(Acquire),
        w::HELD_OVER.load(Acquire),
        w::HELD_MOST.load(Acquire),
        w::LEFT_MOST.load(Acquire)
    )
}

/// In the child: the destination open on a governor of its own, its
/// enumeration on a fresh budget under a process watch, from the first
/// window to the drain. What a whole read holds, measured the same way,
/// beside it.
fn measure_verification(scale: u64) {
    use crate::counting_allocator::{
        ProcessWatch, process_live_bytes, process_peak_bytes, process_reset_peak,
        process_reset_work_peak, process_work_bytes, process_work_peak_bytes,
    };
    // Every sort spilled at any scale: what is held is the windows' and
    // the sorts' credit, never the records. One charge at both scales: the
    // least that merges runs of the widest keys.
    let small = &crate::convert::classify::SMALL_SORT;
    let sort = crate::convert::spill::least_charge(WIDE_KEY as u64)
        .unwrap()
        .max(small.load(std::sync::atomic::Ordering::Acquire));
    small.store(sort, std::sync::atomic::Ordering::Release);
    crate::convert::classify::SMALL_SORTS.store(true, std::sync::atomic::Ordering::Release);
    // What a test notes and keeps for the process (each source file opened,
    // each worker's loop and log) is no memory of the verification.
    crate::shard::TEST_REGISTRIES.store(false, std::sync::atomic::Ordering::Relaxed);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    crate::convert::unrecorded(|| {
        rt.block_on(async {
        let root = tempfile::TempDir::new().unwrap();
        let (_dest, to, content, kv) = scaled(scale, root.path()).await;
        drop(content);
        let locks = lock_reopened(&root.path().join("src")).unwrap();
        let altered = root.path().join("src-altered");
        scaled_source(scale, &altered, true).await;
        let locks_altered = lock_reopened(&altered).unwrap();
        let scratch = root.path().to_path_buf();
        // The reopen itself, on a budget of its own: what it allocates
        // against what it was admitted for, to its close.
        let reopen = {
            // A first open outside the measure: whatever a first use sets up.
            let warm = crate::convert::budget::Budget::new(1 << 30).unwrap();
            let (s, open) = open_destination(&to, 8, true, &warm).await.unwrap();
            s.shutdown().await.unwrap();
            drop((s, open, warm));
            let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
            let before = process_live_bytes();
            process_reset_peak();
            let traced = std::env::var_os("SKEG_TEST_DEFICIT_TRACE_REOPEN").is_some();
            if traced {
                crate::counting_allocator::deficit_trace::arm();
            }
            let sites = site_traced("reopen");
            let watch = ProcessWatch::arm(&budget.governor());
            let (s, open) = open_destination(&to, 8, true, &budget).await.unwrap();
            s.shutdown().await.unwrap();
            drop((s, open));
            let seen = watch.finish();
            if sites {
                crate::counting_allocator::site_trace::close("reopen");
            }
            if traced {
                crate::counting_allocator::deficit_trace::print();
            }
            (seen.deficit, budget.peak(), process_peak_bytes() - before, process_live_bytes() - before)
        };
        let s = ShardSet::open_for_conversion(&to, 8, true, crate::memory::MemoryGovernor::unlimited_for_tests()).unwrap();
        // A first pass outside the measure: whatever a first use sets up.
        let warm = crate::convert::budget::Budget::new(1 << 30).unwrap();
        let mut wrong = crate::convert::diagnostics::Diagnostics::new(&warm).unwrap();
        verify_open_streamed(&s, &locks, &scratch, 8, PrefixedKeys::Undeclared, &warm, &mut wrong).await.unwrap();
        assert!(wrong.is_empty());
        drop(wrong);
        drop(warm);
        let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
        let before = process_live_bytes();
        process_reset_peak();
        let traced = std::env::var_os("SKEG_TEST_DEFICIT_TRACE").is_some();
        if traced {
            crate::counting_allocator::deficit_trace::arm();
        }
        let spilled = crate::convert::spill::RUNS_SPILLED.load(std::sync::atomic::Ordering::Relaxed);
        let sites = site_traced("enumeration");
        crate::convert::source_kv::watched::reset();
        let work_before = process_work_bytes();
        process_reset_work_peak();
        let watch = ProcessWatch::arm(&budget.governor());
        let mut wrong = crate::convert::diagnostics::Diagnostics::new(&budget).unwrap();
        verify_open_streamed(&s, &locks, &scratch, 8, PrefixedKeys::Undeclared, &budget, &mut wrong).await.unwrap();
        let seen = watch.finish();
        let work = process_work_peak_bytes() - work_before;
        let sources = source_stores();
        if sites {
            crate::counting_allocator::site_trace::close("enumeration");
        }
        let spilled = crate::convert::spill::RUNS_SPILLED.load(std::sync::atomic::Ordering::Relaxed) - spilled;
        if traced {
            crate::counting_allocator::deficit_trace::print();
        }
        let (peak, after) = (process_peak_bytes() - before, process_live_bytes() - before);
        assert!(wrong.is_empty(), "{wrong:?}");
        // Cut after a prefix of shard-3's walk: by a read error, and by the
        // engine's refusal. Within the credit while it ran, and nothing kept.
        let mut cut = Vec::new();
        for fp in [VerifyEnumerationError, VerifyEnumerationRefused] {
            let armed = Armed::new(fp, format!("{}:{}", to.join("shard-3").display(), 40 * scale));
            let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
            let before = process_live_bytes();
            if traced {
                crate::counting_allocator::deficit_trace::arm();
            }
            let sites = site_traced(&format!("{fp:?}"));
            let watch = ProcessWatch::arm(&budget.governor());
            let mut wrong = crate::convert::diagnostics::Diagnostics::new(&budget).unwrap();
            let r = verify_open_streamed(&s, &locks, &scratch, 8, PrefixedKeys::Undeclared, &budget, &mut wrong).await;
            drop(wrong);
            let seen = watch.finish();
            if sites {
                crate::counting_allocator::site_trace::close(&format!("{fp:?}"));
            }
            if traced {
                crate::counting_allocator::deficit_trace::print();
            }
            assert!(armed.fired() && r.is_err(), "{fp:?}: {r:?}");
            // The error the run returns is made inside and handed out past
            // the credit: what dropping it frees is the most a cut may leave
            // past the credit.
            let holding = process_live_bytes();
            drop(r);
            let error = holding - process_live_bytes();
            cut.push((seen.deficit, process_live_bytes() - before, error));
        }
        // A destination unlike its source on every record: each record not
        // a row's payload reads back different. Every finding counted, the
        // first kept, all within the credit, the heap not growing with the
        // findings.
        let mismatch = {
            let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
            let before = process_live_bytes();
            process_reset_peak();
            let traced = std::env::var_os("SKEG_TEST_DEFICIT_TRACE_MISMATCH").is_some();
            if traced {
                crate::counting_allocator::deficit_trace::arm();
            }
            let sites = site_traced("mismatch");
            let work_before = process_work_bytes();
            process_reset_work_peak();
            let watch = ProcessWatch::arm(&budget.governor());
            let mut wrong = crate::convert::diagnostics::Diagnostics::new(&budget).unwrap();
            verify_open_streamed(&s, &locks_altered, &scratch, 8, PrefixedKeys::Undeclared, &budget, &mut wrong).await.unwrap();
            let (total, kept) = (wrong.total(), wrong.examples().len());
            drop(wrong);
            let seen = watch.finish();
            let work = process_work_peak_bytes() - work_before;
            if sites {
                crate::counting_allocator::site_trace::close("mismatch");
            }
            if traced {
                crate::counting_allocator::deficit_trace::print();
            }
            (seen.deficit, process_peak_bytes() - before, total, kept, work)
        };
        let before = process_live_bytes();
        process_reset_peak();
        let whole = s.contents().await.unwrap();
        let contents_peak = process_peak_bytes() - before;
        drop(whole);
        s.shutdown().await.unwrap();
        println!(
            "VERIFY-MEMORY scale={scale} deficit={} credit_peak={} heap_peak={peak} heap_after={after} contents_peak={contents_peak} error_deficit={} error_after={} error_held={} refused_deficit={} refused_after={} refused_held={} reopen_deficit={} reopen_credit={} reopen_heap={} reopen_after={} mismatch_deficit={} mismatch_heap={} mismatch_total={} mismatch_kept={} records={} sort={sort} spilled={spilled} work={work} mismatch_work={} {sources}",
            seen.deficit,
            budget.peak(),
            cut[0].0,
            cut[0].1,
            cut[0].2,
            cut[1].0,
            cut[1].1,
            cut[1].2,
            reopen.0,
            reopen.1,
            reopen.2,
            reopen.3,
            mismatch.0,
            mismatch.1,
            mismatch.2,
            mismatch.3,
            scaled_records(scale),
            mismatch.4
        );
        drop(kv);
    })
    });
}

fn measured(scale: u64) -> BTreeMap<String, i64> {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["convert::copy::verify_fault_tests::the_verifications_memory_is_its_window_at_any_scale", "--exact", "--include-ignored", "--nocapture", "--test-threads=1"])
        .env(MEMORY_CHILD, scale.to_string())
        .env("SKEG_RERANK_CACHE_MB", "0")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "scale {scale}: the child failed\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let line = stdout
        .lines()
        .find_map(|l| l.split_once("VERIFY-MEMORY ").map(|(_, m)| m.to_owned()))
        .unwrap_or_else(|| panic!("scale {scale}: no measure\n{stdout}"));
    eprintln!("VERIFY-MEMORY {line}");
    line.split(' ')
        .map(|f| f.split_once('=').unwrap())
        .map(|(k, v)| (k.to_owned(), v.parse().unwrap()))
        .collect()
}

/// The verification's memory, measured outside the ledger, at one and ten
/// times the destination. The whole run holds no more than its credit at
/// any allocation (the watch's deficit) and gives it back at the drain; its
/// heap includes one source shard's store at a time, admitted before it
/// opens, which grows with the source. Apart from it, measured with the
/// store's bytes set aside at every allocation, the workspace (windows,
/// sorts, buffers) peaks at a size that does not grow with the destination.
/// Each store opens within what it was admitted for, holds no more than its
/// index's credit, one at a time, and leaves nothing once closed. A whole
/// read grows with the destination. The reopen before it, on a budget of
/// its own, allocates nothing past what it was admitted for, its indexes
/// and key index included, to its close.
#[test]
#[ignore = "integral memory gate of the verification, measured in a child process; run serially: cargo test -p skeg-server --features failpoints --lib convert::copy::verify_fault_tests::the_verifications_memory_is_its_window_at_any_scale -- --exact --include-ignored --nocapture --test-threads=1"]
fn the_verifications_memory_is_its_window_at_any_scale() {
    if let Some(scale) = std::env::var_os(MEMORY_CHILD) {
        measure_verification(scale.to_str().unwrap().parse().unwrap());
        return;
    }
    let (one, ten) = (measured(1), measured(10));
    assert_eq!(
        one["sort"], ten["sort"],
        "the sorts' charge differs between the scales"
    );
    for m in [&one, &ten] {
        assert!(
            m["spilled"] > 0,
            "the enumeration's sorts held their records, no run spilled: {m:?}"
        );
        assert!(m["source_opens"] > 0, "no source store watched: {m:?}");
        assert_eq!(
            m["source_live_most"], 1,
            "source stores open together: {m:?}"
        );
        assert!(
            m["source_open_over"] <= 0,
            "a source store's open past what it was admitted for: {m:?}"
        );
        assert!(
            m["source_held_over"] <= 0,
            "a source store holds past its index's credit: {m:?}"
        );
        assert!(
            m["source_left_most"] <= 64 << 10,
            "a source store left its bytes once closed: {m:?}"
        );
        assert_eq!(
            m["deficit"], 0,
            "an allocation past the window's credit: {m:?}"
        );
        assert_eq!(
            m["reopen_deficit"], 0,
            "the reopen allocates past what it was admitted for: {m:?}"
        );
        assert!(
            m["reopen_after"] <= 64 << 10,
            "held after the reopen closed: {m:?}"
        );
        assert_eq!(
            m["mismatch_deficit"], 0,
            "findings held past their charge: {m:?}"
        );
        assert_eq!(
            m["mismatch_total"], m["records"],
            "every finding counted: {m:?}"
        );
        assert!(
            m["mismatch_kept"] as usize <= crate::convert::diagnostics::EXAMPLES,
            "more examples kept than the charge's: {m:?}"
        );
        assert!(m["heap_after"] <= 64 << 10, "held after the drain: {m:?}");
        for cut in ["error", "refused"] {
            assert!(
                m[&format!("{cut}_deficit")] <= m[&format!("{cut}_held")],
                "{cut} after a prefix: past the credit beyond the error returned: {m:?}"
            );
            assert!(
                m[&format!("{cut}_after")] <= 64 << 10,
                "{cut} after a prefix: held after: {m:?}"
            );
        }
    }
    assert!(
        ten["work"] - one["work"] <= 64 << 10,
        "the verification's workspace grows with the destination: {one:?} {ten:?}"
    );
    assert!(
        ten["mismatch_work"] - one["mismatch_work"] <= 64 << 10,
        "the findings' workspace grows with their number: {one:?} {ten:?}"
    );
    // For contrast, the whole read grows by many windows' worth.
    assert!(
        ten["contents_peak"] - one["contents_peak"] > 16 * (64 << 10),
        "the whole read, for contrast, should grow: {one:?} {ten:?}"
    );
}

/// Until `budget` holds `bytes`, or panic after a few seconds: a credit the
/// shard gives back once its task is reaped, after the answer.
async fn settles(budget: &crate::convert::budget::Budget, bytes: u64) {
    for _ in 0..500 {
        if budget.reserved() == bytes {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("the budget holds {}, not {bytes}", budget.reserved());
}

const PAYLOAD: usize = 128 << 10;

/// A destination whose shard-0 holds two rows, the first with a
/// [`PAYLOAD`]-byte payload: its first window carries it.
async fn payload_on_shard_0(
    root: &std::path::Path,
) -> (
    std::path::PathBuf,
    SourceContent,
    BTreeMap<Vec<u8>, Vec<u8>>,
) {
    let src = root.join("src");
    let mut on_0 = (0u64..).filter(|id| shard_for(&id.to_le_bytes(), 8) == 0);
    let (id, second) = (on_0.next().unwrap(), on_0.next().unwrap());
    let mut shards = vec![Vec::new(); 8];
    shards[0].push((id, vec![0.5f32, 0.25, 0.125, 1.0]));
    shards[0].push((second, vec![0.25f32, 0.5, 1.0, 0.125]));
    crate::convert::test_store::write(
        &src,
        8,
        &[crate::convert::test_store::Index {
            name: "docs",
            dim: 4,
            shards,
        }],
    );
    crate::convert::test_store::ensure_logs(&src, 8).await;
    crate::convert::test_store::put(
        &src,
        0,
        &[(
            crate::convert::test_store::payload_key("docs", id),
            vec![0x5a; PAYLOAD],
        )],
    )
    .await;
    let to = root.join("converted");
    let locks = lock_reopened(&src).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let budget = crate::convert::budget::test_budget();
    let content = read_source(&locks, &budget, scratch.path())
        .await
        .unwrap()
        .unwrap();
    let (kv, _) = destination_kv(&content, PrefixedKeys::Undeclared).unwrap();
    write(&locks, &dest, 8, &budget, PrefixedKeys::Undeclared, &|_| {
        true
    })
    .await
    .unwrap();
    (to, content, kv)
}

/// A window's data are the window's, not its caller's: a verification
/// given up while a shard holds a window it built leaves that window's
/// credit reserved until the shard lets the window go.
#[tokio::test(flavor = "multi_thread")]
async fn a_windows_credit_outlives_a_caller_that_gave_up() {
    use crate::failpoint::PlacementFailpoint::WindowBuilt;
    use crate::failpoint::{fired_gate_at, wait_reached};
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let root = tempfile::TempDir::new().unwrap();
    let (to, _content, _kv) = payload_on_shard_0(root.path()).await;
    let locks = lock_reopened(&root.path().join("src")).unwrap();
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let (s, open) = open_destination(&to, 8, true, &budget).await.unwrap();
    let before = budget.reserved();
    let key = to.join("shard-0").display().to_string();
    let gate = Gate::arm(WindowBuilt, key.clone());
    let caller = tokio::spawn({
        let (s, budget, scratch) = (s.clone(), budget.clone(), root.path().to_path_buf());
        async move {
            let mut wrong = crate::convert::diagnostics::Diagnostics::new(&budget).unwrap();
            verify_open_streamed(
                &s,
                &locks,
                &scratch,
                8,
                PrefixedKeys::Undeclared,
                &budget,
                &mut wrong,
            )
            .await
        }
    });
    wait_reached(WindowBuilt, &key).await;
    caller.abort();
    assert!(caller.await.unwrap_err().is_cancelled());
    assert!(fired_gate_at(WindowBuilt, &key));
    assert!(
        budget.reserved() >= before + PAYLOAD as u64,
        "the window's credit left with its caller while the shard held the window: {} held, {before} before",
        budget.reserved()
    );
    drop(gate);
    settles(&budget, before).await;
    s.shutdown().await.unwrap();
    drop((s, open));
}

/// The answer carries the window's credit: the shard's task reaped (and the
/// request's part of the credit with it), the window its caller holds is
/// still covered; dropped, the credit goes with it.
#[tokio::test(flavor = "multi_thread")]
async fn an_answered_window_holds_its_credit_until_it_is_dropped() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let root = tempfile::TempDir::new().unwrap();
    let (to, _content, _kv) = payload_on_shard_0(root.path()).await;
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let (s, open) = open_destination(&to, 8, true, &budget).await.unwrap();
    let before = budget.reserved();
    let asked = crate::shard::window_bytes(window_records(), WINDOW_BYTES).unwrap()
        + crate::shard::request_bytes();
    let credit = budget.charge("a window", asked).unwrap().into_reservation();
    let window = s
        .contents_window(
            0,
            crate::shard::Cursor::start(),
            window_records(),
            WINDOW_BYTES,
            credit,
        )
        .await
        .unwrap();
    assert!(
        window.records.iter().any(|r| r.heap_bytes() >= PAYLOAD),
        "the payload in the first window"
    );
    // The shard's task reaped, its request's part with it: what is held is
    // the window's.
    settles(&budget, before + asked - crate::shard::request_bytes()).await;
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert_eq!(
        budget.reserved(),
        before + asked - crate::shard::request_bytes(),
        "the window's credit went while its caller held it"
    );
    drop(window);
    assert_eq!(
        budget.reserved(),
        before,
        "the window dropped, its credit kept"
    );
    s.shutdown().await.unwrap();
    drop((s, open));
}

/// A record read back is the read's, not its caller's: a caller given up
/// while the shard holds the answer leaves the read's credit reserved until
/// the shard lets the answer go, the request's part until its task is reaped.
#[tokio::test(flavor = "multi_thread")]
async fn a_reads_credit_outlives_a_caller_that_gave_up() {
    use crate::failpoint::PlacementFailpoint::ReadAnswered;
    use crate::failpoint::{fired_gate_at, wait_reached};
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let root = tempfile::TempDir::new().unwrap();
    let (to, content, _kv) = payload_on_shard_0(root.path()).await;
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let (s, open) = open_destination(&to, 8, true, &budget).await.unwrap();
    let before = budget.reserved();
    let id = *content.indexes["docs"].rows.keys().next().unwrap();
    let asked = (64 << 10) + crate::shard::request_bytes();
    let key = to.join("shard-0").display().to_string();
    let gate = Gate::arm(ReadAnswered, key.clone());
    let caller = tokio::spawn({
        let (s, budget) = (s.clone(), budget.clone());
        async move {
            let credit = budget
                .charge("a record read back", asked)
                .unwrap()
                .into_reservation();
            s.vget_answered("docs", id, credit).await.map(drop)
        }
    });
    wait_reached(ReadAnswered, &key).await;
    caller.abort();
    assert!(caller.await.unwrap_err().is_cancelled());
    assert!(fired_gate_at(ReadAnswered, &key));
    // The task the shard holds the answer in is not reaped yet: its own
    // credit is held beside the read's.
    let task = crate::shard::request_task_credit();
    assert!(task > 0, "no task credit measured");
    assert_eq!(
        budget.reserved(),
        before + asked + task,
        "the read's credit left with its caller while the shard held the answer"
    );
    drop(gate);
    settles(&budget, before).await;
    s.shutdown().await.unwrap();
    drop((s, open));
}

const FILES_CHILD: &str = "SKEG_TEST_VERIFY_FILES";

/// In the child: the current index of `store-0.8pre-mixed` converted, then
/// grown by `scale` thousand rows the source does not hold, read back by the
/// independent reader under a process watch, its sorts small enough to
/// spill at any scale: what reading and replaying each index of each shard
/// allocates against its credit. The rows grown are findings, counted within
/// their own charge.
fn measure_files(scale: u64) {
    use crate::counting_allocator::{
        ProcessWatch, process_live_bytes, process_peak_bytes, process_reset_peak,
    };
    crate::convert::classify::SMALL_SORTS.store(true, std::sync::atomic::Ordering::Release);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let d = tempfile::TempDir::new().unwrap();
        let tgz = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store-0.8pre-mixed.tgz");
        assert!(std::process::Command::new("tar").arg("-xzf").arg(tgz).arg("-C").arg(d.path()).status().unwrap().success());
        let src = d.path().join("M-ab").join("data");
        let out = tempfile::TempDir::new().unwrap();
        let to = out.path().join("converted");
        let locks = lock_source(&src).unwrap();
        let n = locks.shards().len();
        let dest = create_destination(&locks, &to).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let budget = crate::convert::budget::test_budget();
        let content = read_source(&locks, &budget, scratch.path()).await.unwrap().unwrap();
        write(&locks, &dest, n, &budget, PrefixedKeys::Undeclared, &|_| true).await.unwrap();
        let (name, ix) = content.indexes.iter().find(|(_, ix)| ix.generation != 0).expect("a current index");
        {
            let g = crate::memory::MemoryGovernor::unlimited_for_tests();
            let s = ShardSet::open_for_conversion(&to, n, false, g.clone()).unwrap();
            for id in (1u64 << 40)..(1u64 << 40) + scale * 1000 {
                let row = vec![0.5f32; ix.dim as usize];
                s.vset_converted(name, id, row, index_tenant(name).unwrap_or(0), Some(1), None, g.try_reserve(1 << 20).unwrap()).await.unwrap();
            }
            s.shutdown().await.unwrap();
        }
        // A first read outside the measure: whatever a first use sets up.
        let warm = crate::convert::budget::Budget::new(1 << 30).unwrap();
        let mut wrong = crate::convert::diagnostics::Diagnostics::new(&warm).unwrap();
        files_alone(&locks, &dest, &warm, &mut wrong).unwrap();
        drop((wrong, warm));
        let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
        let before = process_live_bytes();
        process_reset_peak();
        let traced = std::env::var_os("SKEG_TEST_DEFICIT_TRACE").is_some();
        if traced {
            crate::counting_allocator::deficit_trace::arm();
        }
        let watch = ProcessWatch::arm(&budget.governor());
        let mut wrong = crate::convert::diagnostics::Diagnostics::new(&budget).unwrap();
        crate::convert::unrecorded(|| files_alone(&locks, &dest, &budget, &mut wrong)).unwrap();
        let total = wrong.total();
        drop(wrong);
        let seen = watch.finish();
        if traced {
            crate::counting_allocator::deficit_trace::print();
        }
        println!(
            "VERIFY-FILES scale={scale} deficit={} credit_peak={} heap_peak={} heap_after={} total={total} grown={}",
            seen.deficit,
            budget.peak(),
            process_peak_bytes() - before,
            process_live_bytes() - before,
            scale * 1000
        );
    });
}

fn measured_files(scale: u64) -> BTreeMap<String, i64> {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "convert::copy::verify_fault_tests::the_files_replay_holds_its_credit_at_any_scale",
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FILES_CHILD, scale.to_string())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "scale {scale}: the child failed\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let line = stdout
        .lines()
        .find_map(|l| l.split_once("VERIFY-FILES ").map(|(_, m)| m.to_owned()))
        .unwrap_or_else(|| panic!("scale {scale}: no measure\n{stdout}"));
    eprintln!("VERIFY-FILES {line}");
    line.split(' ')
        .map(|f| f.split_once('=').unwrap())
        .map(|(k, v)| (k.to_owned(), v.parse().unwrap()))
        .collect()
}

/// The independent reader's pass over the destination's files, measured
/// outside the ledger: at one and ten times the rows, nothing it allocates
/// is past its credit, every finding is counted, and the heap it adds peaks
/// at a size that does not grow with the rows of an index.
#[test]
#[ignore = "integral memory gate of the files' replay, measured in a child process; run serially: cargo test -p skeg-server --features failpoints --lib convert::copy::verify_fault_tests::the_files_replay_holds_its_credit_at_any_scale -- --exact --include-ignored --nocapture --test-threads=1"]
fn the_files_replay_holds_its_credit_at_any_scale() {
    if let Some(scale) = std::env::var_os(FILES_CHILD) {
        measure_files(scale.to_str().unwrap().parse().unwrap());
        return;
    }
    let (one, ten) = (measured_files(1), measured_files(10));
    for m in [&one, &ten] {
        assert_eq!(
            m["deficit"], 0,
            "the replay allocates past what it was admitted for: {m:?}"
        );
        // The rows grown read back as their index's count, not row by row:
        // each row of the source is read back from the source's side.
        assert!(m["total"] >= 1, "the rows grown not found: {m:?}");
        assert!(m["heap_after"] <= 64 << 10, "held after the read: {m:?}");
    }
    assert!(
        ten["heap_peak"] - one["heap_peak"] <= 64 << 10,
        "the replay's heap grows with the rows: {one:?} {ten:?}"
    );
}

/// The walk answers windows over one state of the shard: a write between two
/// windows, to the keys or to an index's rows, ends it with an error, never
/// a window over two states. A verification's destination is frozen; this is
/// what the walk does if it is not.
#[tokio::test(flavor = "multi_thread")]
async fn a_destination_written_between_windows_ends_the_walk() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let root = tempfile::TempDir::new().unwrap();
    let (to, content, _kv) = payload_on_shard_0(root.path()).await;
    let g = crate::memory::MemoryGovernor::unlimited_for_tests();
    let s = ShardSet::open_for_conversion(&to, 8, false, g.clone()).unwrap();
    let credit = || {
        g.try_reserve(
            crate::shard::window_bytes(1, WINDOW_BYTES).unwrap() + crate::shard::request_bytes(),
        )
        .unwrap()
    };
    let (name, ix) = content.indexes.iter().next().unwrap();
    // A second key on shard-0, beside its payload blob: a keys' walk with a
    // window between two of them.
    s.set_converted_on(
        0,
        Bytes::from_static(b"a-second-key"),
        Bytes::from_static(b"x"),
    )
    .await
    .unwrap();
    for (what, phase) in [("rows", "Rows"), ("keys", "Keys")] {
        // One record at a time, to the first cursor inside `phase` that has
        // read the state it walks.
        let mut cursor = crate::shard::Cursor::start();
        loop {
            let w = s
                .contents_window(0, cursor.clone(), 1, WINDOW_BYTES, credit())
                .await
                .unwrap();
            match w.next {
                crate::shard::Next::More(c) => cursor = c,
                other => panic!("{what}: the walk ended before its {phase}: {other:?}"),
            }
            let at = format!("{:?}", cursor.phase);
            if at.starts_with(phase) && at.contains("Some(") {
                break;
            }
        }
        if what == "rows" {
            s.vset_converted_on(0, name, 1 << 40, vec![0.5; ix.dim as usize], Some(1), None)
                .await
                .unwrap();
        } else {
            s.set_converted_on(
                0,
                Bytes::from_static(b"written-between-windows"),
                Bytes::from_static(b"x"),
            )
            .await
            .unwrap();
        }
        match s
            .contents_window(0, cursor.clone(), 1, WINDOW_BYTES, credit())
            .await
        {
            Err(crate::shard::ShardError::Storage(e)) => {
                assert!(e.contains("changed during its verification"), "{what}: {e}")
            }
            Err(e) => panic!("{what}: not the walk's refusal: {e:?}"),
            Ok(w) => panic!("{what}: a window over two states: {w:?}"),
        }
    }
    s.shutdown().await.unwrap();
}

/// A verification given up as a whole while a shard holds a window it built:
/// the open destination's charge stays whole until its shards are joined -
/// the others' own reservations go as they exit - then every byte of credit
/// comes back, and the destination is not published.
#[tokio::test(flavor = "multi_thread")]
async fn a_verification_given_up_keeps_its_credit_with_what_it_opened() {
    use crate::failpoint::PlacementFailpoint::WindowBuilt;
    use crate::failpoint::{fired_gate_at, wait_reached};
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    write(
        &locks,
        &dest,
        8,
        &crate::convert::budget::test_budget(),
        PrefixedKeys::Undeclared,
        &|_| true,
    )
    .await
    .unwrap();
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let before = budget.reserved();
    // The charge opening the destination to verify it keeps.
    let opened = {
        let (s, open) = open_destination(&to, 8, true, &budget).await.unwrap();
        let opened = open.bytes();
        s.shutdown().await.unwrap();
        drop((s, open));
        opened
    };
    settles(&budget, before).await;
    let key = to.join("shard-0").display().to_string();
    let gate = Gate::arm(WindowBuilt, key.clone());
    let caller = tokio::spawn({
        let budget = budget.clone();
        async move {
            verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &budget)
                .await
                .map(drop)
        }
    });
    wait_reached(WindowBuilt, &key).await;
    caller.abort();
    // The caller's drop waits on the shard it holds: given time to let go of
    // what it would, not awaited.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    assert!(fired_gate_at(WindowBuilt, &key));
    assert!(
        budget.reserved() >= before + opened,
        "the open destination's charge left with its caller while a shard held it: {} held, a charge of {opened}",
        budget.reserved() - before
    );
    drop(gate);
    assert!(caller.await.unwrap_err().is_cancelled());
    settles(&budget, before).await;
    assert!(
        to.join(crate::conversion_marker::CONVERTING).exists(),
        "a verification given up published its destination"
    );
}

/// A destination record the verification cannot read is never the end of
/// its shard's keys: a key the source does not hold, written after a record
/// made unreadable, ends the verification with an error, not a verdict that
/// never saw it.
#[tokio::test(flavor = "multi_thread")]
async fn an_unreadable_record_never_hides_the_keys_after_it() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = unpack("store-0.7.2.tgz");
    let out = tempfile::TempDir::new().unwrap();
    let to = out.path().join("converted");
    let locks = lock_source(&src.path().join("data")).unwrap();
    let dest = create_destination(&locks, &to).unwrap();
    let budget = crate::convert::budget::test_budget();
    write(&locks, &dest, 8, &budget, PrefixedKeys::Undeclared, &|_| {
        true
    })
    .await
    .unwrap();
    // A key the source does not hold, its first record dead behind its
    // second, both covered by the snapshot the destination reopens from.
    let s = ShardSet::open_for_conversion(
        &to,
        8,
        false,
        crate::memory::MemoryGovernor::unlimited_for_tests(),
    )
    .unwrap();
    s.set_converted_on(
        0,
        Bytes::from_static(b"zz-extra"),
        Bytes::from_static(b"first-record"),
    )
    .await
    .unwrap();
    s.set_converted_on(
        0,
        Bytes::from_static(b"zz-extra"),
        Bytes::from_static(b"second"),
    )
    .await
    .unwrap();
    s.write_snapshot_and_payload_indexes().await;
    s.shutdown().await.unwrap();
    drop(s);
    assert!(
        !verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &budget)
            .await
            .unwrap()
            .is_empty(),
        "the extra key, readable, is a finding"
    );
    // Its dead record made unreadable.
    let dead = b"zz-extrafirst-record";
    let mut hit = None;
    for e in std::fs::read_dir(to.join("shard-0")).unwrap() {
        let path = e.unwrap().path();
        if path.extension().is_some_and(|x| x == "seg") {
            let bytes = std::fs::read(&path).unwrap();
            if let Some(at) = bytes.windows(dead.len()).position(|w| w == dead) {
                hit = Some((path, at + b"zz-extra".len()));
            }
        }
    }
    let (path, at) = hit.expect("the dead record on shard-0");
    std::os::unix::fs::FileExt::write_all_at(
        &std::fs::OpenOptions::new().write(true).open(&path).unwrap(),
        b"X",
        at as u64,
    )
    .unwrap();
    match verify_streamed(&locks, &dest, 8, PrefixedKeys::Undeclared, &budget).await {
        Err(_) => {}
        Ok(wrong) => panic!(
            "a verdict past an unreadable record, {} findings",
            if wrong.is_empty() { "no" } else { "some" }
        ),
    }
}

/// Reopened to verify, a destination's indexes keep the promise their
/// files bound before they loaded, not what they came to hold: the budget
/// holds the open's own credit, every index's bound and the table of its one
/// tenant, until the close.
#[tokio::test(flavor = "multi_thread")]
async fn a_reopened_index_holds_what_its_files_bound() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let root = tempfile::TempDir::new().unwrap();
    let (to, _, _) = payload_on_shard_0(root.path()).await;
    let bound: u64 = (0..8)
        .map(|at| indexes_bound(&to.join(format!("shard-{at}"))).unwrap())
        .sum();
    assert!(bound > 0, "an index to admit");
    let budget = crate::convert::budget::Budget::new(1 << 30).unwrap();
    let (s, open) = open_destination(&to, 8, true, &budget).await.unwrap();
    // Four slots of a tenant's id, its bytes and a control byte, and a group's
    // worth of control bytes past them.
    let table = (4 * (std::mem::size_of::<(u128, u64)>() + 1) + 16) as u64;
    assert_eq!(
        budget.reserved(),
        open.bytes() + bound + table,
        "the open's {}, the indexes' {bound} and the table's {table}",
        open.bytes()
    );
    s.shutdown().await.unwrap();
    drop((s, open));
    assert_eq!(budget.reserved(), 0);
}
