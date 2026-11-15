// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The source's value logs verified as the conversion holds them: beneath
//! each shard's directory as locked, nothing waited on, and what the
//! verification holds charged before it is made - the same whatever the
//! history, every ask for credit it makes refusable and refused cleanly.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use super::*;
use crate::convert::classify::{Kept, classify};
use crate::convert::diagnostics::Diagnostics;
use crate::convert::{create_destination, lock_reopened, test_store};
use crate::shard::shard_for;

const N: usize = 2;

/// Keys of a kilobyte on their shards, each written `rounds` times, a snapshot taken
/// after: the same store but for its history.
async fn source(rounds: usize) -> tempfile::TempDir {
    let src = tempfile::TempDir::new().unwrap();
    test_store::ensure_logs(src.path(), N).await;
    for s in 0..N {
        let v = skeg_core::vlog::VLog::open(&src.path().join(format!("shard-{s}")))
            .await
            .unwrap();
        for r in 0..rounds {
            for i in 0..100u32 {
                // Long keys: what the verification compares, never holds.
                let k = format!("key-{i:-<1000}").into_bytes();
                if shard_for(&k, N) == s {
                    v.set(&k, &[r as u8; 64], skeg_core::Durability::Kernel)
                        .await
                        .unwrap();
                }
            }
        }
        v.write_snapshot().await.unwrap();
        v.flush().await.unwrap();
    }
    src
}

/// Every file beneath `root`, by path, with its bytes.
fn files(root: &Path) -> BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut all = BTreeMap::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let e = e.unwrap();
            let t = e.file_type().unwrap();
            if t.is_dir() {
                dirs.push(e.path());
            } else if t.is_file() {
                all.insert(
                    e.path().strip_prefix(root).unwrap().to_path_buf(),
                    std::fs::read(e.path()).unwrap(),
                );
            } else {
                all.insert(
                    e.path().strip_prefix(root).unwrap().to_path_buf(),
                    Vec::new(),
                );
            }
        }
    }
    all
}

/// The source classified with no index: every shard verified and its keys
/// read.
async fn classified(root: &Path, budget: &Budget) -> io::Result<bool> {
    let locks = lock_reopened(root).unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    classified_held(&locks, scratch.path(), budget).await
}

/// [`classified`] of a source locked already: the locks and the scratch
/// directory are the run's, made before its budget.
async fn classified_held(
    locks: &crate::convert::SourceLocks,
    scratch: &Path,
    budget: &Budget,
) -> io::Result<bool> {
    let (indexes, routed, copies) = (BTreeMap::new(), Default::default(), BTreeMap::new());
    classified_kept(
        locks,
        &Kept {
            indexes: &indexes,
            routed: &routed,
            copies: &copies,
        },
        scratch,
        budget,
    )
    .await
}

/// [`classified_held`] against the rows `kept`: whether nothing is left
/// undecided.
async fn classified_kept(
    locks: &crate::convert::SourceLocks,
    kept: &Kept<'_>,
    scratch: &Path,
    budget: &Budget,
) -> io::Result<bool> {
    let mut diagnostics = Diagnostics::new(budget).map_err(io::Error::other)?;
    classify(locks, kept, budget, scratch, &mut diagnostics).await?;
    Ok(diagnostics.is_empty())
}

fn refusal(e: &io::Error) -> Option<&Refusal> {
    e.get_ref().and_then(|i| i.downcast_ref::<Refusal>())
}

/// What a shard holds replaced once the source is locked - a FIFO, a link -
/// is an error, never a wait; the shard's directory replaced is not seen at
/// all, the one held read. Never a verdict on a replacement, the source as
/// it was.
#[test]
fn a_shard_replaced_after_the_locks_is_an_error_not_a_wait() {
    type Replace = fn(&Path);
    // `None`: an error; otherwise whether the shard read is intact.
    type Expected = Option<bool>;
    fn fifo(at: &Path) {
        std::fs::remove_file(at).unwrap();
        assert!(
            std::process::Command::new("mkfifo")
                .arg(at)
                .status()
                .unwrap()
                .success()
        );
    }
    fn link(at: &Path) {
        let aside = at.with_extension("aside");
        std::fs::rename(at, &aside).unwrap();
        std::os::unix::fs::symlink(&aside, at).unwrap();
    }
    let cases: [(&str, Expected, Replace); 5] = [
        ("a FIFO for the snapshot", None, |shard| {
            fifo(&shard.join("index.snapshot"))
        }),
        ("a FIFO for a segment", None, |shard| {
            fifo(&shard.join(skeg_core::segment::segment_file_name(0)))
        }),
        ("a link for the snapshot", None, |shard| {
            link(&shard.join("index.snapshot"))
        }),
        ("a link for a segment", None, |shard| {
            link(&shard.join(skeg_core::segment::segment_file_name(0)))
        }),
        ("another directory for the shard", Some(true), |shard| {
            // A copy, damaged: read, it would be said not intact.
            use std::os::unix::fs::FileExt;
            let aside = shard.with_extension("aside");
            std::fs::rename(shard, &aside).unwrap();
            assert!(
                std::process::Command::new("cp")
                    .arg("-R")
                    .arg(&aside)
                    .arg(shard)
                    .status()
                    .unwrap()
                    .success()
            );
            let end = skeg_core::verify::verify_store(shard).unwrap().segments[0].records_end;
            let seg = shard.join(skeg_core::segment::segment_file_name(0));
            std::fs::OpenOptions::new()
                .write(true)
                .open(seg)
                .unwrap()
                .write_all_at(b"damage", end + 4096)
                .unwrap();
        }),
    ];
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for (what, expected, replace) in cases {
        let src = rt.block_on(source(1));
        let root = src.path().to_path_buf();
        let (locked, go) = std::sync::mpsc::channel();
        let (replaced_tx, replaced_rx) = std::sync::mpsc::channel::<()>();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let locks = lock_reopened(&root).unwrap();
            let scratch = tempfile::TempDir::new().unwrap();
            locked.send(()).unwrap();
            replaced_rx.recv().unwrap();
            let _ = tx.send(rt.block_on(classified_held(
                &locks,
                scratch.path(),
                &Budget::new(1 << 30).unwrap(),
            )));
        });
        go.recv().unwrap();
        replace(&src.path().join("shard-0"));
        let replaced = files(src.path());
        replaced_tx.send(()).unwrap();
        let r = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap_or_else(|_| panic!("{what}: the verification waited"));
        assert_eq!(r.as_ref().ok().copied(), expected, "{what}: {r:?}");
        assert_eq!(files(src.path()), replaced, "{what}");
    }
}

/// Each ask for credit the classification makes refused in turn: a
/// refusal said as one, never another error or a verdict, the credit all
/// back, the source as it was.
#[test]
fn every_ask_the_classification_makes_refused_is_a_refusal() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let src = rt.block_on(source(3));
    let roomy = Budget::new(1 << 30).unwrap();
    assert!(
        rt.block_on(classified(src.path(), &roomy)).unwrap(),
        "the case proves nothing"
    );
    let asks = roomy.asks().seen.load(std::sync::atomic::Ordering::Acquire);
    assert!(asks > 6, "the case proves nothing: {asks} asks");
    let before = files(src.path());
    let mut named = std::collections::BTreeSet::new();
    let mut verifying = 0u64;
    for k in 0..asks {
        let budget = Budget::new(1 << 30).unwrap();
        budget
            .asks()
            .refuse
            .store(k, std::sync::atomic::Ordering::Release);
        let e = rt
            .block_on(classified(src.path(), &budget))
            .expect_err("refused");
        match refusal(&e) {
            Some(Refusal::Exceeds {
                what, requested, ..
            }) => {
                if what == "verifying a source shard" {
                    verifying = verifying.max(*requested);
                }
                named.insert(what.clone())
            }
            other => panic!("ask {k}: not a refusal: {other:?} ({e})"),
        };
        assert_eq!(budget.reserved(), 0, "ask {k}: credit left");
    }
    assert_eq!(files(src.path()), before);
    for what in ["verifying a source shard", "an external sort"] {
        assert!(named.contains(what), "{what} never refused: {named:?}");
    }
    // The scan's window, a megabyte, asked of the verification's own charge:
    // the sorts' credit beside it would hide it from any process watch.
    assert!(
        verifying >= 1 << 19,
        "the verification asked {verifying} B at most"
    );
}

/// A run refused at any of its asks - its long keys declared the anonymous
/// subject's - is RESOURCES: never an error, never
/// VERIFIED, its credit all back, the destination still a conversion in
/// progress no ordinary open activates, the source as it was.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_refused_at_any_ask_is_resources() {
    let _one_destination = crate::convert::DESTINATIONS.lock().await;
    let src = source(2).await;
    let out = tempfile::TempDir::new().unwrap();
    let locks = lock_reopened(src.path()).unwrap();
    let roomy = Budget::new(1 << 30).unwrap();
    let dest = create_destination(&locks, &out.path().join("roomy")).unwrap();
    let outcome = convert(&locks, &dest, PrefixedKeys::Anonymous, &roomy)
        .await
        .unwrap();
    assert!(matches!(outcome, Converted::Verified(_)), "{outcome:?}");
    let at = dest.path().to_path_buf();
    drop(dest);
    std::fs::remove_dir_all(at).unwrap();
    let asks = roomy.asks().seen.load(std::sync::atomic::Ordering::Acquire);
    drop(locks);
    let before = files(src.path());
    for k in 0..asks {
        let locks = lock_reopened(src.path()).unwrap();
        let dest = create_destination(&locks, &out.path().join(format!("refused-{k}"))).unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        budget
            .asks()
            .refuse
            .store(k, std::sync::atomic::Ordering::Release);
        match convert(&locks, &dest, PrefixedKeys::Anonymous, &budget).await {
            Ok(Converted::OutOfBudget(_)) => {}
            other => panic!("ask {k} of {asks}: {other:?}"),
        }
        assert_eq!(budget.reserved(), 0, "ask {k}: credit left");
        assert!(
            dest.path()
                .join(crate::conversion_marker::CONVERTING)
                .exists(),
            "ask {k}: the destination stopped being a conversion in progress"
        );
        assert!(
            crate::shard::ShardSet::open(dest.path(), N).is_err(),
            "ask {k}: an ordinary open activated the destination"
        );
        // One destination on disk at a time: each preallocates its logs.
        let at = dest.path().to_path_buf();
        drop((dest, locks));
        std::fs::remove_dir_all(at).unwrap();
    }
    assert_eq!(files(src.path()), before);
}

const WATCH_CHILD: &str = "SKEG_TEST_VERIFY_WATCH_CHILD";

/// The classification - its verification, its sorts, its reads - within
/// its credit at every allocation of every thread, in a child of its own;
/// and its credit the same for ten times the history.
#[test]
fn the_classification_holds_within_its_credit_whatever_the_history() {
    if std::env::var_os(WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::verify_source_tests::the_classification_holds_within_its_credit_whatever_the_history",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("VERIFY-WATCH "))
            .collect();
        assert_eq!(lines.len(), 3, "{stdout}");
        let peak = |l: &str| l.split("peak=").nth(1).unwrap().to_owned();
        for l in &lines[..2] {
            assert!(l.contains(" ok=true intact=true deficit=0 "), "{l}");
        }
        assert!(
            lines[2].contains(" ok=true intact=false deficit=0 "),
            "{}",
            lines[2]
        );
        assert_eq!(peak(lines[0]), peak(lines[1]), "{lines:?}");
        return;
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for (rounds, damaged) in [(3, false), (30, false), (3, true)] {
        let src = rt.block_on(source(rounds));
        if damaged {
            // Written bytes past the last record of shard-1: damage, said.
            use std::os::unix::fs::FileExt;
            let shard = src.path().join("shard-1");
            let end = skeg_core::verify::verify_store(&shard).unwrap().segments[0].records_end;
            let seg = shard.join(skeg_core::segment::segment_file_name(0));
            std::fs::OpenOptions::new()
                .write(true)
                .open(seg)
                .unwrap()
                .write_all_at(b"damage", end + 4096)
                .unwrap();
        }
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let locks = lock_reopened(src.path()).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let ((ok, intact), seen) = crate::convert::unrecorded(|| {
            rt.block_on(async {
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                let r = classified_held(&locks, scratch.path(), &budget).await;
                let r = r.map_or((false, false), |intact| (true, intact));
                (r, watch.finish())
            })
        });
        println!(
            "VERIFY-WATCH rounds={rounds} ok={ok} intact={intact} deficit={} peak={}",
            seen.deficit,
            budget.peak()
        );
    }
}

/// The line [`verify_store`](skeg_core::verify::verify_store) gives a shard
/// not intact: the conversion's verification must say the same.
fn oracle_line(root: &Path, shard: usize) -> String {
    let report = skeg_core::verify::verify_store(&root.join(format!("shard-{shard}"))).unwrap();
    let found: Vec<String> = report
        .segments
        .iter()
        .filter_map(|s| {
            s.finding
                .as_ref()
                .map(|f| format!("segment {}: {f:?}", s.id))
        })
        .chain(
            (report.snapshot != skeg_core::verify::SnapshotCheck::Absent)
                .then(|| format!("snapshot: {:?}", report.snapshot)),
        )
        .collect();
    format!(
        "shard-{shard}: the value log is {} and its records are not read: {}",
        format!("{:?}", report.structure).to_lowercase(),
        found.join("; ")
    )
}

/// A shard not intact - its snapshot or its log - said word for word as
/// the whole verification said it, its keys not read.
#[test]
fn a_shard_not_intact_is_said_as_the_whole_verification_said_it() {
    use std::os::unix::fs::FileExt;
    type Damage = fn(&Path);
    let cases: [(&str, Damage); 4] = [
        ("an entry off its record", |shard| {
            let mut snap = skeg_core::snapshot::read(shard).unwrap();
            snap.entries[3].1.offset += 8;
            let bytes =
                skeg_core::snapshot::encode(snap.hwm, snap.hwm_offset, snap.max_ts, &snap.entries);
            std::fs::write(skeg_core::snapshot::snapshot_path(shard), bytes).unwrap();
        }),
        ("an entry of another size", |shard| {
            let mut snap = skeg_core::snapshot::read(shard).unwrap();
            snap.entries[5].1.size += 8;
            let bytes =
                skeg_core::snapshot::encode(snap.hwm, snap.hwm_offset, snap.max_ts, &snap.entries);
            std::fs::write(skeg_core::snapshot::snapshot_path(shard), bytes).unwrap();
        }),
        ("a snapshot that does not decode", |shard| {
            let p = skeg_core::snapshot::snapshot_path(shard);
            let mut b = std::fs::read(&p).unwrap();
            let at = b.len() / 2;
            b[at] ^= 0x40;
            std::fs::write(p, b).unwrap();
        }),
        ("written bytes past the last record", |shard| {
            let end = skeg_core::verify::verify_store(shard).unwrap().segments[0].records_end;
            let seg = shard.join(skeg_core::segment::segment_file_name(0));
            std::fs::OpenOptions::new()
                .write(true)
                .open(seg)
                .unwrap()
                .write_all_at(b"damage", end + 4096)
                .unwrap();
        }),
    ];
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for (what, damage) in cases {
        let src = rt.block_on(source(1));
        damage(&src.path().join("shard-1"));
        let want = oracle_line(src.path(), 1);
        let locks = lock_reopened(src.path()).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let budget = Budget::new(1 << 30).unwrap();
        let (indexes, routed, copies) = (BTreeMap::new(), Default::default(), BTreeMap::new());
        let kept = Kept {
            indexes: &indexes,
            routed: &routed,
            copies: &copies,
        };
        let mut diagnostics = Diagnostics::new(&budget).unwrap();
        rt.block_on(classify(
            &locks,
            &kept,
            &budget,
            scratch.path(),
            &mut diagnostics,
        ))
        .unwrap();
        assert!(
            !want.contains("intact and"),
            "{what}: the case proves nothing: {want}"
        );
        assert_eq!(diagnostics.examples(), [want], "{what}");
    }
}

/// A shard swapped for another store once its keys are classified - one
/// carrying a hard link to the lock held, so no lock check tells them
/// apart - and swapped back after: what is read is the shard verified,
/// value for value, never the one swapped in.
#[tokio::test(flavor = "multi_thread")]
async fn a_shard_swapped_between_the_classification_and_the_copy_is_never_read() {
    let src = source(1).await;
    // The same keys, other values.
    let other = source(2).await;
    let (shard, aside, swapped) = (
        src.path().join("shard-1"),
        src.path().join("shard-1.aside"),
        other.path().join("shard-1"),
    );
    std::fs::remove_file(swapped.join(skeg_platform::LOCK_FILE)).unwrap();
    std::fs::hard_link(
        shard.join(skeg_platform::LOCK_FILE),
        swapped.join(skeg_platform::LOCK_FILE),
    )
    .unwrap();
    let scratch = tempfile::TempDir::new().unwrap();
    let want = {
        let locks = lock_reopened(src.path()).unwrap();
        read_source(&locks, &Budget::new(1 << 30).unwrap(), scratch.path())
            .await
            .unwrap()
            .unwrap()
            .kv
    };
    let locks = lock_reopened(src.path()).unwrap();
    crate::convert::CLASSIFIED.lock().push((
        locks.named.clone(),
        Box::new({
            let (shard, aside, swapped) = (shard.clone(), aside.clone(), swapped.clone());
            move || {
                std::fs::rename(&shard, &aside).unwrap();
                std::fs::rename(&swapped, &shard).unwrap();
            }
        }),
    ));
    let read = read_source(&locks, &Budget::new(1 << 30).unwrap(), scratch.path()).await;
    assert!(
        crate::convert::CLASSIFIED
            .lock()
            .iter()
            .all(|(p, _)| p != &locks.named),
        "the probe never ran"
    );
    // The source as it was, before anything is said of the read.
    std::fs::rename(&shard, &swapped).unwrap();
    std::fs::rename(&aside, &shard).unwrap();
    let got = read.unwrap().unwrap().kv;
    assert!(!want.is_empty(), "the case proves nothing");
    assert!(got == want, "the copy read the shard swapped in");
}

/// Allowance for the heap's peak moving between sizes with nothing growing:
/// the sort's buffer fills to a slightly different point at each spill,
/// inside its charge.
const HEAP_JITTER: u64 = 16 << 10;
const JOIN_WATCH_CHILD: &str = "SKEG_TEST_JOIN_WATCH_CHILD";
const JOIN_SHARDS: usize = 8;
/// A current index's generation.
const GENERATION: u128 = 0x5eed;

/// The ids whose payloads the store holds, whatever the rows: the shards'
/// keys - what each shard's open holds - the same at every size.
const KEYED: u64 = 200;

/// A name of about a kilobyte: what every fact of the join carries in its key.
fn long_name(tag: char) -> String {
    format!("{tag}-{}", String::from(tag).repeat(1000))
}

/// A source of [`JOIN_SHARDS`] shards and the rows its indexes keep, ids
/// `0..rows` in each, the payloads of the first [`KEYED`] in the store: a
/// legacy index whose payloads are on their rows' shards; a routed one with
/// a copy and a payload on every shard - groups of sixteen facts; a current
/// one whose log declares a blob of every row, one in ten of those keyed
/// held by no key.
async fn joined_source(
    rows: u64,
) -> (
    tempfile::TempDir,
    BTreeMap<String, crate::convert::copy::SourceIndex>,
    BTreeMap<(String, u64), Vec<usize>>,
) {
    use crate::convert::copy::SourceIndex;
    use crate::convert::source072::PayloadRef;
    let src = tempfile::TempDir::new().unwrap();
    test_store::ensure_logs(src.path(), JOIN_SHARDS).await;
    let (legacy, routed, current) = (long_name('l'), long_name('r'), long_name('c'));
    let on = |id: u64| shard_for(&id.to_le_bytes(), JOIN_SHARDS);
    let index = |generation| SourceIndex {
        dim: 4,
        kind: None,
        rows: BTreeMap::new(),
        generation,
        versions: BTreeMap::new(),
        tombstones: BTreeMap::new(),
        declared: BTreeMap::new(),
    };
    let mut indexes = BTreeMap::from([
        (legacy.clone(), index(0)),
        (routed.clone(), index(0)),
        (current.clone(), index(GENERATION)),
    ]);
    let mut copies = BTreeMap::new();
    let mut records: Vec<Vec<(Vec<u8>, Vec<u8>)>> = vec![Vec::new(); JOIN_SHARDS];
    for id in 0..rows {
        let keyed = id < KEYED;
        indexes
            .get_mut(&legacy)
            .unwrap()
            .rows
            .insert(id, vec![0; 4]);
        copies.insert((routed.clone(), id), (0..JOIN_SHARDS).collect());
        let c = indexes.get_mut(&current).unwrap();
        c.rows.insert(id, vec![0; 4]);
        c.versions.insert(id, 1);
        c.declared.insert(id, PayloadRef::Blob(1));
        if !keyed {
            continue;
        }
        records[on(id)].push((test_store::payload_key(&legacy, id), b"p".to_vec()));
        for r in &mut records {
            r.push((test_store::payload_key(&routed, id), b"p".to_vec()));
        }
        if id % 10 != 0 {
            let key = crate::shard::payload_blob_key(
                0,
                crate::shard::IndexGeneration::new(GENERATION),
                &current,
                id,
                1,
            );
            records[on(id)].push((key, b"p".to_vec()));
        }
    }
    for (s, r) in records.iter().enumerate() {
        test_store::put(src.path(), s, r).await;
    }
    (src, indexes, copies)
}

/// The join - its row facts, its key facts, its groups of sixteen, the
/// lines it leaves undecided - within its credit at every allocation of
/// every thread, in a child of its own; and for five times the groups, the
/// shards' keys the same, the same credit at its most and the process's heap
/// at its most within [`HEAP_JITTER`]: from 2,000 groups to 10,000, a heap
/// kept per group of two bytes or more, charged or not, shows; one byte per
/// group stays inside the allowance. The heap is at its most while the sort fills;
/// once it merges, its charge shrinks to what the merge holds, so the
/// groups' own heap past their credit is a deficit.
#[test]
fn the_join_holds_within_its_credit_whatever_its_groups() {
    if std::env::var_os(JOIN_WATCH_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "convert::copy::verify_source_tests::the_join_holds_within_its_credit_whatever_its_groups",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(JOIN_WATCH_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the child failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|l| l.contains("JOIN-WATCH "))
            .collect();
        assert_eq!(lines.len(), 2, "{stdout}");
        let field = |l: &str, f: &str| -> u64 {
            l.split(&format!("{f}="))
                .nth(1)
                .unwrap()
                .split(' ')
                .next()
                .unwrap()
                .parse()
                .unwrap()
        };
        for l in &lines {
            // One row in ten of the current index declares a blob no key holds.
            assert!(l.contains(" ok=true undecided=true deficit=0 "), "{l}");
        }
        let (small, large) = (lines[0], lines[1]);
        assert_eq!(
            field(small, "peak"),
            field(large, "peak"),
            "the credit grew with the groups: {lines:?}"
        );
        assert!(
            field(large, "heap") <= field(small, "heap") + HEAP_JITTER,
            "the heap grew with the groups: {lines:?}"
        );
        return;
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for rows in [2000, 10_000] {
        let (src, indexes, copies) = rt.block_on(joined_source(rows));
        let routed: std::collections::BTreeSet<String> = [long_name('r')].into();
        let kept = Kept {
            indexes: &indexes,
            routed: &routed,
            copies: &copies,
        };
        let budget = Budget::new(1 << 30).unwrap();
        let governor = budget.governor();
        let locks = lock_reopened(src.path()).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let ((ok, decided), (seen, heap)) = crate::convert::unrecorded(|| {
            rt.block_on(async {
                let watch = crate::counting_allocator::ProcessWatch::arm(&governor);
                crate::counting_allocator::process_reset_peak();
                let r = classified_kept(&locks, &kept, scratch.path(), &budget).await;
                let r = r.map_or((false, true), |decided| (true, decided));
                let heap = crate::counting_allocator::process_peak_bytes();
                let seen = watch.finish();
                (r, (seen, heap - seen.unwatched))
            })
        });
        println!(
            "JOIN-WATCH rows={rows} ok={ok} undecided={} deficit={} peak={} heap={heap} ",
            !decided,
            seen.deficit,
            budget.peak()
        );
    }
}
