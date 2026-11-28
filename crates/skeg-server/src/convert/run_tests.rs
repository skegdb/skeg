// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A whole conversion run: budget refusals, publication, a source changed midway
//! and activation waiting for the declarations.

use std::path::Path;

use super::*;
use crate::conversion_marker::{CONVERTING, gate};

/// Every regular file under `dir`, by path, with a digest of its bytes.
fn files(dir: &Path) -> std::collections::BTreeMap<PathBuf, (u64, u64)> {
    use std::hash::Hasher;
    use std::io::Read;
    let mut out = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let (p, kind) = (e.path(), e.file_type().unwrap());
        if kind.is_dir() {
            out.extend(files(&p));
        } else if kind.is_file() {
            let mut f = std::fs::File::open(&p).unwrap();
            let (mut h, mut len, mut buf) = (
                std::collections::hash_map::DefaultHasher::new(),
                0u64,
                vec![0u8; 1 << 20],
            );
            loop {
                let n = f.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                h.write(&buf[..n]);
                len += n as u64;
            }
            out.insert(p, (len, h.finish()));
        }
    }
    out
}

fn unpack_072() -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    let tgz = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store-0.7.2.tgz");
    let st = std::process::Command::new("tar")
        .arg("-xzf")
        .arg(&tgz)
        .arg("-C")
        .arg(d.path())
        .status()
        .unwrap();
    assert!(st.success());
    d
}

/// Under `SKEG_RERANK_CACHE_MB` the process query cache, and so the floor,
/// is not the default these caps are set against: rerun `test` without it.
/// True when the rerun stood in for the case.
fn reran_without_rerank_cache(test: &str) -> bool {
    if std::env::var_os("SKEG_RERANK_CACHE_MB").is_none() {
        return false;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--test-threads=1"])
        .env_remove("SKEG_RERANK_CACHE_MB")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    true
}

/// A budget short of the source read's sorts is refused before the
/// destination is opened: a resource outcome of its own, with the numbers,
/// never taken for damage in the source; the destination stays marked and
/// the source unchanged. A budget past the sorts converts this store: its
/// floor charges the row caches its 210 rows can fill, not the process
/// limit.
#[test]
fn a_budget_below_the_engine_floor_is_a_resource_refusal_before_any_write() {
    if reran_without_rerank_cache(
        "convert::run::tests::a_budget_below_the_engine_floor_is_a_resource_refusal_before_any_write",
    ) {
        return;
    }
    let _one_destination = crate::convert::DESTINATIONS.blocking_lock();
    // 1 MiB: short of the window a source shard is verified through, which
    // the verdict reaches before any write.
    {
        let cap = 1u64 << 20;
        let d = unpack_072();
        let src = d.path().join("data");
        let out = tempfile::TempDir::new().unwrap();
        let dst = out.path().join("converted");
        let untouched = files(&src);

        let report = run_with(&src, &dst, copy::PrefixedKeys::Undeclared, cap);
        let Outcome::OutOfBudget(crate::convert::budget::Refusal::Exceeds {
            what,
            requested,
            reserved,
            cap: refused_at,
        }) = &report.outcome
        else {
            panic!("{cap}: {report:?}")
        };
        assert!(what.contains("verifying a source shard"), "{cap}: {what}");
        assert!(
            requested.saturating_add(*reserved) > *refused_at,
            "{cap}: {report:?}"
        );
        assert_eq!(report.stopped.0, Phase::Convert, "{cap}: {report:?}");
        assert_eq!(
            report.destination,
            DestinationState::Marked {
                path: dst.clone(),
                certified: true
            }
        );
        assert!(
            gate(&dst).is_err(),
            "{cap}: a refused conversion left an activatable destination"
        );
        assert_eq!(report.source, SourceCheck::Unchanged, "{cap}: {report:?}");
        assert_eq!(files(&src), untouched, "{cap}: the source changed");
        assert!(
            !dst.join("shard-0").exists(),
            "{cap}: the destination was opened before it was refused"
        );
    }
    // 40 MiB: past the sorts (about 34 MB) and past this store's floor.
    let d = unpack_072();
    let src = d.path().join("data");
    let out = tempfile::TempDir::new().unwrap();
    let dst = out.path().join("converted");
    let untouched = files(&src);

    let report = run_with(&src, &dst, copy::PrefixedKeys::Undeclared, 40 << 20);
    assert_eq!(report.stopped.0, Phase::Publish, "{report:?}");
    let Outcome::Verified(carried) = &report.outcome else {
        panic!("{report:?}")
    };
    assert_eq!(
        (carried.indexes, carried.rows, carried.payloads),
        (1, 210, 210),
        "{report:?}"
    );
    assert_eq!(
        report.destination,
        DestinationState::Published { path: dst.clone() }
    );
    assert!(
        dst.join(crate::conversion_marker::CONVERTED).is_file(),
        "no manifest"
    );
    assert_eq!(report.source, SourceCheck::Unchanged, "{report:?}");
    assert_eq!(files(&src), untouched, "the source changed");
}

/// A store whose row caches can hold more than a budget the verdict's sorts
/// fit in is refused at the engine floor - the floor this store's verdict
/// counts, its row caches below the process limit - before the destination
/// is opened: the destination stays marked, the source unchanged.
#[test]
fn a_floor_past_the_sorts_is_refused_at_the_floor_before_any_write() {
    use crate::convert::test_store::{self, Index};
    use crate::shard::shard_for;
    const N: usize = 3;
    const DIM: u32 = 1024;
    const ROWS: u64 = 14_000;
    const CAP: u64 = 40 << 20;
    if reran_without_rerank_cache(
        "convert::run::tests::a_floor_past_the_sorts_is_refused_at_the_floor_before_any_write",
    ) {
        return;
    }
    let _one_destination = crate::convert::DESTINATIONS.blocking_lock();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let d = tempfile::TempDir::new().unwrap();
    let src = d.path().join("data");
    let mut shards = vec![Vec::new(); N];
    for id in 0..ROWS {
        shards[shard_for(&id.to_le_bytes(), N)].push((
            id,
            (0..DIM)
                .map(|j| ((id + u64::from(j)) % 89) as f32 + 0.5)
                .collect(),
        ));
    }
    test_store::write(
        &src,
        N,
        &[Index {
            name: "wide",
            dim: DIM,
            shards,
        }],
    );
    for s in 0..N {
        let key = (0..)
            .map(|i| format!("record-{i}").into_bytes())
            .find(|k| shard_for(k, N) == s)
            .unwrap();
        rt.block_on(test_store::put(&src, s, &[(key, b"v".to_vec())]));
    }
    // The floor this store's verdict counts, on a budget nothing limits.
    let floor = {
        let locks = crate::convert::lock_reopened(&src).unwrap();
        let budget = crate::convert::budget::Budget::new(1 << 32).unwrap();
        let scratch = tempfile::TempDir::new().unwrap();
        let counts = rt
            .block_on(copy::counted_verdict(
                &locks,
                &budget,
                scratch.path(),
                copy::PrefixedKeys::Undeclared,
            ))
            .unwrap()
            .unwrap();
        let (f, tables) = counts.floor().expect("a floor");
        assert_eq!(
            f.query_cache_process,
            skeg_vector::row_cache_bound(ROWS, DIM as usize).unwrap()
        );
        assert!(
            f.query_cache_process < skeg_vector::process_query_cache().stats().limit,
            "the row caches, not the limit"
        );
        crate::convert::budget::floor_bytes(&f, tables).unwrap()
    };
    assert!(floor > CAP, "{floor}");
    let out = tempfile::TempDir::new().unwrap();
    let dst = out.path().join("converted");
    let untouched = files(&src);

    let report = run_with(&src, &dst, copy::PrefixedKeys::Undeclared, CAP);
    let Outcome::OutOfBudget(crate::convert::budget::Refusal::Exceeds {
        what,
        requested,
        reserved,
        cap,
    }) = &report.outcome
    else {
        panic!("{report:?}")
    };
    // The verdict's sorts were charged and passed: the floor is what its
    // counts make, and it is what was refused.
    // Named for what it holds: recovery is the open's charge, not the floor's.
    assert_eq!(
        &**what,
        "the engine's floor (value and row caches, key index)"
    );
    assert_eq!(*requested, floor, "{report:?}");
    assert_eq!(*cap, CAP);
    assert!(requested.saturating_add(*reserved) > CAP, "{report:?}");
    assert_eq!(report.stopped.0, Phase::Convert, "{report:?}");
    assert_eq!(
        report.destination,
        DestinationState::Marked {
            path: dst.clone(),
            certified: true
        }
    );
    assert!(dst.join(CONVERTING).is_file(), "not marked");
    assert!(
        gate(&dst).is_err(),
        "a refused conversion left an activatable destination"
    );
    assert!(
        !dst.join("shard-0").exists(),
        "the destination was opened before it was refused"
    );
    assert_eq!(report.source, SourceCheck::Unchanged, "{report:?}");
    assert_eq!(files(&src), untouched, "the source changed");
}

/// The whole path on a store 0.7.2 wrote: locked, digested, a destination
/// made and marked, the rows converted and verified, the source verified -
/// unchanged, byte for byte - and the conversion published, its manifest
/// declaring nothing yet: no open takes it until the security is declared.
#[test]
fn a_run_converts_and_publishes_and_activation_waits_for_the_declarations() {
    let _one_destination = crate::convert::DESTINATIONS.blocking_lock();
    let d = unpack_072();
    let src = d.path().join("data");
    let out = tempfile::TempDir::new().unwrap();
    let dst = out.path().join("converted");
    let untouched = files(&src);

    let report = run(&src, &dst);
    assert_eq!(report.stopped.0, Phase::Publish, "{report:?}");
    let Outcome::Verified(carried) = &report.outcome else {
        panic!("{report:?}")
    };
    assert_eq!(
        (carried.indexes, carried.rows, carried.payloads),
        (1, 210, 210),
        "{report:?}"
    );
    assert_eq!(report.source, SourceCheck::Unchanged, "{report:?}");
    assert_eq!(
        report.destination,
        DestinationState::Published { path: dst.clone() }
    );
    assert_eq!(files(&src), untouched, "the source changed");
    assert!(!dst.join(CONVERTING).exists(), "still marked");
    assert!(
        dst.join(crate::conversion_marker::CONVERTED).is_file(),
        "no manifest"
    );
    let refused = gate(&dst).expect_err("opens with nothing declared");
    assert_eq!(
        refused.kind(),
        std::io::ErrorKind::PermissionDenied,
        "{refused}"
    );
    // The source is free again.
    drop(crate::convert::lock_reopened(&src).unwrap());
}

/// A source changed after its rows were converted - by a writer ignoring
/// the locks - is not published: the second digest differs, the destination
/// stays marked.
#[test]
fn a_source_changed_during_the_conversion_is_not_published() {
    let _one_destination = crate::convert::DESTINATIONS.blocking_lock();
    let d = unpack_072();
    let src = d.path().join("data");
    let out = tempfile::TempDir::new().unwrap();
    let dst = out.path().join("converted");
    let touched = src.join("shard-3/vindexes.registry");
    let probe_target = touched.clone();
    CONVERTED_PROBES.lock().push((
        src.clone(),
        Box::new(move || {
            let mut b = std::fs::read(&probe_target).unwrap();
            b.push(0);
            std::fs::write(&probe_target, b).unwrap();
        }),
    ));
    let report = run(&src, &dst);
    assert_eq!(report.outcome, Outcome::Failed, "{report:?}");
    assert!(
        matches!(&report.source, SourceCheck::Changed(c) if c.iter().any(|(p, _)| p.ends_with("shard-3/vindexes.registry"))),
        "{report:?}"
    );
    assert_eq!(
        report.destination,
        DestinationState::Marked {
            path: dst.clone(),
            certified: true
        }
    );
    assert!(dst.join(CONVERTING).is_file(), "published");
    assert!(
        !dst.join(crate::conversion_marker::CONVERTED).exists(),
        "published"
    );
}

/// One record of the concurrent KV write failing - the others in flight
/// around it may land - fails the run: no VERIFIED, the destination left
/// marked CONVERTING, refused by every open.
#[test]
fn a_kv_write_failing_in_the_batch_leaves_nothing_activatable() {
    let _one_destination = crate::convert::DESTINATIONS.blocking_lock();
    let d = unpack_072();
    let src = d.path().join("data");
    let out = tempfile::TempDir::new().unwrap();
    let dst = out.path().join("converted");
    // Keyed by the record's destination key, as text: the anonymous owner's
    // sixteen zeros, then the key.
    let key = String::from_utf8_lossy(&skeg_core::keyspace::stored(0, b"plain-key")).into_owned();
    crate::failpoint::arm_at(crate::failpoint::WriteFailpoint::ConvertedRecordWrite, &key);
    let report = run(&src, &dst);
    crate::failpoint::disarm_at(crate::failpoint::WriteFailpoint::ConvertedRecordWrite, &key);
    assert!(crate::failpoint::fired_at(
        crate::failpoint::WriteFailpoint::ConvertedRecordWrite,
        &key
    ));
    assert_eq!(report.outcome, Outcome::Failed, "{report:?}");
    assert_eq!(report.stopped.0, Phase::Convert, "{report:?}");
    assert_eq!(
        report.destination,
        DestinationState::Marked {
            path: dst.clone(),
            certified: true
        }
    );
    assert!(dst.join(CONVERTING).is_file());
    assert!(!dst.join(crate::conversion_marker::CONVERTED).exists());
    assert!(gate(&dst).is_err(), "the destination opens");
}

/// A small source - shards with their lock files and a few files - for the
/// phases that read no rows: digesting the 0.7.2 fixture reads its eight
/// preallocated segments whole, and one run of that is enough for the test
/// that goes through every phase.
fn small_source() -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    for shard in 0..3 {
        let s = d.path().join(format!("shard-{shard}"));
        std::fs::create_dir_all(s.join("vindex-docs")).unwrap();
        std::fs::write(s.join(skeg_platform::LOCK_FILE), b"").unwrap();
        std::fs::write(s.join("vindexes.registry"), format!("registry {shard}")).unwrap();
        std::fs::write(s.join("vindex-docs/delta.log"), b"log").unwrap();
    }
    d
}

/// A phase that fails stops every phase that depends on it: no lock, no read
/// and no destination; no digest, no destination; a source holding a FIFO,
/// no destination - with the source verified whenever it was digested.
#[test]
fn a_failed_phase_stops_the_ones_that_depend_on_it() {
    let out = tempfile::TempDir::new().unwrap();

    // Lock: a shard held elsewhere.
    let d = small_source();
    let src = d.path().to_path_buf();
    let held = skeg_platform::DirLock::acquire_exclusive(&src.join("shard-2")).unwrap();
    let dst = out.path().join("after-lock");
    let r = run(&src, &dst);
    assert_eq!(r.stopped.0, Phase::Lock, "{r:?}");
    assert_eq!(r.source, SourceCheck::NotTaken);
    assert_eq!(r.destination, DestinationState::None);
    assert!(!dst.exists(), "a destination without the locks");
    drop(held);

    // Digest: a file of the source that cannot be read. Listed as a file,
    // it is a directory by the time it is opened: unreadable for every user,
    // root included.
    {
        let d = small_source();
        let src = d.path().to_path_buf();
        let f = src.join("shard-1/vindexes.registry");
        let armed = crate::convert::digest::arm_between_stat_and_open(
            &src,
            std::path::Path::new("shard-1/vindexes.registry"),
            move || {
                std::fs::remove_file(&f).unwrap();
                std::fs::create_dir(&f).unwrap();
            },
        );
        let dst = out.path().join("after-digest");
        let r = run(&src, &dst);
        assert!(!armed.is_armed(), "the walk never opened the file");
        assert_eq!(r.stopped.0, Phase::Digest, "{r:?}");
        assert_eq!(r.source, SourceCheck::NotTaken);
        assert!(
            !dst.exists(),
            "a destination for a source that could not be digested"
        );
    }

    // Special: a FIFO in the source, refused before anything is written.
    let d = small_source();
    let src = d.path().to_path_buf();
    assert!(
        std::process::Command::new("mkfifo")
            .arg(src.join("shard-0/fifo"))
            .status()
            .unwrap()
            .success()
    );
    let dst = out.path().join("after-special");
    let r = run(&src, &dst);
    assert_eq!(r.stopped.0, Phase::Special, "{r:?}");
    assert!(
        r.stopped.1.contains("shard-0/fifo"),
        "the entry is named: {r:?}"
    );
    assert_eq!(r.source, SourceCheck::Unchanged, "{r:?}");
    assert!(
        !dst.exists(),
        "a destination for a source that cannot be converted"
    );

    // Destination: inside the source - refused before the source is read,
    // so there is no digest to verify against.
    let d = small_source();
    let src = d.path().to_path_buf();
    let dst = src.join("converted");
    let r = run(&src, &dst);
    assert_eq!(r.stopped.0, Phase::Destination, "{r:?}");
    assert_eq!(r.source, SourceCheck::NotTaken, "{r:?}");
    assert!(!dst.exists());
}

/// A source changed while held - by a writer that ignores the locks - is
/// reported as changed, never as unchanged.
#[test]
fn a_source_changed_while_held_is_reported() {
    let d = small_source();
    let src = d.path().to_path_buf();
    let out = tempfile::TempDir::new().unwrap();
    let dst = out.path().join("converted");
    let target = src.join("shard-0/vindexes.registry");
    crate::convert::destination::PROBES.lock().push((
        dst.clone(),
        crate::convert::destination::Stage::Renamed,
        Box::new(move || {
            let mut b = std::fs::read(&target)?;
            b.push(0);
            std::fs::write(&target, b)
        }),
    ));
    let r = run(&src, &dst);
    let changed = vec![(
        PathBuf::from("shard-0/vindexes.registry"),
        crate::convert::Change::Modified,
    )];
    assert_eq!(r.source, SourceCheck::Changed(changed.clone()), "{r:?}");
    // The listings kept are the two compared: they tell the same difference.
    let (first, second) = (
        std::fs::read(dst.join(LISTING_FIRST)).unwrap(),
        std::fs::read(dst.join(LISTING_SECOND)).unwrap(),
    );
    assert_eq!(
        crate::convert::differences(&first, &second).unwrap(),
        changed
    );
}

/// A run that made its destination keeps both listings of the source in it:
/// what each digest hashed, so a difference can be looked at after the run.
#[test]
fn a_run_keeps_both_listings_in_its_destination() {
    use sha2::Digest as _;
    let d = small_source();
    let out = tempfile::TempDir::new().unwrap();
    let dst = out.path().join("converted");
    let r = run(d.path(), &dst);
    assert_eq!(r.source, SourceCheck::Unchanged, "{r:?}");
    let kept = vec![dst.join(LISTING_FIRST), dst.join(LISTING_SECOND)];
    assert_eq!(r.listings, kept, "{r:?}");
    let digest = crate::convert::lock_reopened(d.path())
        .unwrap()
        .digest(None)
        .unwrap()
        .sha256;
    for p in &kept {
        let bytes = std::fs::read(p).unwrap();
        assert_eq!(
            <[u8; 32]>::from(sha2::Sha256::digest(&bytes)),
            digest,
            "{} is not what the digest hashed",
            p.display()
        );
    }

    // No destination of its own: nothing kept, and the report says so.
    let d = small_source();
    let dst = out.path().join("uncertified");
    crate::convert::destination::FAIL_SYNC.lock().push((
        dst.clone(),
        crate::convert::destination::DestEvent::ParentSynced,
    ));
    let r = run(d.path(), &dst);
    assert!(r.listings.is_empty(), "{r:?}");
}

/// What a failed creation left is reported from what it did: published and
/// marked but not made durable; nothing, when it failed before its rename;
/// nothing of its own, when another directory took the name first - which is
/// left alone and never claimed; a hidden directory it could not remove.
#[test]
fn a_failed_destination_is_reported_as_far_as_it_got() {
    use crate::convert::destination::{DestEvent, FAIL_SYNC, PROBES, Stage};
    let out = tempfile::TempDir::new().unwrap();

    // Published, then the parent's sync fails.
    let d = small_source();
    let dst = out.path().join("uncertified");
    FAIL_SYNC
        .lock()
        .push((dst.clone(), DestEvent::ParentSynced));
    let r = run(d.path(), &dst);
    assert_eq!(r.stopped.0, Phase::Destination, "{r:?}");
    assert_eq!(
        r.destination,
        DestinationState::Marked {
            path: dst.clone(),
            certified: false
        }
    );
    assert_eq!(r.source, SourceCheck::Unchanged);
    assert!(
        dst.join(CONVERTING).is_file() && gate(&dst).is_err(),
        "present and not activatable"
    );

    // Failed before its rename.
    let d = small_source();
    let dst = out.path().join("before-rename");
    FAIL_SYNC
        .lock()
        .push((dst.clone(), DestEvent::MarkerSynced));
    let r = run(d.path(), &dst);
    assert_eq!(r.destination, DestinationState::None, "{r:?}");
    assert!(!dst.exists());

    // Another directory took the name after the check: not ours, not claimed.
    let d = small_source();
    let dst = out.path().join("taken");
    let taken = dst.clone();
    PROBES.lock().push((
        dst.clone(),
        Stage::Checked,
        Box::new(move || std::fs::create_dir(&taken)),
    ));
    let r = run(d.path(), &dst);
    assert_eq!(r.destination, DestinationState::None, "{r:?}");
    assert!(
        dst.is_dir() && !dst.join(CONVERTING).exists(),
        "the other directory, untouched"
    );

    // A hidden directory that could not be removed.
    {
        let d = small_source();
        let sub = out.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let dst = sub.join("converted");
        let lock_parent = sub.clone();
        PROBES.lock().push((
            dst.clone(),
            Stage::MarkerWritten,
            Box::new(move || {
                crate::convert::destination::pin_hidden(&lock_parent)?;
                Err(std::io::Error::other("stopped here"))
            }),
        ));
        let r = run(d.path(), &dst);
        let DestinationState::HiddenLeft {
            path: left,
            marked: true,
        } = &r.destination
        else {
            panic!("the hidden directory left is not reported: {r:?}");
        };
        assert!(
            left.starts_with(&sub) && left.is_dir(),
            "{}",
            left.display()
        );
        assert!(
            left.join(CONVERTING).is_file(),
            "the directory left behind is not marked"
        );
        assert!(!dst.exists());
    }
}

/// A store never writes a link: one in the source is foreign content, and
/// refused before anything is written - wherever it points.
#[test]
fn a_link_in_the_source_is_refused() {
    let out = tempfile::TempDir::new().unwrap();
    for (what, target) in [
        ("out of the source", "/etc"),
        ("inside it", "vindexes.registry"),
    ] {
        let d = small_source();
        std::os::unix::fs::symlink(target, d.path().join("shard-0/l")).unwrap();
        let dst = out
            .path()
            .join(format!("converted-{}", what.replace(' ', "-")));
        let r = run(d.path(), &dst);
        assert_eq!(r.stopped.0, Phase::Special, "{what}: {r:?}");
        assert!(r.stopped.1.contains("shard-0/l"), "{what}: {r:?}");
        assert!(!dst.exists(), "{what}");
    }
}

/// A destination that cannot be one is refused before the source is read:
/// no file of it opened but the layout the locking checks, however large its
/// digest would have been.
#[test]
fn a_destination_that_cannot_be_is_refused_before_reading() {
    let d = small_source();
    let dst = d.path().join("converted");
    let r = run(d.path(), &dst);
    assert_eq!(r.stopped.0, Phase::Destination, "{r:?}");
    let opened: Vec<_> = crate::convert::events_of(d.path())
        .into_iter()
        .filter(
            |e| matches!(e, crate::convert::SourceEvent::Opened(p) if p.as_os_str() != "LAYOUT"),
        )
        .collect();
    assert!(opened.is_empty(), "read before refusing: {opened:?}");
    assert_eq!(r.source, SourceCheck::NotTaken, "nothing digested");
}
