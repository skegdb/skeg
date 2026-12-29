// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The base generation protocol as it runs: every file system operation of a
//! maintenance that writes, installs and publishes a base, recorded by
//! [`super::fsx`] on the real path, never written by hand.
//!
//! What the recordings prove here: the operations reach the inodes they name,
//! a failed write never reaches the publication of `CURRENT`, the recorded
//! operations replayed give the files the protocol left on disk, and a cleanup
//! that fails stops the install instead of publishing a half-emptied slot.
//! What they do not prove: that a sync makes anything durable - that is the
//! crash model's question, asked on these same traces later.
//!
//! The WAL's appends and the run directories are not converted yet: their paths are
//! left out of the comparison with the disk, and nothing here depends on them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::crash_model::{Op, live};
use super::fsx::{Event, Fault, fail_next, record};
use super::{DiskVamanaIndex, FinishResult, VamanaConfig, VamanaIndex};

const DIM: usize = 8;

fn row(i: u64) -> Vec<f32> {
    (0..DIM)
        .map(|j| ((i as usize * 31 + j * 17) % 97) as f32 / 97.0 + 0.01)
        .collect()
}

/// A 64-row base saved in the legacy flat layout, with 8 rows in the delta.
fn index(dir: &Path) -> DiskVamanaIndex {
    let ids: Vec<u64> = (0..64).collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| row(i)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    let mut idx = DiskVamanaIndex::open(dir).unwrap();
    idx.set_auto_flush(false);
    add_rows(&mut idx, 1000);
    idx
}

fn add_rows(idx: &mut DiskVamanaIndex, from: u64) {
    for id in from..from + 8 {
        idx.insert(id, &row(id)).unwrap();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Caller {
    Inline,
    Finish,
    DeletePatch,
}

pub(super) fn maintain(idx: &mut DiskVamanaIndex, dir: &Path, caller: Caller) -> FinishResult {
    match caller {
        Caller::Inline => idx.consolidate(),
        Caller::Finish => {
            let built = idx
                .consolidate_begin()?
                .expect("a fold to run")
                .build(dir)?;
            idx.consolidate_finish(built)
        }
        Caller::DeletePatch => {
            let built = idx
                .delete_patch_begin()?
                .expect("a dead base row to reclaim")
                .build(dir)?;
            idx.delete_patch_finish(built)
        }
    }
}

/// Not converted to `fsx` yet: compared neither way.
fn outside_protocol(path: &str) -> bool {
    let first = path.split('/').next().unwrap_or("");
    first.starts_with("delta.log") || first.starts_with("run-")
}

/// Files and directories under `dir`, by path relative to it.
fn on_disk(dir: &Path) -> (BTreeMap<String, Vec<u8>>, BTreeSet<String>) {
    let (mut files, mut dirs) = (BTreeMap::new(), BTreeSet::new());
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
            if p.is_dir() {
                dirs.insert(rel);
                stack.push(p);
            } else {
                files.insert(rel, std::fs::read(&p).unwrap());
            }
        }
    }
    (files, dirs)
}

/// The recorded operations, replayed on the recorded starting state, give
/// the protocol's files on disk: none missing, none extra, same bytes.
pub(super) fn replay_matches_disk(dir: &Path, trace: &super::fsx::Trace, what: &str) -> Vec<Op> {
    let ops = trace.ops().unwrap_or_else(|e| panic!("{what}: {e}"));
    let replayed = live(&trace.initial, &ops);
    let (files, dirs) = on_disk(dir);
    let keep = |p: &&String| !outside_protocol(p);
    let want_files: BTreeMap<&String, &Vec<u8>> = files.iter().filter(|(p, _)| keep(p)).collect();
    let got_files: BTreeMap<&String, &Vec<u8>> =
        replayed.files.iter().filter(|(p, _)| keep(p)).collect();
    let names = |m: &BTreeMap<&String, &Vec<u8>>| {
        m.keys()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        names(&got_files),
        names(&want_files),
        "{what}: replayed files differ from the disk"
    );
    for (p, bytes) in &want_files {
        assert!(
            got_files[p] == *bytes,
            "{what}: {p} replayed with other bytes"
        );
    }
    let want_dirs: BTreeSet<&String> = dirs.iter().filter(keep).collect();
    let got_dirs: BTreeSet<&String> = replayed.dirs.iter().filter(keep).collect();
    assert_eq!(
        got_dirs, want_dirs,
        "{what}: replayed directories differ from the disk"
    );
    ops
}

/// The slot directory `CURRENT` names ("g0", "g1"), if there is one.
fn current(dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir.join("CURRENT"))
        .ok()
        .map(|s| format!("g{}", s.trim()))
}

fn failed(trace: &super::fsx::Trace, prefix: &str) -> bool {
    trace
        .events
        .iter()
        .any(|e| matches!(e, Event::Failed { what, .. } if what.starts_with(prefix)))
}

/// Every caller that installs a base, from the legacy flat layout and from
/// the slot layout: the replay of what it did is what it left.
#[test]
fn recorded_protocol_matches_its_live_files() {
    for slotted in [false, true] {
        for caller in [Caller::Inline, Caller::Finish, Caller::DeletePatch] {
            let what = format!("{caller:?}, {}", if slotted { "slots" } else { "flat" });
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path().join("v");
            let mut idx = index(&dir);
            if slotted {
                idx.consolidate().unwrap().expect_clean();
                add_rows(&mut idx, 2000);
            }
            if caller == Caller::DeletePatch {
                idx.delete(1).unwrap();
            }
            let rec = record(&dir);
            maintain(&mut idx, &dir, caller).unwrap().expect_clean();
            let trace = rec.finish();
            let ops = replay_matches_disk(&dir, &trace, &what);
            assert!(
                ops.iter()
                    .any(|op| matches!(op, Op::Rename { to, .. } if to == "CURRENT")),
                "{what}: no CURRENT publication was recorded"
            );
        }
    }
}

/// The base files go through a buffered writer: every write of each file
/// reaches the inode the recording created, all of them before that inode's
/// sync.
#[test]
fn buffered_base_writes_reach_the_recorded_inode() {
    for caller in [Caller::Inline, Caller::Finish, Caller::DeletePatch] {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("v");
        let mut idx = index(&dir);
        idx.consolidate().unwrap().expect_clean();
        add_rows(&mut idx, 2000);
        if caller == Caller::DeletePatch {
            idx.delete(1).unwrap();
        }
        let rec = record(&dir);
        maintain(&mut idx, &dir, caller).unwrap().expect_clean();
        let trace = rec.finish();
        let ops = replay_matches_disk(&dir, &trace, &format!("{caller:?}"));
        let staging: Vec<u32> = ops
            .iter()
            .filter_map(|op| match op {
                Op::Mkdir { dir: 0, name, ino }
                    if name.starts_with("consolidating-") || name.starts_with("patching-") =>
                {
                    Some(*ino)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            staging.len(),
            1,
            "{caller:?}: one staging directory per job"
        );
        for file in ["graph.vmn", "vectors.bin", "versions.bin", "base.id"] {
            let ino = ops
                .iter()
                .find_map(|op| match op {
                    Op::Create { dir, name, ino } if *dir == staging[0] && name == file => {
                        Some(*ino)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{caller:?}: {file} not created in the staging"));
            let writes: Vec<usize> = ops
                .iter()
                .enumerate()
                .filter(|(_, op)| matches!(op, Op::Write { ino: i, .. } if *i == ino))
                .map(|(p, _)| p)
                .collect();
            let sync = ops
                .iter()
                .position(|op| matches!(op, Op::SyncFile { ino: i } if *i == ino))
                .unwrap_or_else(|| panic!("{caller:?}: {file} never synced"));
            assert!(
                !writes.is_empty(),
                "{caller:?}: {file} has no recorded write"
            );
            assert!(
                writes.iter().all(|&w| w < sync),
                "{caller:?}: {file} written after its sync"
            );
        }
    }
}

/// A write that fails - outright, or after a short write - stops the
/// maintenance before anything publishes `CURRENT`; the index keeps serving
/// the base it had.
#[test]
fn failed_base_write_cannot_reach_current_publication() {
    for (fault, what) in [
        (Fault::Write(0), "failed write"),
        (Fault::Write(100), "short write, then failed"),
    ] {
        for caller in [Caller::Inline, Caller::Finish] {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path().join("v");
            let mut idx = index(&dir);
            idx.consolidate().unwrap().expect_clean();
            add_rows(&mut idx, 2000);
            let before = current(&dir);
            let rec = record(&dir);
            fail_next(fault);
            let out = maintain(&mut idx, &dir, caller);
            let trace = rec.finish();
            assert!(
                failed(&trace, "write"),
                "{what}, {caller:?}: the fault never fired"
            );
            // The write's own error, propagated - not a later check tripping
            // over what the failed write left behind.
            let err = out
                .err()
                .unwrap_or_else(|| panic!("{what}, {caller:?}: the maintenance reported success"));
            assert!(
                err.to_string().contains("injected write fault"),
                "{what}, {caller:?}: failed with {err}, not the write's error"
            );
            let ops = trace.ops().unwrap();
            assert!(
                !ops.iter()
                    .any(|op| matches!(op, Op::Rename { to, .. } if to == "CURRENT")),
                "{what}, {caller:?}: CURRENT published after a failed write"
            );
            assert_eq!(current(&dir), before, "{what}, {caller:?}");
            assert_eq!(
                idx.get(2000).unwrap(),
                Some(row(2000)),
                "{what}, {caller:?}: a row lost"
            );
        }
    }
}

/// The inactive slot left behind by a cleanup that failed after a certified
/// install. The next install must empty it before renaming into it: a
/// removal that fails - first, or after others succeeded - stops that
/// install before anything is published; a retry finishes the job and
/// adopts only files it wrote itself.
#[test]
fn a_failed_slot_cleanup_stops_the_install_and_a_retry_adopts_no_residue() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = index(&dir);
    idx.consolidate().unwrap().expect_clean(); // flat -> g0
    add_rows(&mut idx, 2000);
    // Into g1; the old g0 cannot be removed after the certified CURRENT.
    let rec = record(&dir);
    fail_next(Fault::Remove(0));
    let out = idx.consolidate().unwrap();
    let trace = rec.finish();
    assert!(failed(&trace, "remove"), "the fault never fired");
    assert!(out.cleanup_error().is_some());
    assert_eq!(current(&dir).as_deref(), Some("g1"));
    let stale_id = std::fs::read(dir.join("g0/base.id")).expect("the fixture needs g0 left behind");

    // Into g0 again: one file removed, the next refused.
    add_rows(&mut idx, 3000);
    let rec = record(&dir);
    fail_next(Fault::Remove(1));
    let out = idx.consolidate();
    let trace = rec.finish();
    assert!(failed(&trace, "remove"), "the fault never fired");
    assert!(
        out.is_err(),
        "an install over a half-emptied slot reported success"
    );
    // Nothing after the refused removal but the job's own staging cleanup:
    // no rename attempted, succeeded or not.
    let refused = trace
        .events
        .iter()
        .position(|e| matches!(e, Event::Failed { what, .. } if what.starts_with("remove")))
        .unwrap();
    let after = &trace.events[refused + 1..];
    assert!(
        !after
            .iter()
            .any(|e| matches!(e, Event::Did(Op::Rename { .. }))
                || matches!(e, Event::Failed { what, .. } if what.starts_with("rename"))),
        "the install went on after its cleanup failed: {after:?}"
    );
    assert_eq!(current(&dir).as_deref(), Some("g1"), "CURRENT moved");
    assert_eq!(idx.get(3000).unwrap(), Some(row(3000)), "a row lost");

    // The retry: every file in the new g0 was written by it.
    let rec = record(&dir);
    idx.consolidate().unwrap().expect_clean();
    let trace = rec.finish();
    let ops = replay_matches_disk(&dir, &trace, "retry");
    assert_eq!(current(&dir).as_deref(), Some("g0"));
    let staging = ops
        .iter()
        .find_map(|op| match op {
            Op::Mkdir { dir: 0, name, ino } if name.starts_with("consolidating-") => Some(*ino),
            _ => None,
        })
        .expect("the retry's staging");
    let written: BTreeSet<String> = ops
        .iter()
        .filter_map(|op| match op {
            Op::Create { dir, name, .. } if *dir == staging => Some(name.clone()),
            _ => None,
        })
        .collect();
    let in_slot: BTreeSet<String> = std::fs::read_dir(dir.join("g0"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        in_slot.is_subset(&written),
        "files the retry did not write: {:?}",
        in_slot.difference(&written).collect::<Vec<_>>()
    );
    assert_ne!(
        std::fs::read(dir.join("g0/base.id")).unwrap(),
        stale_id,
        "the stale base's identity survived"
    );
    drop(idx);
    let idx = DiskVamanaIndex::open(&dir).unwrap();
    assert_eq!(idx.get(3000).unwrap(), Some(row(3000)));
}

/// A job's staging that cannot be removed when the job is dropped stays
/// where it is: reported, never adopted by a later install, never renamed.
#[test]
fn a_staging_that_cannot_be_removed_is_left_and_never_adopted() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = index(&dir);
    idx.consolidate().unwrap().expect_clean();
    add_rows(&mut idx, 2000);
    let built = idx
        .consolidate_begin()
        .unwrap()
        .expect("a fold to run")
        .build(&dir)
        .unwrap();
    let leftover: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("consolidating-"))
        .collect();
    assert_eq!(leftover.len(), 1);
    let rec = record(&dir);
    fail_next(Fault::Remove(0));
    drop(built);
    let trace = rec.finish();
    assert!(failed(&trace, "remove"), "the fault never fired");
    assert!(
        dir.join(&leftover[0]).is_dir(),
        "the fixture needs the staging left behind"
    );
    let left: Vec<String> = std::fs::read_dir(dir.join(&leftover[0]))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let left_id = std::fs::read(dir.join(&leftover[0]).join("base.id")).unwrap_or_else(|e| {
        panic!(
            "leftover staging without base.id ({e}): {left:?}; events {:?}",
            trace.events
        )
    });

    let rec = record(&dir);
    idx.consolidate().unwrap().expect_clean();
    let trace = rec.finish();
    let ops = replay_matches_disk(&dir, &trace, "after a staging left behind");
    assert!(
        !ops.iter()
            .any(|op| matches!(op, Op::Rename { from, .. } if *from == leftover[0])),
        "the leftover staging was renamed"
    );
    let slot = current(&dir).unwrap();
    assert_ne!(
        std::fs::read(dir.join(&slot).join("base.id")).unwrap(),
        left_id,
        "the leftover was adopted"
    );
    assert!(
        dir.join(&leftover[0]).is_dir(),
        "the leftover is not the install's to remove"
    );
}

// --- The segment a background job opens from its staging --------------------
//
// A background consolidate or delete patch needs only the base segment it
// wrote. Opening the staging as a whole index did maintenance and started a
// WAL that then travelled into the published slot; opening the segment
// directly must give the same segment.

use std::os::unix::fs::FileExt;

use super::format::save_segment;
use super::{HEADER_LEN, QuantKind, Segment, open_segment};

const TIER: QuantKind = QuantKind::TurboQuant { bits: 2 };

/// A base in `dir`: 64 rows with versions, nothing else.
fn saved_base(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let ids: Vec<u64> = (0..64).collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| row(i)).collect();
    let versions: Vec<u64> = (0..64).map(|i| i % 5 + 1).collect();
    save_segment(
        &VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default()),
        dir,
        &versions,
    )
    .unwrap();
}

/// A copy with each file's modification time kept: the tier cache is keyed on
/// its source's mtime, and `std::fs::copy` keeps it on one platform and not on
/// another, which is not what these tests are about.
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let target = to.join(e.file_name());
        std::fs::copy(e.path(), &target).unwrap();
        let modified = e.metadata().unwrap().modified().unwrap();
        std::fs::File::options()
            .write(true)
            .open(&target)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(modified))
            .unwrap();
    }
}

fn f32_row(seg: &Segment, dim: usize, row: usize) -> Vec<u8> {
    let mut b = vec![0u8; dim * 4];
    seg.vectors_file
        .read_exact_at(&mut b, (HEADER_LEN + row * dim * 4) as u64)
        .unwrap();
    b
}

fn same_segment(a: (&Segment, usize, usize), b: (&Segment, usize, usize), what: &str) {
    let ((a, adim, al), (b, bdim, bl)) = (a, b);
    assert_eq!(
        (a.main_n, adim, al),
        (b.main_n, bdim, bl),
        "{what}: size, dim, l_search"
    );
    assert_eq!(a.ids, b.ids, "{what}: ids");
    assert_eq!(a.versions, b.versions, "{what}: versions");
    assert_eq!(a.medoid, b.medoid, "{what}: medoid");
    assert_eq!(a.id, b.id, "{what}: base identity");
    for r in 0..a.main_n as usize {
        assert_eq!(
            a.nodes.neighbors(r),
            b.nodes.neighbors(r),
            "{what}: neighbours of row {r}"
        );
        assert_eq!(
            f32_row(a, adim, r),
            f32_row(b, bdim, r),
            "{what}: vector of row {r}"
        );
    }
    for q in [row(3), row(40), row(7777)] {
        let (ca, cb) = (a.quant.quantize_query(&q), b.quant.quantize_query(&q));
        for r in 0..a.main_n as usize {
            assert_eq!(
                a.quant.proxy_rescore(r, &ca),
                b.quant.proxy_rescore(r, &cb),
                "{what}: proxy score of row {r}"
            );
        }
    }
}

/// The segment opened directly equals the one the whole-index opening
/// yields, from two separate copies of one base (neither opening prepares
/// the other's cache), with the tier cache absent and present. The direct
/// opening writes nothing but the tier cache, through `fsx`.
#[test]
fn opening_the_segment_equals_opening_the_whole_index() {
    for cached in [false, true] {
        let what = if cached {
            "cache present"
        } else {
            "cache absent"
        };
        let tmp = tempfile::tempdir().unwrap();
        let pristine = tmp.path().join("base");
        saved_base(&pristine);
        if cached {
            open_segment(&pristine, TIER, false, false, true, crate::Space::Cosine).unwrap();
            assert!(
                pristine.join(super::TIER_CACHE_FILE).is_file(),
                "{what}: fixture"
            );
        }
        let (whole, direct) = (tmp.path().join("whole"), tmp.path().join("direct"));
        copy_dir(&pristine, &whole);
        copy_dir(&pristine, &direct);
        let a = DiskVamanaIndex::open_with_tier(&whole, TIER).unwrap();
        let rec = record(&direct);
        let (b, bdim, bl) =
            open_segment(&direct, TIER, false, false, true, crate::Space::Cosine).unwrap();
        let trace = rec.finish();
        same_segment((&a.base, a.dim, a.l_search), (&b, bdim, bl), what);
        let ops = trace.ops().unwrap_or_else(|e| panic!("{what}: {e}"));
        let created: Vec<&String> = ops
            .iter()
            .filter_map(|op| match op {
                Op::Create { name, .. } => Some(name),
                _ => None,
            })
            .collect();
        assert!(
            created
                .iter()
                .all(|n| n.starts_with(super::TIER_CACHE_FILE)),
            "{what}: the direct opening created {created:?}"
        );
        assert_eq!(
            !created.is_empty(),
            !cached,
            "{what}: a cache written iff there was none"
        );
        let names: BTreeSet<String> = std::fs::read_dir(&direct)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !names.contains(super::DELTA_LOG_FILE),
            "{what}: the direct opening left a WAL"
        );
    }
}

/// What a background job may leave in its staging, and so in the slot it
/// publishes: the base and its optional tier cache - no WAL, no run state,
/// no CURRENT of its own. The slot also holds the fold floor, which the
/// finish writes into the staging just before the install.
const BASE_ARTIFACTS: [&str; 6] = [
    "graph.vmn",
    "vectors.bin",
    "versions.bin",
    "base.id",
    "tier.cache.bin",
    "fold.floor",
];

fn only_base_artifacts(dir: &Path, what: &str) {
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap();
        let name = e.file_name().to_string_lossy().into_owned();
        assert!(
            e.path().is_file() && BASE_ARTIFACTS.contains(&name.as_str()),
            "{what}: {name} in {}",
            dir.display()
        );
    }
}

/// Both background jobs, the staging after the build and the slot after the
/// publication; then the segment the build opened keeps serving across the
/// rename, and a reopen gives the same rows and versions.
#[test]
fn a_background_job_publishes_only_the_base_and_its_segment_survives_the_rename() {
    for caller in [Caller::Finish, Caller::DeletePatch] {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("v");
        let mut idx = index(&dir);
        idx.consolidate().unwrap().expect_clean();
        for id in 2000..2008_u64 {
            idx.insert_versioned(id, &row(id), crate::VectorVersion::new(7))
                .unwrap();
        }
        if caller == Caller::DeletePatch {
            idx.delete(1).unwrap();
        }
        let expected: Vec<(u64, Option<Vec<f32>>, u64)> = (0..64)
            .chain(1000..1008)
            .chain(2000..2008)
            .map(|id| (id, idx.get(id).unwrap(), idx.known_version(id)))
            .collect();
        let check = |idx: &DiskVamanaIndex, when: &str| {
            for (id, v, ver) in &expected {
                assert_eq!(idx.get(*id).unwrap(), *v, "{caller:?} {when}: row {id}");
                if v.is_some() {
                    assert_eq!(
                        idx.known_version(*id),
                        *ver,
                        "{caller:?} {when}: version of {id}"
                    );
                }
            }
        };
        let out = match caller {
            Caller::Finish => {
                let built = idx
                    .consolidate_begin()
                    .unwrap()
                    .expect("a fold")
                    .build(&dir)
                    .unwrap();
                only_base_artifacts(&built.staging.path, &format!("{caller:?} staging"));
                idx.consolidate_finish(built)
            }
            Caller::DeletePatch => {
                let built = idx
                    .delete_patch_begin()
                    .unwrap()
                    .expect("a dead base row")
                    .build(&dir)
                    .unwrap();
                only_base_artifacts(&built.staging.path, &format!("{caller:?} staging"));
                idx.delete_patch_finish(built)
            }
            Caller::Inline => unreachable!(),
        };
        out.unwrap().expect_clean();
        only_base_artifacts(
            &dir.join(current(&dir).unwrap()),
            &format!("{caller:?} slot"),
        );
        check(&idx, "after the publication");
        drop(idx);
        check(&DiskVamanaIndex::open(&dir).unwrap(), "after a reopen");
    }
}

/// A slot published by an older build, with the empty WAL it carried, still
/// opens and serves; the next install replaces it as usual.
#[test]
fn a_slot_with_the_old_spurious_wal_still_opens() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v");
    let mut idx = index(&dir);
    idx.consolidate().unwrap().expect_clean();
    drop(idx);
    let slot = dir.join(current(&dir).unwrap());
    std::fs::write(slot.join(super::DELTA_LOG_FILE), b"").unwrap();
    let mut idx = DiskVamanaIndex::open(&dir).unwrap();
    idx.set_auto_flush(false);
    for id in (0..64).chain(1000..1008) {
        assert_eq!(idx.get(id).unwrap(), Some(row(id)), "row {id}");
    }
    add_rows(&mut idx, 2000);
    let built = idx
        .consolidate_begin()
        .unwrap()
        .expect("a fold")
        .build(&dir)
        .unwrap();
    idx.consolidate_finish(built).unwrap().expect_clean();
    assert_eq!(idx.get(2003).unwrap(), Some(row(2003)));
}

/// A read-only open records no operation that changes the file system and
/// leaves the directory as it found it, residues included: an orphan
/// staging, a run without its marker, a slot without its tier cache (which a
/// writable open would write back). The recorder sees only the writers
/// converted to `fsx`; the comparison of the disk before and after covers the
/// rest.
#[test]
fn a_read_only_open_records_no_mutation_and_leaves_the_directory_as_it_was() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    // The tier with a cache on disk, so a writable open has one to write.
    let ids: Vec<u64> = (0..64).collect();
    let vectors: Vec<f32> = ids.iter().flat_map(|&i| row(i)).collect();
    VamanaIndex::build(vectors, ids, DIM, &VamanaConfig::default())
        .save(dir)
        .unwrap();
    let mut idx = DiskVamanaIndex::open_with_tier(dir, TIER).unwrap();
    idx.set_auto_flush(false);
    add_rows(&mut idx, 1000);
    idx.consolidate().unwrap().expect_clean();
    add_rows(&mut idx, 2000);
    let built = idx
        .flush_begin()
        .unwrap()
        .expect("a delta to flush")
        .build(dir)
        .unwrap();
    idx.flush_finish(built).unwrap().expect_clean();
    add_rows(&mut idx, 3000);
    assert!(idx.delete(3).unwrap());
    drop(idx);
    std::fs::create_dir(dir.join("consolidating-00000000deadbeef")).unwrap();
    std::fs::write(
        dir.join("consolidating-00000000deadbeef").join("partial"),
        b"x",
    )
    .unwrap();
    std::fs::create_dir(dir.join("run-99")).unwrap();
    let slot = dir.join(current(dir).expect("a published slot"));
    let cache = slot.join(super::format::TIER_CACHE_FILE);
    assert!(cache.is_file(), "fixture: the slot's tier cache");
    std::fs::remove_file(&cache).unwrap();
    let before = on_disk(dir);

    let recording = record(dir);
    let ro = DiskVamanaIndex::open_with_tier_full_read_only(dir, TIER, false, false).unwrap();
    assert_eq!(
        (ro.run_count(), ro.delta_len(), ro.tombstone_count()),
        (1, 8, 1),
        "the fixture's layers"
    );
    assert!(ro.get(2001).unwrap().is_some());
    let trace = recording.finish();
    drop(ro);

    let changes: Vec<&Event> = trace
        .events
        .iter()
        .filter(|e| !matches!(e, Event::Failed { .. }))
        .collect();
    assert!(
        changes.is_empty(),
        "a read-only open changed the file system: {changes:?}"
    );
    assert_eq!(on_disk(dir), before, "the directory is not as it was");
}

/// An index created empty is whole in every state a crash after its
/// creation returns can leave: `CURRENT`, the base's graph and vectors, and a
/// V3 delta log - each file with its bytes, each name in its directory,
/// including the index's own name in the directory that holds it. The
/// server commits the index to its registry right after: a registry naming
/// an index a crash could have left half-made is a store that will not open.
#[test]
fn a_created_index_is_whole_in_every_state_a_crash_after_it_can_leave() {
    use super::crash_model::explore;
    let tmp = tempfile::tempdir().unwrap();
    let rec = record(tmp.path());
    let created = DiskVamanaIndex::create_empty(&tmp.path().join("v"), DIM, 64);
    let trace = rec.finish();
    created.unwrap();
    let ops = trace.ops().unwrap_or_else(|e| panic!("{e}"));
    let last = ops.len();
    let report = explore(&trace.initial, &ops, 2_000_000, &mut |point, tree| {
        if point != last {
            return Ok(());
        }
        for f in [
            "v/CURRENT",
            "v/g0/graph.vmn",
            "v/g0/vectors.bin",
            "v/delta.log",
        ] {
            let Some(bytes) = tree.files.get(f) else {
                return Err(format!("{f} missing"));
            };
            if bytes.is_empty() {
                return Err(format!("{f} empty"));
            }
        }
        if !tree.files["v/delta.log"].starts_with(b"SKWL\x03") {
            return Err("the delta log is not V3".into());
        }
        Ok(())
    });
    assert!(report.complete, "the exploration stopped early: {report:?}");
    assert!(report.violations.is_empty(), "{:?}", report.violations);
}
