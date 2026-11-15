// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Creating the conversion's destination: born marked, never replacing an
//! existing path, never inside the source.

use std::path::{Path, PathBuf};

use super::*;
use crate::convert::lock_source;

/// A minimal source: one shard directory with its lock file.
fn source(root: &Path) {
    std::fs::create_dir_all(root.join("shard-0")).unwrap();
    std::fs::write(root.join("shard-0").join(skeg_platform::LOCK_FILE), b"").unwrap();
}

/// Everything under `dir` by name, sorted: what a failed creation must leave
/// as it found.
fn names(dir: &Path) -> Vec<std::ffi::OsString> {
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    v.sort();
    v
}

fn probe(dst: &Path, stage: Stage, f: impl FnOnce() -> io::Result<()> + Send + 'static) {
    PROBES.lock().push((dst.to_path_buf(), stage, Box::new(f)));
}

#[test]
fn a_destination_is_born_marked_and_no_server_opens_it() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    let locks = lock_source(src.path()).unwrap();
    let dst = out.path().join("converted");
    let mark = skeg_platform::sync_log::mark();
    let made = create_destination(&locks, &dst).unwrap();
    assert_eq!(made.path(), dst);
    assert_eq!(
        names(&dst),
        vec![std::ffi::OsString::from(CONVERTING)],
        "only the marker"
    );
    assert_eq!(
        names(out.path()),
        vec![std::ffi::OsString::from("converted")],
        "no hidden leftovers"
    );
    let e = crate::conversion_marker::gate(&dst).unwrap_err();
    assert!(e.to_string().contains("did not conclude"), "{e}");
    // Synced, in order, the resources themselves: the marker, the directory
    // holding it (renamed to the destination), the parent.
    use std::os::unix::fs::MetadataExt;
    let id = |p: &Path| {
        let m = std::fs::symlink_metadata(p).unwrap();
        (m.dev(), m.ino())
    };
    let (marker, dir, parent) = (id(&dst.join(CONVERTING)), id(&dst), id(out.path()));
    assert_eq!(
        skeg_platform::sync_log::since(mark, &[marker, dir, parent]),
        vec![marker, dir, parent],
        "each resource synced, in order"
    );
    // Durable in order: the marker, the directory holding it, the rename,
    // the parent.
    let events: Vec<DestEvent> = EVENTS
        .lock()
        .iter()
        .filter(|(p, _)| *p == dst)
        .map(|(_, e)| e.clone())
        .collect();
    assert_eq!(
        events,
        vec![
            DestEvent::MarkerSynced,
            DestEvent::TempSynced,
            DestEvent::Renamed,
            DestEvent::ParentSynced
        ]
    );
}

#[test]
fn an_existing_destination_is_refused_and_left_alone() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    let locks = lock_source(src.path()).unwrap();
    for existing in ["empty-dir", "a-file"] {
        let dst = out.path().join(existing);
        if existing == "a-file" {
            std::fs::write(&dst, b"kept").unwrap();
        } else {
            std::fs::create_dir(&dst).unwrap();
        }
        let before = names(out.path());
        // Refused before anything is made: no hidden directory, even briefly.
        let reached = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r = reached.clone();
        probe(&dst, Stage::TempMade, move || {
            r.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        });
        let e = create_destination(&locks, &dst).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::AlreadyExists, "{existing}: {e}");
        assert!(
            !reached.load(std::sync::atomic::Ordering::SeqCst),
            "{existing}: a hidden directory was made"
        );
        PROBES.lock().retain(|(p, _, _)| p != &dst);
        assert_eq!(names(out.path()), before, "{existing}: the parent changed");
    }
    assert_eq!(std::fs::read(out.path().join("a-file")).unwrap(), b"kept");
}

/// Inside the source, however it is named: directly, or through a link that
/// leads into it from outside.
#[test]
fn a_destination_inside_the_source_is_refused() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    std::os::unix::fs::symlink(src.path().join("shard-0"), out.path().join("alias")).unwrap();
    let locks = lock_source(src.path()).unwrap();
    for dst in [
        src.path().join("converted"),
        src.path().join("shard-0").join("converted"),
        out.path().join("alias").join("converted"),
    ] {
        let e = create_destination(&locks, &dst).unwrap_err();
        assert!(
            e.to_string().contains("inside the source"),
            "{}: {e}",
            dst.display()
        );
        assert!(!dst.exists(), "{} was created", dst.display());
    }
}

#[test]
fn a_destination_that_is_not_a_plain_new_name_is_refused() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    let locks = lock_source(src.path()).unwrap();
    for dst in [
        PathBuf::from("/"),
        out.path().join(".."),
        out.path().join("missing-parent").join("x"),
    ] {
        assert!(
            create_destination(&locks, &dst).is_err(),
            "{}",
            dst.display()
        );
    }
}

/// A destination that appears after the check - between it and the rename -
/// is not replaced: the creation fails, what appeared is left as it was, and
/// no hidden directory is left behind.
#[test]
fn a_destination_appearing_after_the_check_is_not_replaced() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    let locks = lock_source(src.path()).unwrap();
    // An empty directory is what an ordinary rename would silently replace.
    for (what, stage, empty) in [
        ("after the check", Stage::Checked, false),
        ("after the marker", Stage::MarkerWritten, false),
        ("empty, after the check", Stage::Checked, true),
        ("empty, after the marker", Stage::MarkerWritten, true),
    ] {
        let dst = out
            .path()
            .join(format!("converted-{}", what.replace([' ', ','], "-")));
        let appears = dst.clone();
        probe(&dst, stage, move || {
            std::fs::create_dir(&appears)?;
            if !empty {
                std::fs::write(appears.join("someone-else"), b"theirs")?;
            }
            Ok(())
        });
        let e = create_destination(&locks, &dst).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::AlreadyExists, "{what}: {e}");
        let expected: Vec<std::ffi::OsString> = if empty {
            vec![]
        } else {
            vec!["someone-else".into()]
        };
        assert_eq!(names(&dst), expected, "{what}: replaced");
    }
    let hidden: Vec<_> = names(out.path())
        .into_iter()
        .filter(|n| n.to_string_lossy().starts_with('.'))
        .collect();
    assert!(hidden.is_empty(), "hidden leftovers: {hidden:?}");
}

/// Stopped at any stage before the rename, the final path holds nothing and
/// nothing hidden is left; stopped after it, the final path holds a
/// directory marked `CONVERTING`, which no open takes. Never an empty
/// directory at the final path.
#[test]
fn stopped_at_any_stage_the_final_path_is_nothing_or_marked() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    let locks = lock_source(src.path()).unwrap();
    for stage in [
        Stage::Checked,
        Stage::TempMade,
        Stage::MarkerWritten,
        Stage::Renamed,
    ] {
        let dst = out.path().join(format!("converted-{stage:?}"));
        // What a crash at this moment would leave, seen before anything
        // cleans up: nothing at the final path, or a directory marked.
        let (seen, at_dst) = (
            std::sync::Arc::new(parking_lot::Mutex::new(None)),
            dst.clone(),
        );
        let record = seen.clone();
        probe(&dst, stage, move || {
            *record.lock() = Some(!at_dst.exists() || at_dst.join(CONVERTING).is_file());
            Err(io::Error::other("stopped here"))
        });
        assert!(create_destination(&locks, &dst).is_err(), "{stage:?}");
        assert_eq!(
            *seen.lock(),
            Some(true),
            "{stage:?}: a crash here leaves an unmarked directory"
        );
        if stage == Stage::Renamed {
            assert_eq!(
                names(&dst),
                vec![std::ffi::OsString::from(CONVERTING)],
                "{stage:?}"
            );
            assert!(
                crate::conversion_marker::gate(&dst).is_err(),
                "{stage:?}: opened"
            );
        } else {
            assert!(!dst.exists(), "{stage:?}: something at the final path");
        }
    }
    let hidden: Vec<_> = names(out.path())
        .into_iter()
        .filter(|n| n.to_string_lossy().starts_with('.'))
        .collect();
    assert!(hidden.is_empty(), "hidden leftovers: {hidden:?}");
}

/// Every sync is made, and its failure fails the creation: before the rename
/// nothing is published, after it the destination stays marked.
#[test]
fn every_sync_is_made_and_its_failure_counts() {
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    let locks = lock_source(src.path()).unwrap();
    for step in [
        DestEvent::MarkerSynced,
        DestEvent::TempSynced,
        DestEvent::ParentSynced,
    ] {
        let dst = out.path().join(format!("converted-{step:?}"));
        FAIL_SYNC.lock().push((dst.clone(), step.clone()));
        assert!(
            create_destination(&locks, &dst).is_err(),
            "{step:?}: a failed sync went unreported"
        );
        if step == DestEvent::ParentSynced {
            assert!(
                crate::conversion_marker::gate(&dst).is_err(),
                "{step:?}: opened"
            );
        } else {
            assert!(!dst.exists(), "{step:?}: published");
        }
    }
    let hidden: Vec<_> = names(out.path())
        .into_iter()
        .filter(|n| n.to_string_lossy().starts_with('.'))
        .collect();
    assert!(hidden.is_empty(), "hidden leftovers: {hidden:?}");
}

/// A hidden directory that cannot be removed after a failure is reported in
/// the error, with its path - never left behind in silence.
#[test]
fn a_hidden_directory_left_behind_is_reported() {
    use std::os::unix::fs::PermissionsExt;
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    let locks = lock_source(src.path()).unwrap();
    let dst = out.path().join("converted");
    let parent = out.path().to_path_buf();
    probe(&dst, Stage::MarkerWritten, move || {
        // The parent can no longer lose an entry: the hidden directory stays.
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o555))?;
        Err(io::Error::other("stopped here"))
    });
    let e = create_destination(&locks, &dst).unwrap_err();
    std::fs::set_permissions(out.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(e.to_string().contains("was left behind"), "{e}");
    let hidden: Vec<_> = names(out.path())
        .into_iter()
        .filter(|n| n.to_string_lossy().starts_with('.'))
        .collect();
    assert_eq!(hidden.len(), 1, "the residue the error names: {hidden:?}");
    assert!(
        out.path().join(&hidden[0]).join(CONVERTING).is_file(),
        "left behind unmarked"
    );
    assert!(
        matches!(e.reached, Reached::HiddenLeft { marked: true, .. }),
        "{e:?}"
    );
    assert!(e.to_string().contains(&*hidden[0].to_string_lossy()), "{e}");
    assert!(!dst.exists());
}

/// A residue that could not be marked again is reported as such - not as
/// protected.
#[test]
fn a_residue_that_cannot_be_marked_again_says_so() {
    use std::os::unix::fs::PermissionsExt;
    let (src, out) = (
        tempfile::TempDir::new().unwrap(),
        tempfile::TempDir::new().unwrap(),
    );
    source(src.path());
    let locks = lock_source(src.path()).unwrap();
    let dst = out.path().join("converted");
    let parent = out.path().to_path_buf();
    probe(&dst, Stage::MarkerWritten, move || {
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o555))?;
        Err(io::Error::other("stopped here"))
    });
    probe(&dst, Stage::Remark, || Err(io::Error::other("cannot mark")));
    let e = create_destination(&locks, &dst).unwrap_err();
    std::fs::set_permissions(out.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    assert!(
        matches!(e.reached, Reached::HiddenLeft { marked: false, .. }),
        "{e:?}"
    );
    assert!(e.to_string().contains("NOT known to be marked"), "{e}");
}
