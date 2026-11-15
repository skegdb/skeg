// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Independent boundary checks for the filesystem recorder.
#[path = "../src/vamana/crash_model.rs"]
mod crash_model;
#[path = "../src/vamana/fsx.rs"]
mod fsx;

use std::io::Write;

#[test]
fn a_handle_from_another_thread_cannot_alias_this_recording() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().to_path_buf();
    let mut file = std::thread::spawn(move || {
        let recording = fsx::record(&root);
        let mut file = fsx::create(&root.join("z")).unwrap();
        file.write_all(b"old").unwrap();
        recording.finish().ops().unwrap();
        file
    })
    .join()
    .unwrap();
    // Initial scanning gives `a` the inode formerly assigned to `z`.
    std::fs::write(tmp.path().join("a"), b"keep").unwrap();
    let recording = fsx::record(tmp.path());
    file.write_all(b"new").unwrap();
    let trace = recording.finish();
    if let Ok(ops) = trace.ops() {
        let replay = crash_model::live(&trace.initial, &ops);
        for name in ["a", "z"] {
            assert_eq!(
                replay.files[name],
                std::fs::read(tmp.path().join(name)).unwrap(),
                "an accepted trace confused sessions on different threads"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn recursive_removal_does_not_follow_a_root_symlink() {
    let tmp = tempfile::tempdir().unwrap();
    let target = tmp.path().join("target");
    std::fs::create_dir(&target).unwrap();
    std::fs::write(target.join("keep"), b"keep").unwrap();
    let control = tmp.path().join("std-control");
    std::os::unix::fs::symlink(&target, &control).unwrap();
    std::fs::remove_dir_all(&control).unwrap();
    assert!(target.join("keep").exists(), "std control changed target");
    let link = tmp.path().join("staging");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let _result = fsx::remove_dir_all(&link);
    assert_eq!(
        std::fs::read(target.join("keep")).ok().as_deref(),
        Some(b"keep".as_slice()),
        "cleanup followed the root symlink and deleted another directory's contents"
    );
}

#[test]
fn initial_hard_links_are_preserved_or_the_trace_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("a"), b"old").unwrap();
    std::fs::hard_link(tmp.path().join("a"), tmp.path().join("b")).unwrap();
    let recording = fsx::record(tmp.path());
    fsx::write(&tmp.path().join("a"), b"new").unwrap();
    let trace = recording.finish();
    if let Ok(ops) = trace.ops() {
        let replay = crash_model::live(&trace.initial, &ops);
        for name in ["a", "b"] {
            assert_eq!(
                replay.files[name],
                std::fs::read(tmp.path().join(name)).unwrap(),
                "an accepted trace split one inode into independent files"
            );
        }
    }
}

#[test]
fn writes_through_a_preexisting_handle_cannot_disappear_from_a_trace() {
    let tmp = tempfile::tempdir().unwrap();
    let mut file = fsx::create(&tmp.path().join("f")).unwrap();
    file.write_all(b"old").unwrap();
    let recording = fsx::record(tmp.path());
    file.write_all(b"new").unwrap();
    file.sync_all().unwrap();
    let trace = recording.finish();
    if let Ok(ops) = trace.ops() {
        let replay = crash_model::live(&trace.initial, &ops);
        assert_eq!(
            replay.files["f"],
            std::fs::read(tmp.path().join("f")).unwrap(),
            "successful I/O through fsx was silently omitted"
        );
    }
}

#[test]
fn dropping_a_recording_clears_its_pending_fault() {
    let tmp = tempfile::tempdir().unwrap();
    {
        let _recording = fsx::record(tmp.path());
        fsx::fail_next(fsx::Fault::Sync);
    }
    let recording = fsx::record(tmp.path());
    let mut file = fsx::create(&tmp.path().join("f")).unwrap();
    file.write_all(b"ok").unwrap();
    let synced = file.sync_all();
    let _trace = recording.finish();
    assert!(
        synced.is_ok(),
        "fault from an abandoned scenario contaminated the next one"
    );
}

#[test]
fn a_remove_fault_lets_n_removals_through_and_refuses_the_next_before_it_happens() {
    let tmp = tempfile::tempdir().unwrap();
    for f in ["a", "b", "c"] {
        std::fs::write(tmp.path().join(f), b"x").unwrap();
    }
    let recording = fsx::record(tmp.path());
    fsx::fail_next(fsx::Fault::Remove(1));
    let first = fsx::remove_file(&tmp.path().join("a"));
    let second = fsx::remove_file(&tmp.path().join("b"));
    let third = fsx::remove_file(&tmp.path().join("c"));
    let _trace = recording.finish();
    assert!(first.is_ok());
    assert!(
        second
            .unwrap_err()
            .to_string()
            .contains("injected remove fault")
    );
    assert!(
        tmp.path().join("b").exists(),
        "the refused removal took effect"
    );
    assert!(third.is_ok(), "the fault fires once");
}
