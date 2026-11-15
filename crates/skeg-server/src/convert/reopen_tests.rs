// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A store the fixture has just closed, locked again: a lock on its way out
//! is waited for, a holder that stays is refused once the wait has passed,
//! a refusal frees the shards already locked, and the public source lock
//! still refuses at once.

use std::path::Path;
use std::time::Instant;

use super::{REOPEN_WAIT, lock_reopened, lock_source, test_store};

fn store(shards: usize) -> tempfile::TempDir {
    let d = tempfile::TempDir::new().unwrap();
    test_store::write(d.path(), shards, &[]);
    d
}

fn hold(root: &Path, shard: usize) -> skeg_platform::DirLock {
    skeg_platform::DirLock::acquire_exclusive(&root.join(format!("shard-{shard}"))).unwrap()
}

#[test]
fn a_lock_released_within_the_wait_is_reopened() {
    let src = store(1);
    let held = hold(src.path(), 0);
    assert_eq!(
        lock_source(src.path()).err().map(|e| e.kind()),
        Some(std::io::ErrorKind::WouldBlock),
        "the lock is not held"
    );
    // Released by the reopen's own first refusal: the reopen has found the
    // lock held before it is let go, whatever the scheduler does.
    let refused = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = std::sync::Arc::clone(&refused);
    super::SHARD_BUSY.lock().push((
        src.path().to_path_buf(),
        Box::new(move || {
            seen.store(true, std::sync::atomic::Ordering::Release);
            drop(held);
        }),
    ));
    let reopened = lock_reopened(src.path());
    assert!(
        refused.load(std::sync::atomic::Ordering::Acquire),
        "the reopen never found the lock held"
    );
    assert!(reopened.is_ok(), "{:?}", reopened.err());
}

#[test]
fn a_holder_that_stays_is_refused_once_the_wait_has_passed() {
    let src = store(1);
    let _held = hold(src.path(), 0);
    let t = Instant::now();
    let refused = lock_reopened(src.path());
    let waited = t.elapsed();
    assert_eq!(
        refused.err().map(|e| e.kind()),
        Some(std::io::ErrorKind::WouldBlock)
    );
    // Timed bounds: the wait's floor is exact, its ceiling leaves the
    // scheduler room.
    assert!(
        waited >= REOPEN_WAIT,
        "refused after {waited:?}, before the wait"
    );
    assert!(
        waited < REOPEN_WAIT * 4,
        "refused after {waited:?}, long past the wait"
    );
}

#[test]
fn a_shard_refused_frees_the_shards_already_locked() {
    let src = store(3);
    let held = hold(src.path(), 2);
    assert!(lock_reopened(src.path()).is_err());
    drop(held);
    // Shards 0 and 1 were taken before shard-2 refused: kept, they would
    // refuse this.
    let again = lock_reopened(src.path());
    assert!(
        again.is_ok(),
        "a shard taken before the refusal is still locked: {:?}",
        again.err()
    );
}

#[test]
fn a_held_source_is_refused_at_once() {
    let src = store(1);
    let _held = hold(src.path(), 0);
    let t = Instant::now();
    let refused = lock_source(src.path());
    let waited = t.elapsed();
    assert_eq!(
        refused.err().map(|e| e.kind()),
        Some(std::io::ErrorKind::WouldBlock)
    );
    assert!(
        waited < REOPEN_WAIT / 5,
        "the public source lock waited {waited:?}"
    );
}

/// Extra evidence, not the control: rounds of put then reopen while children
/// of this binary are spawned beside them; every reopen must succeed.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "stress: spawns children"]
async fn a_store_closed_beside_spawned_children_is_reopened() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let exe = std::env::current_exe().unwrap();
    let spawners: Vec<_> = (0..4)
        .map(|_| {
            let (stop, exe) = (std::sync::Arc::clone(&stop), exe.clone());
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Acquire) {
                    std::process::Command::new(&exe)
                        .args(["--exact", "no-such-test"])
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .status()
                        .unwrap();
                    n += 1;
                }
                n
            })
        })
        .collect();
    let mut failed = Vec::new();
    for round in 0..400 {
        let src = store(1);
        test_store::put(src.path(), 0, &[]).await;
        if let Err(e) = lock_reopened(src.path()) {
            failed.push((round, e.to_string()));
        }
    }
    stop.store(true, Ordering::Release);
    let spawned: u64 = spawners.into_iter().map(|h| h.join().unwrap()).sum();
    println!(
        "REOPEN-STRESS rounds=400 spawned={spawned} failed={}",
        failed.len()
    );
    assert!(failed.is_empty(), "{failed:?}");
}

/// A test run alone in a child runs there, not in the parent.
#[test]
fn a_test_alone_in_a_child_runs_there() {
    if super::alone_in_a_child("convert::reopen_tests::a_test_alone_in_a_child_runs_there") {
        return;
    }
    assert!(
        std::env::var_os(super::ALONE).is_some(),
        "the test ran in the parent"
    );
}

/// A child that fails fails the test that ran it.
#[test]
fn a_test_failing_in_its_child_fails() {
    assert!(
        std::env::var_os(super::ALONE).is_none(),
        "failing in the child"
    );
    let parent = std::panic::catch_unwind(|| {
        super::alone_in_a_child("convert::reopen_tests::a_test_failing_in_its_child_fails")
    });
    assert!(parent.is_err(), "the child's failure was not the test's");
}

/// A path that names no test runs nothing in the child, and is no pass.
#[test]
fn a_child_that_ran_no_test_fails() {
    let parent =
        std::panic::catch_unwind(|| super::alone_in_a_child("convert::reopen_tests::no_such_test"));
    assert!(parent.is_err(), "a child that ran nothing passed");
}

/// How long the negatives below give their child.
const NEGATIVE_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);

/// `test` alone in its child must fail within [`NEGATIVE_LIMIT`] for `why`,
/// and leave no process of its group alive.
fn fails_within_the_limit(test: &str, why: &str) {
    let started = Instant::now();
    let failed = std::panic::catch_unwind(|| super::alone_within(test, NEGATIVE_LIMIT))
        .expect_err("the child passed");
    let took = started.elapsed();
    let msg = failed.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(
        took < NEGATIVE_LIMIT + crate::test_child::DRAIN,
        "failed after {took:?}: {msg}"
    );
    assert!(msg.contains(why), "{msg}");
    let group: u32 = msg
        .strip_prefix("group ")
        .and_then(|s| s.split(':').next())
        .and_then(|g| g.parse().ok())
        .unwrap_or_else(|| panic!("no group in: {msg}"));
    assert!(
        !crate::test_child::group_alive(group),
        "group {group} still alive"
    );
}

/// A child that prints nothing and never ends fails its test within the
/// limit, and nothing of its own stays alive.
#[test]
fn a_silent_child_that_never_ends_fails_within_the_limit() {
    if std::env::var_os(super::ALONE).is_some() {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    }
    fails_within_the_limit(
        "convert::reopen_tests::a_silent_child_that_never_ends_fails_within_the_limit",
        "still running",
    );
}

/// A child that ends leaving a descendant holding its output fails its test
/// within the limit, and the descendant goes with it.
#[test]
fn a_child_whose_descendant_keeps_its_output_fails_within_the_limit() {
    if std::env::var_os(super::ALONE).is_some() {
        #[allow(clippy::zombie_processes)] // the descendant outlives this process on purpose
        std::process::Command::new("sleep")
            .arg("3600")
            .spawn()
            .unwrap();
        return;
    }
    fails_within_the_limit(
        "convert::reopen_tests::a_child_whose_descendant_keeps_its_output_fails_within_the_limit",
        "output still open",
    );
}
