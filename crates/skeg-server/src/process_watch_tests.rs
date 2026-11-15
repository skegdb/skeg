// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The process-wide watch, each case alone in a child process: there the
//! allocator's count is the case's own, every thread included.

use std::sync::{Arc, Barrier};

use crate::counting_allocator::{ProcessWatch, Watched};
use crate::memory::MemoryGovernor;

const CHILD: &str = "SKEG_TEST_PROCESS_WATCH";

/// Run `test` alone in a child process and read what its watch saw.
fn in_child(test: &str) -> Watched {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            &format!("process_watch_tests::{test}"),
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find_map(|l| l.split_once("PROCESS-WATCH ").map(|(_, m)| m.to_owned()))
        .unwrap_or_else(|| {
            panic!(
                "{test}: no watch\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            )
        });
    let field = |k: &str| {
        line.split(' ')
            .find_map(|f| f.strip_prefix(&format!("{k}=")))
            .unwrap()
            .parse::<i64>()
            .unwrap()
    };
    Watched {
        deficit: field("deficit"),
        unwatched: field("unwatched") as isize,
        credit: field("credit"),
    }
}

/// In the child: `case` runs on another thread, started and parked before
/// the watch so its own start is not in it.
fn watch(case: impl FnOnce(&Arc<MemoryGovernor>) + Send + 'static) {
    let governor = MemoryGovernor::unlimited_for_tests();
    let go = Arc::new(Barrier::new(2));
    let done = Arc::new(Barrier::new(2));
    let worker = std::thread::spawn({
        let (governor, go, done) = (Arc::clone(&governor), Arc::clone(&go), Arc::clone(&done));
        move || {
            // A first round outside the watch: a barrier allocates its lock
            // on first use on some platforms.
            go.wait();
            done.wait();
            go.wait();
            case(&governor);
            done.wait();
        }
    });
    go.wait();
    done.wait();
    let watch = ProcessWatch::arm(&governor);
    go.wait();
    done.wait();
    let seen = watch.finish();
    worker.join().unwrap();
    println!(
        "PROCESS-WATCH deficit={} unwatched={} credit={}",
        seen.deficit, seen.unwatched, seen.credit
    );
}

fn hold(bytes: usize) -> Vec<u8> {
    std::hint::black_box(Vec::with_capacity(bytes))
}

macro_rules! case {
    ($name:ident, $body:expr, $check:expr) => {
        #[test]
        fn $name() {
            if std::env::var_os(CHILD).is_some() {
                watch($body);
                return;
            }
            let seen = in_child(stringify!($name));
            ($check)(seen);
        }
    };
}

// Another thread holds 4000 bytes on a credit of 1000.
case!(
    an_allocation_past_the_credit_on_another_thread_is_seen,
    |g| {
        let credit = g.try_reserve(1000).unwrap();
        drop(hold(4000));
        drop(credit);
    },
    |w: Watched| assert_eq!(w.deficit, 3000, "{w:?}")
);

// Credit before the allocation, release after the free: never short.
case!(
    a_credit_taken_before_and_released_after_is_never_short,
    |g| {
        let credit = g.try_reserve(4000).unwrap();
        drop(hold(4000));
        drop(credit);
    },
    |w: Watched| assert_eq!(w.deficit, 0, "{w:?}")
);

// The credit goes while its memory is still held: seen at the release,
// with no allocation after it.
case!(
    a_credit_released_while_its_memory_lives_is_seen,
    |g| {
        let credit = g.try_reserve(4000).unwrap();
        let held = hold(4000);
        drop(credit);
        drop(held);
    },
    |w: Watched| assert_eq!(w.deficit, 4000, "{w:?}")
);

// A credit on another governor covers nothing here.
case!(
    another_governors_credit_does_not_count,
    |_| {
        let other = MemoryGovernor::unlimited_for_tests();
        let credit = other.try_reserve(1 << 20).unwrap();
        drop(hold(4000));
        drop(credit);
    },
    |w: Watched| assert!(w.deficit >= 4000, "{w:?}")
);

// A credit that shrinks below what it covers is seen at the shrink.
case!(
    a_credit_shrunk_below_its_memory_is_seen,
    |g| {
        let mut credit = g.try_reserve(4000).unwrap();
        let held = hold(4000);
        credit.resize(1000).unwrap();
        drop(held);
        drop(credit);
    },
    |w: Watched| assert_eq!(w.deficit, 3000, "{w:?}")
);

// Many threads, each in order, all at once, started before the watch: a
// watch that read the heap and the credit at two instants would see one
// thread's allocation against a total another had just released.
#[test]
fn jobs_that_keep_the_order_are_never_short_however_they_interleave() {
    const JOBS: usize = 8;
    if std::env::var_os(CHILD).is_some() {
        let governor = MemoryGovernor::unlimited_for_tests();
        let start = Arc::new(Barrier::new(JOBS + 1));
        let end = Arc::new(Barrier::new(JOBS + 1));
        let jobs: Vec<_> = (0..JOBS)
            .map(|t| {
                let (g, start, end) = (Arc::clone(&governor), Arc::clone(&start), Arc::clone(&end));
                std::thread::spawn(move || {
                    start.wait();
                    end.wait();
                    start.wait();
                    for i in 0..20_000usize {
                        let bytes = 64 + (i * 7 + t * 13) % 4096;
                        let credit = g.try_reserve(bytes as u64).unwrap();
                        drop(hold(bytes));
                        drop(credit);
                    }
                    end.wait();
                })
            })
            .collect();
        start.wait();
        end.wait();
        let watch = ProcessWatch::arm(&governor);
        start.wait();
        end.wait();
        let seen = watch.finish();
        for j in jobs {
            j.join().unwrap();
        }
        println!(
            "PROCESS-WATCH deficit={} unwatched={} credit={}",
            seen.deficit, seen.unwatched, seen.credit
        );
        return;
    }
    let w = in_child("jobs_that_keep_the_order_are_never_short_however_they_interleave");
    assert_eq!(w.deficit, 0, "{w:?}");
}

// Bytes live before the watch are reported, not watched.
#[test]
fn memory_live_before_the_watch_is_reported_as_unwatched() {
    if std::env::var_os(CHILD).is_some() {
        let before = hold(1 << 20);
        watch(|_| {});
        drop(before);
        return;
    }
    let w = in_child("memory_live_before_the_watch_is_reported_as_unwatched");
    assert!(w.unwatched >= 1 << 20, "{w:?}");
    assert_eq!(w.deficit, 0, "{w:?}");
}

// A watch armed inside one is refused, and the outer watch keeps what it
// had seen and goes on seeing: a deficit before the refusal, and one after.
#[test]
fn a_watch_armed_inside_one_is_refused_and_the_outer_keeps_its_deficit() {
    if std::env::var_os(CHILD).is_some() {
        let governor = MemoryGovernor::unlimited_for_tests();
        let other = MemoryGovernor::unlimited_for_tests();
        let outer = ProcessWatch::arm(&governor);
        let before = hold(4000);
        let inner =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ProcessWatch::arm(&other)));
        let after = hold(1000);
        let seen = outer.finish();
        drop((before, after));
        assert!(inner.is_err(), "a watch inside a watch was armed");
        println!(
            "PROCESS-WATCH deficit={} unwatched={} credit={}",
            seen.deficit, seen.unwatched, seen.credit
        );
        return;
    }
    let w = in_child("a_watch_armed_inside_one_is_refused_and_the_outer_keeps_its_deficit");
    // The refused arm's panic allocates a little of its own, inside the
    // outer watch: counted, as anything else would be.
    assert!(w.deficit >= 5000 && w.deficit < 5000 + 4096, "{w:?}");
}

// Memory from before the watch freed inside it gives no room: a smaller
// buffer nobody credited is still a deficit, whole.
#[test]
fn memory_from_before_the_watch_freed_inside_it_covers_nothing() {
    if std::env::var_os(CHILD).is_some() {
        let governor = MemoryGovernor::unlimited_for_tests();
        let baseline = hold(1 << 20);
        let watch = ProcessWatch::arm(&governor);
        drop(baseline);
        let uncredited = hold(4000);
        let seen = watch.finish();
        drop(uncredited);
        println!(
            "PROCESS-WATCH deficit={} unwatched={} credit={}",
            seen.deficit, seen.unwatched, seen.credit
        );
        return;
    }
    let w = in_child("memory_from_before_the_watch_freed_inside_it_covers_nothing");
    assert_eq!(w.deficit, 4000, "{w:?}");
    assert!(w.unwatched >= 1 << 20, "{w:?}");
}

// A buffer from before the watch grown inside it: what it grows by is a new
// allocation, and so is the whole of it once moved - none of it credited.
#[test]
fn memory_from_before_the_watch_grown_inside_it_counts_whole() {
    if std::env::var_os(CHILD).is_some() {
        let governor = MemoryGovernor::unlimited_for_tests();
        let mut grown: Vec<u8> = Vec::with_capacity(1000);
        let watch = ProcessWatch::arm(&governor);
        grown.reserve_exact(3000);
        let seen = watch.finish();
        drop(grown);
        println!(
            "PROCESS-WATCH deficit={} unwatched={} credit={}",
            seen.deficit, seen.unwatched, seen.credit
        );
        return;
    }
    let w = in_child("memory_from_before_the_watch_grown_inside_it_counts_whole");
    assert_eq!(w.deficit, 3000, "{w:?}");
}
