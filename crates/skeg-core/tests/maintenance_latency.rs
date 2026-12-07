// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Requests and maintenance on the same store, measured open-loop.
//!
//! The contract this pins is not "maintenance is free": it is that requests
//! stay inside a declared budget AND the maintenance advances. A run where the
//! reclaim did nothing, or where too few requests landed in its window, is
//! reported as no evidence rather than as a pass.

#[path = "support/load_meter.rs"]
mod load_meter;

use std::time::{Duration, Instant};

use load_meter::{Phase, PollLog, Sample, Timed, Verdict, cpu_seconds, drive, read_phase};
use skeg_core::group_commit::Durability;
use skeg_core::vlog::VLog;
use tempfile::TempDir;

const KEYS: u32 = 4_000;
const VALUE: &[u8] = &[7u8; 512];

/// Where the time went: waiting for a turn, or being served. The two point at
/// different culprits - a scheduler that will not let the request start, or a
/// store that is slow once it has it.
fn split(samples: &[Sample], window: Option<(Duration, Duration)>, phase: Phase) -> String {
    let mut delays: Vec<f64> = Vec::new();
    let mut services: Vec<f64> = Vec::new();
    for s in samples.iter().filter(|s| s.phase(window) == phase) {
        delays.push(s.delay().as_secs_f64() * 1e3);
        services.push(s.service().as_secs_f64() * 1e3);
    }
    if delays.is_empty() {
        return "no samples".to_string();
    }
    delays.sort_by(f64::total_cmp);
    services.sort_by(f64::total_cmp);
    let at = |v: &[f64], p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    format!(
        "queued p50 {:.3} p99 {:.3} ms, served p50 {:.3} p99 {:.3} ms",
        at(&delays, 0.50),
        at(&delays, 0.99),
        at(&services, 0.50),
        at(&services, 0.99)
    )
}

async fn store_with_dead_bytes_sized(dir: &std::path::Path, keys: u32) -> VLog {
    let v = VLog::open_with_max_segment(dir, 1 << 20).await.unwrap();
    for i in 0..keys {
        v.set(format!("k{i:06}").as_bytes(), VALUE, Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in (1..keys).step_by(2) {
        v.set(format!("k{i:06}").as_bytes(), b"small", Durability::Relaxed)
            .await
            .unwrap();
    }
    v.flush().await.unwrap();
    v
}

/// What a rotation costs on the thread that calls it.
///
/// A reclaim begins by sealing the active segment, and that path creates a
/// file, preallocates it and fsyncs the directory - synchronously, on the
/// caller. Before any of this is blamed on decoding four megabytes of records,
/// the other candidate has to be measured: these are the same three calls, on
/// the same filesystem.
#[tokio::test]
async fn a_rotation_costs_this_much_on_the_calling_thread() {
    let dir = TempDir::new().unwrap();
    let mut worst = Duration::ZERO;
    let mut total = Duration::ZERO;
    for i in 0..5u16 {
        let at = Instant::now();
        let file =
            skeg_platform::PlatformFile::create(&dir.path().join(format!("{i}.seg"))).unwrap();
        file.preallocate_sync(1 << 20).unwrap();
        skeg_platform::sync_dir(dir.path()).unwrap();
        let took = at.elapsed();
        worst = worst.max(took);
        total += took;
    }
    println!(
        "rotation (create + preallocate + sync_dir), 1 MiB: worst {worst:?}, mean {:?}",
        total / 5
    );
}

/// Warm GETs on one side, a reclaim on the other, arrivals on a schedule.
#[tokio::test]
async fn warm_reads_keep_their_budget_while_a_reclaim_runs() {
    let dir = TempDir::new().unwrap();
    // Four times the usual dead bytes: the reclaim's window has to hold the
    // twenty requests a tail is read from, and a fast machine reclaims the
    // usual store in about twenty milliseconds, twelve arrivals at this rate.
    let v = store_with_dead_bytes_sized(dir.path(), 4 * KEYS).await;
    // Warm the keys this measurement reads, so a miss cannot be mistaken for
    // contention.
    for i in 0..200u32 {
        let _ = v.get(format!("k{i:06}").as_bytes()).await.unwrap();
    }
    let reads_before = v.disk_reads();

    let began = Instant::now();
    // Every poll of the reclaim, timed: a request that waited without being
    // served waited for something that did not hand the executor back, and
    // this is what says how long that something ran and when.
    let polls = std::rc::Rc::new(std::cell::RefCell::new(PollLog::new(8)));
    let cpu_before = cpu_seconds();
    // Rotations, counted: each one creates a file, preallocates it and fsyncs
    // the directory on this thread, and those three calls cost about as much
    // as the longest polls do.
    let rotations_before =
        skeg_telemetry::counter_value(skeg_telemetry::Counter::VlogPreallocations);
    let maintenance = {
        let polls = std::rc::Rc::clone(&polls);
        let v = &v;
        async move {
            let start = began.elapsed();
            let stats = Timed::new(v.reclaim_all_dead_stats(), began, polls)
                .await
                .unwrap();
            (start, began.elapsed(), stats)
        }
    };
    // Below capacity on purpose: a warm read costs microseconds, so 500 a
    // second asks for a thousandth of what the store can serve. Anything this
    // measurement finds is therefore contention, not a queue of its own making.
    let requests = drive(began, 600, 500.0, 8, |i| {
        let v = &v;
        async move {
            let key = format!("k{:06}", (i as u32 * 7) % 200);
            // A read that answers "not here" is not a read that was served:
            // `is_ok` alone would pass a store that lost every key.
            matches!(v.get(key.as_bytes()).await, Ok(Some(_)))
        }
    });
    let ((start, end, stats), samples) = tokio::join!(maintenance, requests);

    assert_eq!(
        v.disk_reads(),
        reads_before,
        "the reads this case measures have to be warm, or it is measuring a miss"
    );
    let window = Some((start, end));
    let did_work = stats.completed_segments > 0;
    let during = read_phase(&samples, window, Phase::During, 20, did_work);
    let after = read_phase(&samples, window, Phase::After, 20, did_work);
    let log = polls.borrow();
    let held_off: Vec<&Sample> = samples
        .iter()
        .filter(|s| s.phase(window) == Phase::During && s.delay() > Duration::from_millis(1))
        .collect();
    let explained = held_off
        .iter()
        .filter(|s| log.covered(s.planned, s.sent))
        .count();
    println!(
        "warm reads during: {during:?}\n  {}\n  after: {after:?}\n  \
         process CPU {:.3} s (the whole process, not the generator alone)\n  \
         rotations in the window: {}\n  \
         reclaim polls: {}, worst {:?}, longest {:?}\n  \
         arrivals held off >1 ms: {} of {} during, {} of them OVERLAPPING a long \
         poll - overlap, not a full explanation of the wait\n  \
         reclaim: {stats:?}",
        split(&samples, window, Phase::During),
        cpu_seconds() - cpu_before,
        skeg_telemetry::counter_value(skeg_telemetry::Counter::VlogPreallocations)
            - rotations_before,
        log.polls,
        log.worst(),
        log.describe(),
        held_off.len(),
        samples
            .iter()
            .filter(|s| s.phase(window) == Phase::During)
            .count(),
        explained,
    );

    let Verdict::Measured { p99_ms, .. } = during else {
        panic!("not enough requests landed in the reclaim's window: {during:?}");
    };
    // A warm read is served from memory. The budget is generous next to that,
    // and it is what a caller is promised while the store tidies itself.
    // The budget a caller is promised while the store tidies itself. It is
    // not "free": it is a number, and this is where it is declared.
    assert!(
        p99_ms < 50.0,
        "warm reads during a reclaim reached {p99_ms} ms at p99"
    );
    assert!(
        stats.reclaimed_bytes > 0,
        "requests that stay fast because maintenance stopped are not the contract"
    );
}

/// Verified misses: keys never read, and the receipt says they reached disk.
#[tokio::test]
async fn cold_reads_and_durable_writes_report_what_they_cost() {
    // Four times the fixture of the warm case, then eight and sixteen: the
    // reclaim has to last long enough for a stream of durable writes - a few
    // a second, not thousands - to put enough requests inside its window to
    // read a tail from, and how long it lasts is the device's. A larger
    // fixture is tried only when the smaller gave no evidence; none at the
    // largest still fails.
    for keys in [KEYS * 4, KEYS * 8, KEYS * 16] {
        let dir = TempDir::new().unwrap();
        // Built, then reopened: the cache is write-through, so every value this
        // fixture wrote is in it. `get_uncached` only declines to POPULATE the
        // cache - it still answers from one - so a cold read has to be made cold,
        // and a reopen is what makes it so.
        drop(store_with_dead_bytes_sized(dir.path(), keys).await);
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        let reads_before = v.disk_reads();

        let began = Instant::now();
        let maintenance = async {
            let start = began.elapsed();
            let stats = v.reclaim_all_dead_stats().await.unwrap();
            (start, began.elapsed(), stats)
        };
        // A durable write waits for the device - around fifteen milliseconds each
        // here - so with four in flight the store answers roughly 260 a second.
        // A hundred a second leaves room, and puts enough requests inside the
        // reclaim's window to read a tail from.
        let requests = drive(began, 600, 100.0, 4, |i| {
            let v = &v;
            async move {
                // Even ids are still the original value and have never been read.
                let key = format!("k{:06}", (i as u32 * 2) % keys);
                let read = matches!(v.get_uncached(key.as_bytes()).await, Ok(Some(_)));
                let written = v
                    .set(format!("w{i:06}").as_bytes(), VALUE, Durability::Kernel)
                    .await
                    .is_ok();
                read && written
            }
        });
        let ((start, end, stats), samples) = tokio::join!(maintenance, requests);

        // The same requests once the reclaim is over, on keys nothing else
        // read: what this device takes to answer them with nothing else
        // running. The reclaim's tail is judged against it, not against a
        // figure that holds on one disk and not another. After, so the
        // measured window sees the store exactly as before.
        let alone = drive(Instant::now(), 60, 100.0, 4, |i| {
            let v = &v;
            async move {
                let key = format!("k{:06}", (i as u32 * 2 + 1) % keys);
                let read = matches!(v.get_uncached(key.as_bytes()).await, Ok(Some(_)));
                let written = v
                    .set(format!("b{i:06}").as_bytes(), VALUE, Durability::Kernel)
                    .await
                    .is_ok();
                read && written
            }
        })
        .await;
        assert!(
            alone.iter().all(|s| s.ok),
            "a request failed with nothing else running"
        );
        let mut alone_ms: Vec<f64> = alone
            .iter()
            .map(|s| s.total().as_secs_f64() * 1e3)
            .collect();
        alone_ms.sort_by(f64::total_cmp);
        let alone_p99 = alone_ms[((alone_ms.len() - 1) as f64 * 0.99).round() as usize];

        let misses = v.disk_reads() - reads_before;
        assert!(
            misses > 0,
            "get_uncached still answers from the cache when the key is there: \
         this case has to reach the disk to be about cold reads"
        );
        let window = Some((start, end));
        let during = read_phase(
            &samples,
            window,
            Phase::During,
            20,
            stats.completed_segments > 0,
        );
        let after = read_phase(
            &samples,
            window,
            Phase::After,
            20,
            stats.completed_segments > 0,
        );
        println!(
            "cold read + durable write during: {during:?}\n  {}\n  after: {after:?}\n  \
         misses={misses} reclaim={stats:?} alone_p99_ms={alone_p99}",
            split(&samples, window, Phase::During)
        );
        let Verdict::Measured { p99_ms, .. } = during else {
            if keys < KEYS * 16 {
                continue;
            }
            panic!("not enough requests landed in the reclaim's window: {during:?}");
        };
        // A durable write waits for the device, whatever the store does; what
        // the reclaim may add is a bounded share of that wait, never a stall.
        let budget = 3.0 * alone_p99 + 20.0;
        assert!(
            p99_ms < budget,
            "a cold read plus a durable write during a reclaim reached {p99_ms} ms at p99, \
             against {alone_p99} ms with nothing else running"
        );
        assert!(
            stats.reclaimed_bytes > 0,
            "the reclaim has to have advanced"
        );
        assert!(
            end - start < Duration::from_secs(30),
            "the reclaim took {:?}, which is starvation and not politeness",
            end - start
        );
        return;
    }
}
