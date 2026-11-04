// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The same question with the schedule kept off the store's executor.
//!
//! The in-process meter keeps time on the very runtime it is measuring: when
//! maintenance holds that runtime, the generator is held too, so part of what
//! it reports as queueing could be its own arrivals going out late. Here the
//! calendar lives on its own thread and hands orders over a bounded channel;
//! the store keeps its thread to itself, because a `VLog` is not `Send`.
//!
//! Four instants per request, and each gap answers a different question:
//! planned -> enqueued is the calendar (never the store's fault), enqueued ->
//! started is the store's queue, started -> done is the store serving.

#[path = "support/load_meter.rs"]
mod load_meter;

use std::time::{Duration, Instant};

use load_meter::{PollLog, Timed, cpu_seconds};
use skeg_core::group_commit::Durability;
use skeg_core::vlog::VLog;
use tempfile::TempDir;

/// The fixture's size, from the environment so the two versions under
/// comparison run the same file. Everything else about its shape - record
/// size, segment size, which half is overwritten - stays fixed: a longer
/// window has to be more of the same work, not different work.
fn keys() -> u32 {
    std::env::var("MAINTENANCE_KEYS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(4_000)
}

/// Requests per window. More of them lengthen the stream, never the rate: the
/// arrival rate is part of the workload, not a knob for getting samples.
fn per_window() -> u64 {
    std::env::var("MAINTENANCE_REQUESTS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(400)
}

const VALUE: &[u8] = &[7u8; 512];
const RATE: f64 = 500.0;
const IN_FLIGHT: usize = 8;

/// Resident set of this process, read the same way on both versions.
fn rss_kib() -> u64 {
    let pid = std::process::id().to_string();
    std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0)
}

struct Order {
    id: u64,
    planned: Duration,
    /// When the calendar TRIED to hand this over, which is before the channel
    /// accepted it: a full channel makes the send wait, and that wait lands in
    /// the shard's column, not here.
    send_attempt: Duration,
}

#[derive(Debug, Clone, Copy)]
struct Timing {
    planned: Duration,
    send_attempt: Duration,
    started: Duration,
    done: Duration,
}

impl Timing {
    /// The calendar's own lateness: sleeping to the arrival and waking up.
    fn calendar(&self) -> f64 {
        (self.send_attempt.saturating_sub(self.planned)).as_secs_f64() * 1e3
    }
    /// Backpressure on a full channel, plus the wait on the shard before the
    /// request was first polled. The two are together on purpose - both mean
    /// "the store was not ready for this yet".
    fn queued(&self) -> f64 {
        (self.started.saturating_sub(self.send_attempt)).as_secs_f64() * 1e3
    }
    fn served(&self) -> f64 {
        (self.done.saturating_sub(self.started)).as_secs_f64() * 1e3
    }
    fn total(&self) -> f64 {
        (self.done.saturating_sub(self.planned)).as_secs_f64() * 1e3
    }
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * p).round() as usize]
}

/// Only the requests DUE inside `window`. A busy window that also reports the
/// quiet requests that followed it dilutes the very thing it is measuring.
fn due_within(timings: &[Timing], window: (Duration, Duration)) -> Vec<Timing> {
    timings
        .iter()
        .filter(|t| t.planned >= window.0 && t.planned < window.1)
        .copied()
        .collect()
}

fn report(label: &str, timings: &[Timing]) {
    if timings.len() < 20 {
        println!(
            "  {label:<18} insufficient evidence: {} samples",
            timings.len()
        );
        return;
    }
    let mut totals: Vec<f64> = timings.iter().map(Timing::total).collect();
    let mut calendar: Vec<f64> = timings.iter().map(Timing::calendar).collect();
    let mut queued: Vec<f64> = timings.iter().map(Timing::queued).collect();
    let mut served: Vec<f64> = timings.iter().map(Timing::served).collect();
    println!(
        "  {label:<18} n={:<4} total p50 {:>7.3} p99 {:>7.3} | calendar p99 {:>7.3} | \
         backpressure+shard p99 {:>7.3} | served p99 {:>7.3} ms",
        timings.len(),
        percentile(&mut totals, 0.50),
        percentile(&mut totals, 0.99),
        percentile(&mut calendar, 0.99),
        percentile(&mut queued, 0.99),
        percentile(&mut served, 0.99),
    );
}

/// The calendar, on its own thread: it sleeps to each arrival and hands the
/// order over. A full channel makes the send wait, and that wait lands in
/// `enqueued` - the request is late, not lost, and the schedule does not slip.
fn spawn_calendar(
    began: Instant,
    first_id: u64,
    count: u64,
    tx: tokio::sync::mpsc::Sender<Order>,
    offset: Duration,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let spacing = Duration::from_secs_f64(1.0 / RATE);
        for i in 0..count {
            let planned = offset + spacing.mul_f64(i as f64);
            loop {
                let now = began.elapsed();
                if now >= planned {
                    break;
                }
                std::thread::sleep((planned - now).min(Duration::from_millis(1)));
            }
            let order = Order {
                id: first_id + i,
                planned,
                send_attempt: began.elapsed(),
            };
            if tx.blocking_send(order).is_err() {
                return;
            }
        }
    })
}

async fn serve(
    v: &VLog,
    rx: &mut tokio::sync::mpsc::Receiver<Order>,
    began: Instant,
    count: u64,
) -> Vec<Timing> {
    let mut done = Vec::with_capacity(count as usize);
    let mut running = futures_util::stream::FuturesUnordered::new();
    let mut taken = 0u64;
    while done.len() < count as usize {
        tokio::select! {
            biased;
            Some(t) = running.next(), if !running.is_empty() => done.push(t),
            Some(order) = rx.recv(), if taken < count && running.len() < IN_FLIGHT => {
                taken += 1;
                running.push(async move {
                    // Taken here, inside the future: the request has not
                    // started until something polls it, and reading the clock
                    // where it was queued would hide exactly the wait this
                    // measurement is about.
                    let started = began.elapsed();
                    let key = format!("k{:06}", (order.id as u32 * 7) % 200);
                    let ok = matches!(v.get(key.as_bytes()).await, Ok(Some(_)));
                    assert!(ok, "a warm read answered nothing");
                    Timing {
                        planned: order.planned,
                        send_attempt: order.send_attempt,
                        started,
                        done: began.elapsed(),
                    }
                });
            }
            else => break,
        }
    }
    done
}

use futures_util::StreamExt as _;

async fn store_with_dead_bytes(dir: &std::path::Path) -> VLog {
    let v = VLog::open_with_max_segment(dir, 1 << 20).await.unwrap();
    for i in 0..keys() {
        v.set(format!("k{i:06}").as_bytes(), VALUE, Durability::Relaxed)
            .await
            .unwrap();
    }
    for i in (1..keys()).step_by(2) {
        v.set(format!("k{i:06}").as_bytes(), b"small", Durability::Relaxed)
            .await
            .unwrap();
    }
    v.flush().await.unwrap();
    v
}

#[tokio::test]
async fn quiet_and_busy_windows_with_the_calendar_off_the_executor() {
    let dir = TempDir::new().unwrap();
    let v = store_with_dead_bytes(dir.path()).await;
    for i in 0..200u32 {
        let _ = v.get(format!("k{i:06}").as_bytes()).await.unwrap();
    }

    let began = Instant::now();
    let cpu_before = cpu_seconds();
    println!(
        "warm reads at {RATE}/s, {} keys, calendar on its own thread, bounded channel",
        keys()
    );
    let cpu_at_start = cpu_seconds();
    let rss_at_start = rss_kib();

    // Control: the same calendar against nothing, so its own cost is on the
    // page beside the store's.
    {
        let (tx, mut rx) = tokio::sync::mpsc::channel(IN_FLIGHT);
        let calendar = spawn_calendar(began, 0, per_window(), tx, Duration::ZERO);
        let mut idle = Vec::new();
        while let Some(order) = rx.recv().await {
            let started = began.elapsed();
            idle.push(Timing {
                planned: order.planned,
                send_attempt: order.send_attempt,
                started,
                done: began.elapsed(),
            });
        }
        calendar.join().unwrap();
        report("control (no store)", &idle);
    }

    // Two repetitions, quiet and busy interleaved, so drift in the machine
    // shows up in both rather than in whichever ran second.
    for rep in 0..2u64 {
        let offset = began.elapsed();
        let (tx, mut rx) = tokio::sync::mpsc::channel(IN_FLIGHT);
        let calendar = spawn_calendar(began, rep * 10_000, per_window(), tx, offset);
        let quiet = serve(&v, &mut rx, began, per_window()).await;
        calendar.join().unwrap();
        report(&format!("quiet {rep}"), &quiet);

        let offset = began.elapsed();
        let polls = std::rc::Rc::new(std::cell::RefCell::new(PollLog::new(6)));
        let (tx, mut rx) = tokio::sync::mpsc::channel(IN_FLIGHT);
        let calendar = spawn_calendar(began, rep * 10_000 + 5_000, per_window(), tx, offset);
        // The window is the reclaim's own: it ends when the reclaim ends, not
        // when the request stream does. Reading the clock after the join would
        // let every quiet request that followed dilute the tail.
        let maintenance = {
            let polls = std::rc::Rc::clone(&polls);
            let v = &v;
            async move {
                let started_at = began.elapsed();
                let stats = Timed::new(v.reclaim_all_dead_stats(), began, polls).await;
                (started_at, began.elapsed(), stats)
            }
        };
        let ((started_at, ended_at, stats), busy) =
            tokio::join!(maintenance, serve(&v, &mut rx, began, per_window()));
        calendar.join().unwrap();
        let stats = stats.unwrap();
        let name = if stats.reclaimed_bytes > 0 {
            format!("reclaim {rep}")
        } else {
            format!("reclaim {rep} (no work)")
        };
        // The window is the reclaim's own, and only requests due inside it
        // belong to this line.
        report(&name, &due_within(&busy, (started_at, ended_at)));
        let log = polls.borrow();
        let took = ended_at - started_at;
        println!(
            "      reclaim: {} segments in {took:?}, read {} B, wrote {} B, freed {} B \
             ({:.1} MB/s read, {:.1} MB/s freed)\n      \
             {} polls, worst {:?}, RSS {} MiB, process CPU {:.3} s\n      \
             polls that CONTAINED each kind (not time spent in it): {}",
            stats.completed_segments,
            stats.scanned_bytes,
            stats.destination_bytes,
            stats.reclaimed_bytes,
            stats.scanned_bytes as f64 / 1e6 / took.as_secs_f64(),
            stats.reclaimed_bytes as f64 / 1e6 / took.as_secs_f64(),
            log.polls,
            log.worst(),
            rss_kib() / 1024,
            cpu_seconds() - cpu_at_start,
            log.describe()
        );
        // A second pass has less to reclaim; what matters is that it did
        // something, or the window says nothing about running beside it.
        if rep == 0 {
            assert!(
                stats.reclaimed_bytes > 0,
                "the first reclaim must find work"
            );
        }
    }
    println!(
        "  process CPU over the whole test: {:.3} s, RSS {} -> {} MiB",
        cpu_seconds() - cpu_before,
        rss_at_start / 1024,
        rss_kib() / 1024
    );
}
