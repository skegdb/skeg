// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! An open-loop meter for "what do requests cost while maintenance runs".
//!
//! A closed loop - send, wait, send the next - cannot answer that question: if
//! the store slows down, the generator slows down with it, so the requests
//! that would have arrived during the stall are never made and the stall never
//! appears in any percentile. What is measured here is the time from the
//! instant a request was DUE to the instant it was answered, so a request that
//! could not even be started on time carries that wait with it.
//!
//! Every sample keeps its identity, its planned instant, when it was actually
//! sent, when it finished and whether it succeeded; and which side of the
//! maintenance window it fell on. A measurement with too few samples, or one
//! where the maintenance did no work, is not a green result - it is no result.

#![allow(dead_code)]

use std::time::{Duration, Instant};

/// Where a request sat relative to the maintenance window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Began and ended before maintenance started.
    Before,
    /// Began and ended inside the maintenance window.
    During,
    /// Straddles an edge of the window: it is neither a quiet request nor a
    /// wholly contended one, and averaging it into either would blur the
    /// thing being measured.
    Across,
    /// Began after maintenance finished.
    After,
}

#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub id: u64,
    /// When this request was due to be sent.
    pub planned: Duration,
    /// When it actually started.
    pub sent: Duration,
    /// When it was answered.
    pub done: Duration,
    pub ok: bool,
}

impl Sample {
    /// The wait before it could even start: a queue, a busy executor, a
    /// concurrency limit already full.
    pub fn delay(&self) -> Duration {
        self.sent.saturating_sub(self.planned)
    }

    /// What the store took once it had the request.
    pub fn service(&self) -> Duration {
        self.done.saturating_sub(self.sent)
    }

    /// What the caller waited, which is the only number a caller can feel.
    pub fn total(&self) -> Duration {
        self.done.saturating_sub(self.planned)
    }

    /// Which side of the maintenance window this request belongs to, judged
    /// by when it was DUE.
    ///
    /// A request held off by the maintenance finishes after it - that is what
    /// being held off means - so judging by when it started, or ended, would
    /// file the worst of them under "after" and leave the comparison saying
    /// that maintenance costs nothing.
    pub fn phase(&self, window: Option<(Duration, Duration)>) -> Phase {
        let Some((start, end)) = window else {
            return Phase::Before;
        };
        if self.planned >= end {
            return Phase::After;
        }
        if self.done <= start {
            return Phase::Before;
        }
        if self.planned >= start {
            Phase::During
        } else {
            // Due before it began, still in flight when it did.
            Phase::Across
        }
    }
}

/// What a run of samples says, or why it says nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Verdict {
    /// Not enough to read a tail from, the maintenance did no work, or some
    /// request failed: a latency read off requests that did not happen, or did
    /// not succeed, is a green nobody should act on.
    InsufficientEvidence,
    Measured {
        samples: usize,
        p50_ms: f64,
        p99_ms: f64,
        max_ms: f64,
    },
}

/// The tail of `phase`, by total latency. `min_samples` is the smallest number
/// this report will draw a conclusion from.
pub fn read_phase(
    samples: &[Sample],
    window: Option<(Duration, Duration)>,
    phase: Phase,
    min_samples: usize,
    maintenance_did_work: bool,
) -> Verdict {
    if !maintenance_did_work {
        return Verdict::InsufficientEvidence;
    }
    let in_phase: Vec<&Sample> = samples
        .iter()
        .filter(|s| s.phase(window) == phase)
        .collect();
    // A request that failed was not served quickly, it was not served. Five
    // hundred instant errors would otherwise read as the fastest run yet.
    if in_phase.iter().any(|s| !s.ok) {
        return Verdict::InsufficientEvidence;
    }
    let mut totals: Vec<f64> = in_phase
        .iter()
        .map(|s| s.total().as_secs_f64() * 1e3)
        .collect();
    if totals.len() < min_samples {
        return Verdict::InsufficientEvidence;
    }
    totals.sort_by(f64::total_cmp);
    let at = |p: f64| totals[((totals.len() - 1) as f64 * p).round() as usize];
    Verdict::Measured {
        samples: totals.len(),
        p50_ms: at(0.50),
        p99_ms: at(0.99),
        max_ms: totals[totals.len() - 1],
    }
}

/// Drive `op` at `rate` per second for `count` requests, never waiting for one
/// answer before planning the next.
///
/// `in_flight` bounds how many can be outstanding at once; a request that
/// cannot start because the bound is full records the wait rather than
/// disappearing from the measurement.
/// Wait until `planned` has passed since `began`.
///
/// A plain sleep wakes when the platform gets round to it - a millisecond or
/// three late on a loaded machine - and every one of those milliseconds would
/// be billed to the store as time the request spent queueing. Sleep for the
/// part that is worth sleeping through, then hand the executor round until the
/// instant actually arrives.
async fn wait_until(began: Instant, planned: Duration, spacing: Duration) {
    // Spinning is not free: it keeps this task on the executor the store is
    // also using. Never spin for longer than half the gap between arrivals -
    // at a high rate that gap is the budget, and a window wider than it would
    // mean the generator is always awake.
    let spin_last = Duration::from_millis(4).min(spacing / 2);
    let remaining = planned.saturating_sub(began.elapsed());
    if remaining > spin_last {
        tokio::time::sleep(remaining - spin_last).await;
    }
    while began.elapsed() < planned {
        tokio::task::yield_now().await;
    }
}

/// CPU this PROCESS has used - maintenance, generator and every other thread
/// together. `RUSAGE_SELF`, not this thread: reporting it as the generator's
/// own cost would credit the store's work to the meter.
pub fn cpu_seconds() -> f64 {
    skeg_platform::cpu_seconds()
}

pub async fn drive<F, Fut>(
    began: Instant,
    count: u64,
    rate_per_s: f64,
    in_flight: usize,
    op: F,
) -> Vec<Sample>
where
    F: Fn(u64) -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let spacing = Duration::from_secs_f64(1.0 / rate_per_s);
    let mut running: Vec<(u64, Duration, Duration, std::pin::Pin<Box<Fut>>)> = Vec::new();
    let mut samples = Vec::with_capacity(count as usize);
    let mut next = 0u64;

    while next < count || !running.is_empty() {
        // Start everything that is due and fits.
        while next < count && running.len() < in_flight {
            let planned = spacing.mul_f64(next as f64);
            if began.elapsed() < planned {
                break;
            }
            let sent = began.elapsed();
            running.push((next, planned, sent, Box::pin(op(next))));
            next += 1;
        }
        if running.is_empty() {
            wait_until(began, spacing.mul_f64(next as f64), spacing).await;
            continue;
        }
        // Wait for whichever comes first: a request finishing, or the next
        // arrival falling due. Waiting only on the running requests is a
        // closed loop wearing an open loop's clothes - the arrivals that
        // should have been made during a stall are never made, and the stall
        // is never measured.
        let due = (next < count).then(|| {
            let planned = spacing.mul_f64(next as f64);
            wait_until(began, planned, spacing)
        });
        let mut finished = None;
        match due {
            Some(due) => {
                tokio::pin!(due);
                std::future::poll_fn(|cx| {
                    for (i, (_, _, _, fut)) in running.iter_mut().enumerate() {
                        if let std::task::Poll::Ready(ok) = fut.as_mut().poll(cx) {
                            finished = Some((i, ok));
                            return std::task::Poll::Ready(());
                        }
                    }
                    if running.len() < in_flight
                        && std::future::Future::poll(due.as_mut(), cx).is_ready()
                    {
                        return std::task::Poll::Ready(());
                    }
                    std::task::Poll::Pending
                })
                .await;
            }
            None => {
                std::future::poll_fn(|cx| {
                    for (i, (_, _, _, fut)) in running.iter_mut().enumerate() {
                        if let std::task::Poll::Ready(ok) = fut.as_mut().poll(cx) {
                            finished = Some((i, ok));
                            return std::task::Poll::Ready(());
                        }
                    }
                    std::task::Poll::Pending
                })
                .await;
            }
        }
        if let Some((i, ok)) = finished {
            let (id, planned, sent, _) = running.remove(i);
            samples.push(Sample {
                id,
                planned,
                sent,
                done: began.elapsed(),
                ok,
            });
        }
    }
    samples
}

/// Every poll of a future, timed, keeping only the worst few.
///
/// A request that waited without being served waited for something that did
/// not give the executor back. This says how long the longest such stretch
/// was, and when - which is what turns "something stalled" into a place to
/// look.
pub struct PollLog {
    /// The worst stretches, worst first, bounded.
    pub longest: Vec<Stretch>,
    pub polls: u64,
    keep: usize,
}

/// One poll that did not hand the executor back, and what the engine's own
/// counters say it was doing while it held on.
#[derive(Debug, Clone, Copy)]
pub struct Stretch {
    pub began: Duration,
    pub took: Duration,
    /// Segments rotated: a file created, preallocated and the directory
    /// fsynced, all on this thread.
    pub rotations: u64,
    /// Record bytes read: the survey and the classification walks.
    pub scanned: u64,
    /// Record bytes written: relocation.
    pub written: u64,
    /// Of this poll, how long each synchronous section took. What none of
    /// them claims is residue - and residue is not evidence about any of them.
    pub walking: Duration,
    pub copying: Duration,
    pub indexing: Duration,
    pub releasing: Duration,
    pub decoding: Duration,
    pub counting: Duration,
}

impl Stretch {
    fn share(&self, of: Duration) -> f64 {
        if self.took.is_zero() {
            return 0.0;
        }
        of.as_secs_f64() / self.took.as_secs_f64() * 100.0
    }

    fn attributed(&self) -> Duration {
        self.walking + self.copying + self.indexing + self.releasing + self.decoding + self.counting
    }

    /// What none of the sections claimed, or `None` when they claimed more
    /// than the poll lasted.
    ///
    /// Saturating at zero would turn that into a tidy "residue 0%", and hide
    /// the one thing it proves: that the sections are not disjoint, or that
    /// they are being read across a poll boundary. A measurement that cannot
    /// be true is not a small residue.
    pub fn residue(&self) -> Option<Duration> {
        self.took.checked_sub(self.attributed())
    }

    /// What this stretch was doing, in one word, from what it moved.
    pub fn work(&self) -> &'static str {
        match (self.rotations > 0, self.scanned > 0, self.written > 0) {
            (true, _, _) => "rotation",
            (_, true, true) => "scan+write",
            (_, true, false) => "scan",
            (_, false, true) => "write",
            _ => "neither",
        }
    }
}

impl PollLog {
    pub fn new(keep: usize) -> Self {
        Self {
            longest: Vec::new(),
            polls: 0,
            keep,
        }
    }

    fn note(&mut self, stretch: Stretch) {
        self.polls += 1;
        self.longest.push(stretch);
        self.longest.sort_by_key(|s| std::cmp::Reverse(s.took));
        self.longest.truncate(self.keep);
    }

    /// Longest single stretch without returning to the executor.
    pub fn worst(&self) -> Duration {
        self.longest.first().map_or(Duration::ZERO, |s| s.took)
    }

    /// Whether one of the kept stretches was running at any point while
    /// `[from, to)` was waiting.
    ///
    /// An overlap, and no more than that: it says the wait met a long poll,
    /// not that the poll accounts for the whole wait.
    pub fn covered(&self, from: Duration, to: Duration) -> bool {
        self.longest
            .iter()
            .any(|s| s.began < to && s.began + s.took > from)
    }

    /// The kept stretches, said plainly.
    pub fn describe(&self) -> String {
        self.longest
            .iter()
            .map(|s| {
                let residue = match s.residue() {
                    Some(left) => format!("residue {:.0}%", s.share(left)),
                    None => format!(
                        "INVALID: sections claim {:?} of a {:?} poll",
                        s.attributed(),
                        s.took
                    ),
                };
                format!(
                    "{:?} [{}: walk {:.0}%, decode {:.0}%, copy {:.0}%, index {:.0}%, \
                     release {:.0}%, count {:.0}%, {residue}]",
                    s.took,
                    s.work(),
                    s.share(s.walking),
                    s.share(s.decoding),
                    s.share(s.copying),
                    s.share(s.indexing),
                    s.share(s.releasing),
                    s.share(s.counting),
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Time every poll of `inner`, into `log`.
pub struct Timed<F> {
    inner: std::pin::Pin<Box<F>>,
    origin: Instant,
    log: std::rc::Rc<std::cell::RefCell<PollLog>>,
}

impl<F: std::future::Future> Timed<F> {
    pub fn new(inner: F, origin: Instant, log: std::rc::Rc<std::cell::RefCell<PollLog>>) -> Self {
        Self {
            inner: Box::pin(inner),
            origin,
            log,
        }
    }
}

impl<F: std::future::Future> std::future::Future for Timed<F> {
    type Output = F::Output;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        use skeg_telemetry::{Counter, counter_value};
        let me = self.get_mut();
        let began = me.origin.elapsed();
        let rotations = counter_value(Counter::VlogPreallocations);
        use skeg_core::sections::{Section, nanos_on_this_thread};
        let sections_before = [
            nanos_on_this_thread(Section::Walk),
            nanos_on_this_thread(Section::Copy),
            nanos_on_this_thread(Section::Index),
            nanos_on_this_thread(Section::Release),
            nanos_on_this_thread(Section::Decode),
            nanos_on_this_thread(Section::Count),
        ];
        let scanned = counter_value(Counter::ReclaimScannedBytes);
        let written = counter_value(Counter::CompactionBytesTotal);
        let at = Instant::now();
        let outcome = me.inner.as_mut().poll(cx);
        // What the engine's own counters moved while this poll held on. It is
        // what separates a stretch spent fsyncing a directory from one spent
        // decoding records - different stalls, different remedies.
        me.log.borrow_mut().note(Stretch {
            began,
            took: at.elapsed(),
            rotations: counter_value(Counter::VlogPreallocations) - rotations,
            scanned: counter_value(Counter::ReclaimScannedBytes) - scanned,
            written: counter_value(Counter::CompactionBytesTotal) - written,
            walking: Duration::from_nanos(nanos_on_this_thread(Section::Walk) - sections_before[0]),
            copying: Duration::from_nanos(nanos_on_this_thread(Section::Copy) - sections_before[1]),
            indexing: Duration::from_nanos(
                nanos_on_this_thread(Section::Index) - sections_before[2],
            ),
            releasing: Duration::from_nanos(
                nanos_on_this_thread(Section::Release) - sections_before[3],
            ),
            decoding: Duration::from_nanos(
                nanos_on_this_thread(Section::Decode) - sections_before[4],
            ),
            counting: Duration::from_nanos(
                nanos_on_this_thread(Section::Count) - sections_before[5],
            ),
        });
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    fn sample(id: u64, planned: u64, sent: u64, done: u64) -> Sample {
        Sample {
            id,
            planned: at(planned),
            sent: at(sent),
            done: at(done),
            ok: true,
        }
    }

    /// A stall inside the maintenance window must stay visible however many
    /// quiet requests follow it: the answer is read from the window, not from
    /// the whole run.
    #[test]
    fn a_spike_during_maintenance_is_not_diluted_by_later_requests() {
        let window = Some((at(100), at(200)));
        let mut samples = vec![
            sample(0, 100, 100, 110),
            sample(1, 110, 110, 190), // the stall
            sample(2, 120, 120, 130),
        ];
        let during = read_phase(&samples, window, Phase::During, 3, true);
        // Ten thousand fast requests after the window must not move it.
        for id in 3..10_003u64 {
            samples.push(sample(id, 200 + id, 200 + id, 201 + id));
        }
        assert_eq!(
            during,
            read_phase(&samples, window, Phase::During, 3, true),
            "the window's tail changed because requests outside it were added"
        );
        let Verdict::Measured { max_ms, .. } = during else {
            panic!("three samples and real work is a measurement: {during:?}");
        };
        assert!((max_ms - 80.0).abs() < 1e-6, "the stall is {max_ms} ms");
    }

    /// A request that could not be started on time waits from when it was due,
    /// not from when it finally went out. A meter that forgot the difference
    /// would report a store as fast while its callers queue.
    #[test]
    fn a_request_that_started_late_keeps_its_delay() {
        let late = sample(0, 0, 90, 100);
        assert_eq!(late.delay(), at(90));
        assert_eq!(late.service(), at(10));
        assert_eq!(late.total(), at(100));

        let window = Some((at(0), at(200)));
        let Verdict::Measured { p50_ms, .. } = read_phase(&[late], window, Phase::During, 1, true)
        else {
            panic!("one sample was allowed here");
        };
        assert!(
            (p50_ms - 100.0).abs() < 1e-6,
            "reported {p50_ms} ms for a request that waited 100"
        );
    }

    /// A slow request must not hold back the arrivals behind it. With a free
    /// slot, the next one starts when it is due - otherwise this is a closed
    /// loop again, and a stall hides behind the requests it prevented.
    #[tokio::test]
    async fn an_arrival_does_not_wait_for_the_answer_before_it() {
        let samples = drive(Instant::now(), 4, 1_000.0, 4, |id| async move {
            if id == 0 {
                tokio::time::sleep(at(300)).await;
            }
            true
        })
        .await;
        let second = samples.iter().find(|s| s.id == 1).expect("it was sent");
        assert!(
            second.delay() < at(100),
            "the second request waited {:?} behind the first",
            second.delay()
        );
    }

    /// A request due inside the window belongs to it, however late it was
    /// allowed to start. Filing it under "after" is how a meter concludes that
    /// maintenance costs nothing.
    #[test]
    fn a_request_the_window_held_off_still_belongs_to_it() {
        let window = Some((at(0), at(20)));
        let held_off = sample(0, 5, 30, 31);
        assert_eq!(held_off.phase(window), Phase::During);
        assert_eq!(held_off.total(), at(26));
        let genuinely_after = sample(1, 25, 25, 26);
        assert_eq!(genuinely_after.phase(window), Phase::After);
    }

    /// Requests that failed are not fast requests.
    #[test]
    fn failures_are_not_a_measurement() {
        let window = Some((at(0), at(100)));
        let failed: Vec<Sample> = (0..50)
            .map(|id| Sample {
                ok: false,
                ..sample(id, id, id, id + 1)
            })
            .collect();
        assert_eq!(
            read_phase(&failed, window, Phase::During, 10, true),
            Verdict::InsufficientEvidence,
            "fifty instant errors would otherwise be the fastest run yet"
        );
    }

    /// The floor: what the meter reports when the store costs nothing.
    ///
    /// It is not zero, and pretending otherwise is how a measurement starts
    /// finding its own timer. Spinning right up to each arrival would make it
    /// nearly zero, but a generator awake on the executor it is measuring is
    /// worse than a declared floor - so the spin is capped at half the gap
    /// between arrivals, and this is the price of that choice. Every finding
    /// has to stand clear of this number to mean anything.
    ///
    /// Run alone: the floor is a measurement, and a measurement taken while
    /// the rest of the suite is running measures the suite.
    /// `cargo test -p skeg-core --test maintenance_latency -- --ignored the_meter`
    #[tokio::test]
    #[ignore = "measures the meter's own floor; run with the machine to itself"]
    async fn the_meter_reports_its_own_floor() {
        let samples = drive(Instant::now(), 600, 500.0, 8, |_| async { true }).await;
        let mut totals: Vec<f64> = samples
            .iter()
            .map(|s| s.total().as_secs_f64() * 1e3)
            .collect();
        totals.sort_by(f64::total_cmp);
        let p99 = totals[(totals.len() as f64 * 0.99) as usize];
        println!("meter floor: p99 {p99:.3} ms over {} samples", totals.len());
        assert!(
            p99 < 2.5,
            "the meter charges {p99} ms at p99 for doing nothing, which is no \
             longer a floor but a finding of its own"
        );
    }

    /// Two ways to have no result, and neither of them is green.
    #[test]
    fn too_few_samples_or_idle_maintenance_is_not_a_measurement() {
        let window = Some((at(0), at(200)));
        let one = [sample(0, 0, 0, 10)];
        assert_eq!(
            read_phase(&one, window, Phase::During, 100, true),
            Verdict::InsufficientEvidence,
            "one sample cannot carry a p99"
        );
        assert_eq!(
            read_phase(&one, window, Phase::During, 1, false),
            Verdict::InsufficientEvidence,
            "maintenance that moved nothing proves nothing about running beside it"
        );
    }
}
