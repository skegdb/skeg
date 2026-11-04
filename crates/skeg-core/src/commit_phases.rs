// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Where a batch's time goes inside the committer. Diagnostic only: the
//! module exists when the `commit-phases` feature is on, and nothing on the
//! commit path mentions it otherwise. Currently only the shared committer
//! is instrumented. Rows are process-global and are not tagged by request:
//! enable this only for an isolated, finite diagnostic run, not a server
//! soak (including when enabling all features). A run that forgets to drain
//! them stops recording at `CAPACITY` rather than growing without a bound,
//! and says so.
use std::sync::Mutex;
use std::time::Duration;

/// One flushed batch.
#[derive(Clone, Copy)]
pub struct Row {
    pub entries: usize,
    pub bytes: usize,
    /// First entry received by the committer to the start of its flush.
    /// Includes grouping and scheduling delay, but excludes inbox queueing;
    /// this is not an isolated measurement of timer resolution.
    pub waited: Duration,
    /// Grouping by file, preparing writes, and executing the writes.
    pub write: Duration,
    /// Sync phase elapsed time, including its scheduling and bookkeeping.
    pub sync: Duration,
    /// Releasing holds and sending replies, before publishing this row.
    pub ack: Duration,
}

/// How many rows are held between drains. A diagnostic run drains after every
/// call; the cap is what a run that does not drain costs, and what stops a
/// feature nobody meant to enable from growing for the life of a process.
const CAPACITY: usize = 16 * 1024;

/// The rows and the count of what would not fit, under ONE lock: a refusal
/// belongs to the drain that reports the rows it was refused alongside, and a
/// counter outside the lock can be incremented between a drain taking the
/// rows and resetting the count - charging the miss to a drain that already
/// returned, and never to the one that should have seen it.
#[derive(Default)]
struct Record {
    rows: Vec<Row>,
    missed: u64,
}

static RECORD: Mutex<Record> = Mutex::new(Record {
    rows: Vec::new(),
    missed: 0,
});

pub fn record(row: Row) {
    let mut held = RECORD.lock().expect("phase rows");
    if held.rows.len() >= CAPACITY {
        // The rows already held are a prefix someone may be reading; the new
        // one is what does not fit, and the count says so.
        held.missed += 1;
        return;
    }
    held.rows.push(row);
}

/// Every row published since the last drain, and how many were refused for
/// want of room since then. A non-zero count means the rows are a sample.
pub fn drain() -> (Vec<Row>, u64) {
    let mut held = RECORD.lock().expect("phase rows");
    let taken = std::mem::take(&mut *held);
    (taken.rows, taken.missed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_row() -> Row {
        Row {
            entries: 1,
            bytes: 512,
            waited: Duration::ZERO,
            write: Duration::ZERO,
            sync: Duration::ZERO,
            ack: Duration::ZERO,
        }
    }

    /// The recorder is process-wide, so these run one at a time and start
    /// from whatever the last one left.
    fn exclusive() -> std::sync::MutexGuard<'static, ()> {
        static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
        let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let _ = drain();
        guard
    }

    #[test]
    fn what_does_not_fit_is_counted_and_the_rows_stop_growing() {
        let _one = exclusive();
        for _ in 0..CAPACITY + 7 {
            record(a_row());
        }
        let (rows, missed) = drain();
        assert_eq!(rows.len(), CAPACITY);
        assert_eq!(missed, 7);
    }

    #[test]
    fn a_drain_clears_the_count_it_reported() {
        let _one = exclusive();
        for _ in 0..CAPACITY + 3 {
            record(a_row());
        }
        assert_eq!(drain().1, 3);
        record(a_row());
        let (rows, missed) = drain();
        assert_eq!(
            rows.len(),
            1,
            "recording resumes with the room a drain freed"
        );
        assert_eq!(missed, 0, "a refusal is reported once");
    }

    /// Every row is either returned or counted as refused, exactly once,
    /// however the producers interleave with the drains.
    #[test]
    fn nothing_is_lost_or_counted_twice_across_threads() {
        let _one = exclusive();
        const THREADS: usize = 8;
        const EACH: usize = 4_000;
        let drained = Mutex::new((0usize, 0u64));
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| {
                    for at in 0..EACH {
                        record(a_row());
                        if at % 500 == 0 {
                            let (rows, missed) = drain();
                            let mut seen = drained.lock().expect("totals");
                            seen.0 += rows.len();
                            seen.1 += missed;
                        }
                    }
                });
            }
        });
        let (rows, missed) = drain();
        let seen = drained.into_inner().expect("totals");
        assert_eq!(
            seen.0 + rows.len() + (seen.1 + missed) as usize,
            THREADS * EACH,
            "a row was lost or counted twice"
        );
    }
}
