//! Where a batch's time goes inside the committer. Diagnostic only: the
//! module exists when the `commit-phases` feature is on, and nothing on the
//! commit path mentions it otherwise. Currently only the shared committer
//! is instrumented. Rows are process-global and are not tagged by request:
//! enable this only for an isolated, finite diagnostic run, not a server
//! soak (including when enabling all features). A run that forgets to drain
//! them stops recording at `CAPACITY` rather than growing without a bound,
//! and says so.
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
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

static ROWS: Mutex<Vec<Row>> = Mutex::new(Vec::new());
static MISSED: AtomicU64 = AtomicU64::new(0);

pub fn record(row: Row) {
    let mut rows = ROWS.lock().expect("phase rows");
    if rows.len() >= CAPACITY {
        // The oldest rows are the ones already read in spirit; dropping the
        // NEW one keeps whatever prefix a reader is in the middle of, and the
        // count says the record is no longer complete.
        MISSED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    rows.push(row);
}

/// Every row published since the last drain, and how many were refused for
/// want of room since then. A non-zero count means the rows are a sample.
pub fn drain() -> (Vec<Row>, u64) {
    let rows = std::mem::take(&mut *ROWS.lock().expect("phase rows"));
    (rows, MISSED.swap(0, Ordering::Relaxed))
}
