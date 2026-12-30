// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Where a search's time goes, per request and per shard: coordinator send
//! and collection, shard task, the walk's wait for the index lock, the walk,
//! the merge.
//!
//! Built only with the `diag-timing` feature. Without it every type is
//! empty, every function a no-op, `now` is 0 and requests carry no tag. With
//! it each request leaves one merge record plus one coordinator, task and
//! walk record per shard asked (never one per candidate) in a bounded
//! buffer: once full, records are dropped and counted. Nothing is formatted
//! or written on the query path: the buffer is written once, at shutdown,
//! when `SKEG_DIAG_TIMINGS_OUT` names a file. A crash or SIGKILL writes
//! nothing.
//!
//! Every search and shard task ends with an outcome, including error,
//! deadline, closed channel and dropped future. A trace still open at
//! write-out is counted as open.
//!
//! Timestamps: nanoseconds since the process's first stamp, one monotonic
//! clock, comparable across threads. 0 means "not reached".

/// `(request, shard)`: which search, on which shard.
pub type Tag = (u64, u32);

/// One interval set. Field order is the order the stamps are taken in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Record {
    /// Coordinator, per shard asked: the send started, the shard's mailbox
    /// took it, the reply was taken - in shard order, so a reply can be
    /// ready long before it is collected. `end`: `reply`, `closed` (the
    /// shard dropped the reply channel), `expired` (the search's deadline,
    /// on the send or on the reply), `abandoned` (the search ended first).
    Coord {
        req: u64,
        shard: u32,
        send_start: u64,
        send_accepted: u64,
        collected: u64,
        end: &'static str,
    },
    /// Shard task: started; asked for the index's read lock (the dimension
    /// check) and got it; began waiting for the walk (lock or pool); built
    /// the reply. A walk holding the index delays the task at the read
    /// lock as well as at the walk's own. `outcome`: `ok`, `refused`,
    /// `err`, `cancelled` (dropped before it finished; `reply_ready` is
    /// then 0).
    Task {
        req: u64,
        shard: u32,
        received: u64,
        read_from: u64,
        read_acquired: u64,
        wait_from: u64,
        reply_ready: u64,
        outcome: &'static str,
    },
    /// The walk: a pool thread took it (0 inline), the index's write lock
    /// was held, the search returned.
    Walk {
        req: u64,
        shard: u32,
        dequeued: u64,
        lock_acquired: u64,
        search_end: u64,
    },
    /// Coordinator, per request: the search started, the merge ran.
    /// `index` is [`index_tag`] of the index's name, `targets` the shards
    /// asked. `outcome`: `ok`, `err`, `cancelled`.
    Merge {
        req: u64,
        index: u64,
        targets: u32,
        start: u64,
        merge_start: u64,
        merge_end: u64,
        outcome: &'static str,
    },
    /// A maintenance job on `shard` (`u32::MAX` when not run by a shard's
    /// loop): called; past the gates and the budgets; holding the index's
    /// lock for `begin`; `begin` done; build done; holding the lock for
    /// `finish`; `finish` done. The publication is `built..finished`, of
    /// which `finish_lock..finished` under the lock. A stamp not reached is
    /// 0. `outcome`: `ran`, `not needed`, `refused: <why>`, `failed`,
    /// `cancelled` (dropped before it ended).
    Job {
        job: u64,
        shard: u32,
        kind: &'static str,
        queued: u64,
        admitted: u64,
        begin_lock: u64,
        begun: u64,
        built: u64,
        finish_lock: u64,
        finished: u64,
        outcome: &'static str,
    },
}

/// Records kept before new ones are dropped, unless
/// `SKEG_DIAG_TIMINGS_RECORDS` says otherwise. About 25 records per search
/// on 8 shards: this holds some ten thousand searches.
pub const CAPACITY: usize = 1 << 18;

/// What the buffer says about itself when it is written out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Records that found the buffer full.
    pub dropped: u64,
    /// Records that found the buffer's lock taken and waited for it.
    pub contended: u64,
    /// Traces started and not yet ended.
    pub open: u64,
    /// Records the buffer holds before it drops.
    pub capacity: usize,
}

/// Buffer capacity from `SKEG_DIAG_TIMINGS_RECORDS`. Allocated at that size
/// on the first record, so a long run never reallocates under the lock.
pub fn capacity_from(var: Option<&str>) -> usize {
    var.and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(CAPACITY)
}

/// A stable number for an index name, for the merge record.
pub fn index_tag(name: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    // Fixed keys: the same name gives the same tag across processes.
    let mut h = std::hash::DefaultHasher::new();
    name.hash(&mut h);
    h.finish()
}

/// One line per record, then the counts.
pub fn render(records: &[Record], counts: Counts) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    for r in records {
        let _ = match r {
            Record::Coord {
                req,
                shard,
                send_start,
                send_accepted,
                collected,
                end,
            } => {
                writeln!(
                    s,
                    "C {req} {shard} {send_start} {send_accepted} {collected} {end}"
                )
            }
            Record::Task {
                req,
                shard,
                received,
                read_from,
                read_acquired,
                wait_from,
                reply_ready,
                outcome,
            } => {
                writeln!(
                    s,
                    "T {req} {shard} {received} {read_from} {read_acquired} {wait_from} {reply_ready} {outcome}"
                )
            }
            Record::Walk {
                req,
                shard,
                dequeued,
                lock_acquired,
                search_end,
            } => {
                writeln!(s, "W {req} {shard} {dequeued} {lock_acquired} {search_end}")
            }
            Record::Merge {
                req,
                index,
                targets,
                start,
                merge_start,
                merge_end,
                outcome,
            } => {
                writeln!(
                    s,
                    "M {req} {index} {targets} {start} {merge_start} {merge_end} {outcome}"
                )
            }
            Record::Job {
                job,
                shard,
                kind,
                queued,
                admitted,
                begin_lock,
                begun,
                built,
                finish_lock,
                finished,
                outcome,
            } => {
                writeln!(
                    s,
                    "J {job} {shard} {kind} {queued} {admitted} {begin_lock} {begun} {built} {finish_lock} {finished} {outcome}"
                )
            }
        };
    }
    let Counts {
        dropped,
        contended,
        open,
        capacity,
    } = counts;
    let _ = writeln!(
        s,
        "dropped {dropped}\ncontended {contended}\nopen {open}\ncapacity {capacity}"
    );
    s
}

#[cfg(feature = "diag-timing")]
mod on {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock, PoisonError, TryLockError};
    use std::time::Instant;

    use super::{Counts, Record, Tag};

    static EPOCH: OnceLock<Instant> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(1);
    static OPEN: AtomicU64 = AtomicU64::new(0);
    static CONTENDED: AtomicU64 = AtomicU64::new(0);
    // One process-wide mutex, a few pushes per request and shard, contention
    // counted.
    static BUF: Mutex<(Vec<Record>, u64)> = Mutex::new((Vec::new(), 0));
    static LIMIT: OnceLock<usize> = OnceLock::new();

    fn capacity() -> usize {
        *LIMIT.get_or_init(|| {
            super::capacity_from(std::env::var("SKEG_DIAG_TIMINGS_RECORDS").ok().as_deref())
        })
    }

    pub fn now() -> u64 {
        let epoch = *EPOCH.get_or_init(Instant::now);
        // Never 0: 0 means "not reached".
        (epoch.elapsed().as_nanos() as u64).max(1)
    }

    pub fn record(r: Record) {
        let mut b = match BUF.try_lock() {
            Ok(b) => b,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => {
                CONTENDED.fetch_add(1, Ordering::Relaxed);
                BUF.lock().unwrap_or_else(PoisonError::into_inner)
            }
        };
        if b.0.capacity() == 0 {
            b.0.reserve_exact(capacity());
        }
        if b.0.len() < capacity() {
            b.0.push(r);
        } else {
            b.1 += 1;
        }
    }

    /// Everything recorded so far, and the counts; the buffer and its
    /// counts start again from empty. The open traces stay counted.
    pub fn drain() -> (Vec<Record>, Counts) {
        let mut b = BUF.lock().unwrap_or_else(PoisonError::into_inner);
        let counts = Counts {
            dropped: std::mem::take(&mut b.1),
            contended: CONTENDED.swap(0, Ordering::Relaxed),
            open: OPEN.load(Ordering::Relaxed),
            capacity: capacity(),
        };
        (std::mem::take(&mut b.0), counts)
    }

    /// One shard's side of a search, as the coordinator sees it.
    struct Sent {
        shard: u32,
        send_start: u64,
        send_accepted: u64,
        collected: u64,
        end: &'static str,
    }

    /// The coordinator's trace of one search. Written out when dropped:
    /// `cancelled` unless [`finish`](Self::finish) said otherwise.
    pub struct SearchTrace {
        req: u64,
        index: u64,
        start: u64,
        sent: Vec<Sent>,
        merge: (u64, u64),
        outcome: &'static str,
    }

    impl SearchTrace {
        pub fn start(name: &str) -> Self {
            OPEN.fetch_add(1, Ordering::Relaxed);
            Self {
                req: NEXT.fetch_add(1, Ordering::Relaxed),
                index: super::index_tag(name),
                start: now(),
                sent: Vec::new(),
                merge: (0, 0),
                outcome: "cancelled",
            }
        }

        /// The tag the request to `shard` carries.
        pub fn tag(&self, shard: usize) -> Tag {
            (self.req, shard as u32)
        }

        pub fn sending(&mut self, shard: usize) {
            self.sent.push(Sent {
                shard: shard as u32,
                send_start: now(),
                send_accepted: 0,
                collected: 0,
                end: "abandoned",
            });
        }

        pub fn accepted(&mut self, shard: usize) {
            if let Some(s) = self.slot(shard) {
                s.send_accepted = now();
            }
        }

        /// `shard`'s side ended: `reply` stamps the collection.
        pub fn ended(&mut self, shard: usize, end: &'static str) {
            if let Some(s) = self.slot(shard) {
                if end == "reply" {
                    s.collected = now();
                }
                s.end = end;
            }
        }

        pub fn merging(&mut self) {
            self.merge.0 = now();
        }

        pub fn merged(&mut self) {
            self.merge.1 = now();
        }

        pub fn finish(&mut self, ok: bool) {
            self.outcome = if ok { "ok" } else { "err" };
        }

        fn slot(&mut self, shard: usize) -> Option<&mut Sent> {
            self.sent.iter_mut().rev().find(|s| s.shard == shard as u32)
        }
    }

    impl Drop for SearchTrace {
        fn drop(&mut self) {
            for s in &self.sent {
                record(Record::Coord {
                    req: self.req,
                    shard: s.shard,
                    send_start: s.send_start,
                    send_accepted: s.send_accepted,
                    collected: s.collected,
                    end: s.end,
                });
            }
            record(Record::Merge {
                req: self.req,
                index: self.index,
                targets: self.sent.len() as u32,
                start: self.start,
                merge_start: self.merge.0,
                merge_end: self.merge.1,
                outcome: self.outcome,
            });
            OPEN.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// A shard task's trace of one search. Written out when dropped:
    /// `cancelled` unless [`finish`](Self::finish) gave the outcome.
    pub struct TaskTrace {
        tag: Tag,
        received: u64,
        read_from: u64,
        read_acquired: u64,
        wait_from: u64,
        reply_ready: u64,
        outcome: &'static str,
    }

    impl TaskTrace {
        pub fn start(tag: Tag) -> Self {
            OPEN.fetch_add(1, Ordering::Relaxed);
            Self {
                tag,
                received: now(),
                read_from: 0,
                read_acquired: 0,
                wait_from: 0,
                reply_ready: 0,
                outcome: "cancelled",
            }
        }

        pub fn tag(&self) -> Tag {
            self.tag
        }

        pub fn reading(&mut self) {
            self.read_from = now();
        }

        pub fn read(&mut self) {
            self.read_acquired = now();
        }

        pub fn waiting(&mut self) {
            self.wait_from = now();
        }

        pub fn finish(&mut self, outcome: &'static str) {
            self.reply_ready = now();
            self.outcome = outcome;
        }
    }

    tokio::task_local! {
        static SHARD: u32;
    }

    /// Run `f` with its maintenance jobs attributed to `shard`.
    pub async fn with_shard<F: std::future::Future>(shard: usize, f: F) -> F::Output {
        SHARD.scope(shard as u32, f).await
    }

    /// A maintenance job's trace. Written out when dropped: `cancelled`
    /// unless [`end`](Self::end) gave the outcome.
    pub struct JobTrace {
        job: u64,
        shard: u32,
        kind: &'static str,
        t: [u64; 7],
        outcome: &'static str,
    }

    impl JobTrace {
        pub fn start(kind: &'static str) -> Self {
            OPEN.fetch_add(1, Ordering::Relaxed);
            let mut t = [0; 7];
            t[0] = now();
            Self {
                job: NEXT.fetch_add(1, Ordering::Relaxed),
                shard: SHARD.try_with(|s| *s).unwrap_or(u32::MAX),
                kind,
                t,
                outcome: "cancelled",
            }
        }
        pub fn admitted(&mut self) {
            self.t[1] = now();
        }
        pub fn begin_lock(&mut self) {
            self.t[2] = now();
        }
        pub fn begun(&mut self) {
            self.t[3] = now();
        }
        pub fn built(&mut self) {
            self.t[4] = now();
        }
        pub fn finish_lock(&mut self) {
            self.t[5] = now();
        }
        pub fn finished(&mut self) {
            self.t[6] = now();
        }
        pub fn end(&mut self, outcome: &'static str) {
            self.outcome = outcome;
        }
    }

    impl Drop for JobTrace {
        fn drop(&mut self) {
            let [
                queued,
                admitted,
                begin_lock,
                begun,
                built,
                finish_lock,
                finished,
            ] = self.t;
            record(Record::Job {
                job: self.job,
                shard: self.shard,
                kind: self.kind,
                queued,
                admitted,
                begin_lock,
                begun,
                built,
                finish_lock,
                finished,
                outcome: self.outcome,
            });
            OPEN.fetch_sub(1, Ordering::Relaxed);
        }
    }

    impl Drop for TaskTrace {
        fn drop(&mut self) {
            record(Record::Task {
                req: self.tag.0,
                shard: self.tag.1,
                received: self.received,
                read_from: self.read_from,
                read_acquired: self.read_acquired,
                wait_from: self.wait_from,
                reply_ready: self.reply_ready,
                outcome: self.outcome,
            });
            OPEN.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

#[cfg(not(feature = "diag-timing"))]
mod on {
    use super::{Counts, Record, Tag};

    #[inline(always)]
    pub fn now() -> u64 {
        0
    }
    #[inline(always)]
    pub fn record(_: Record) {}
    pub fn drain() -> (Vec<Record>, Counts) {
        (Vec::new(), Counts::default())
    }

    pub struct SearchTrace;
    #[allow(clippy::unused_self)]
    impl SearchTrace {
        #[inline(always)]
        pub fn start(_: &str) -> Self {
            Self
        }
        #[inline(always)]
        pub fn tag(&self, _: usize) -> Tag {
            (0, 0)
        }
        #[inline(always)]
        pub fn sending(&mut self, _: usize) {}
        #[inline(always)]
        pub fn accepted(&mut self, _: usize) {}
        #[inline(always)]
        pub fn ended(&mut self, _: usize, _: &'static str) {}
        #[inline(always)]
        pub fn merging(&mut self) {}
        #[inline(always)]
        pub fn merged(&mut self) {}
        #[inline(always)]
        pub fn finish(&mut self, _: bool) {}
    }

    pub async fn with_shard<F: std::future::Future>(_: usize, f: F) -> F::Output {
        f.await
    }

    pub struct JobTrace;
    #[allow(clippy::unused_self)]
    impl JobTrace {
        #[inline(always)]
        pub fn start(_: &'static str) -> Self {
            Self
        }
        #[inline(always)]
        pub fn admitted(&mut self) {}
        #[inline(always)]
        pub fn begin_lock(&mut self) {}
        #[inline(always)]
        pub fn begun(&mut self) {}
        #[inline(always)]
        pub fn built(&mut self) {}
        #[inline(always)]
        pub fn finish_lock(&mut self) {}
        #[inline(always)]
        pub fn finished(&mut self) {}
        #[inline(always)]
        pub fn end(&mut self, _: &'static str) {}
    }

    pub struct TaskTrace;
    #[allow(clippy::unused_self)]
    impl TaskTrace {
        #[inline(always)]
        pub fn start(_: Tag) -> Self {
            Self
        }
        #[inline(always)]
        pub fn tag(&self) -> Tag {
            (0, 0)
        }
        #[inline(always)]
        pub fn reading(&mut self) {}
        #[inline(always)]
        pub fn read(&mut self) {}
        #[inline(always)]
        pub fn waiting(&mut self) {}
        #[inline(always)]
        pub fn finish(&mut self, _: &'static str) {}
    }
}

pub use on::{JobTrace, SearchTrace, TaskTrace, drain, now, record, with_shard};

/// A maintenance label as a static name for the record.
pub fn job_kind(label: &str) -> &'static str {
    match label {
        "flush" | "part-flush" | "small-flush" | "converted-flush" => "flush",
        "runs-merge" => "runs-merge",
        "delete-patch" => "delete-patch",
        "consolidate" => "consolidate",
        "ivf" => "ivf",
        _ => "other",
    }
}

/// Write the records to the file `SKEG_DIAG_TIMINGS_OUT` names, if any; a
/// build without the feature writes nothing. Called after connections and
/// shards have stopped, so every trace has ended: `open` above zero names a
/// task that outlived its shard.
pub fn dump_from_env() -> std::io::Result<()> {
    if !cfg!(feature = "diag-timing") {
        return Ok(());
    }
    let Some(path) = std::env::var_os("SKEG_DIAG_TIMINGS_OUT") else {
        return Ok(());
    };
    let (records, counts) = drain();
    std::fs::write(path, render(&records, counts))
}
