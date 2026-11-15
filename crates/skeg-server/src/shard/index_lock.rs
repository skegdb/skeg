// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! One resident index's lock, the numbers the shard needs about the index
//! without taking it, and a way for the shard's runtime to take it without
//! blocking.
//!
//! A module of its own so `inner` is reachable from nowhere else: the write
//! guard's `Drop` rewrites the mirror, which no mutation site can bypass
//! only while no sibling module reaches the `RwLock`.

use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::time::Duration;

use parking_lot::RwLock;

use super::lock_queue::Queue;
use super::{VectorBackend, Vindex, now_ms};

/// Backstop on an async acquisition's wait, not its mechanism. Every release
/// notifies and a waiter registers BEFORE it tries, so no release is missed.
/// Long enough that contention is not a stream of timers, short enough that
/// a missed wakeup costs a second, not a hang.
const ACQUIRE_BACKSTOP: Duration = Duration::from_secs(1);

#[cfg(test)]
thread_local! {
    /// Asynchronous waits on this thread that ended on `ACQUIRE_BACKSTOP`
    /// rather than on a wakeup.
    static BACKSTOP_EXPIRIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// One resident index's lock, and what the shard reads about the index
/// WITHOUT taking it: a mirror of the backend's memory and row numbers, last
/// access, and whether it can be evicted.
///
/// The write guard's `Drop` writes the mirror before releasing. The backend
/// is reachable only through this lock and every mutation (insert, delete,
/// search prepare, flush, consolidate, the swap ending a maintenance job)
/// holds a write guard, so a new mutation site cannot forget the mirror.
/// Granularity is one guard hold: while a guard is held (a whole search
/// walk) the mirror is the value at the previous release.
///
/// The mirror's values are published together under a sequence counter and
/// read together: never one release's bytes with another's rows.
///
/// On the shard's runtime use [`read_async`] and [`write_async`] (try, then
/// wait for a release). Blocking `read` and `write` are for threads that are
/// no runtime's (search pool, blocking task). A search walk holds the write
/// lock for its whole duration on a pool thread: a blocking acquisition on
/// the runtime behind it would park every request on the shard.
///
/// [`read_async`]: IndexLock::read_async
/// [`write_async`]: IndexLock::write_async
pub(super) struct IndexLock {
    inner: RwLock<Vindex>,
    /// The scoped index name: the key of the failpoint in the publish, and
    /// what a log line names.
    name: String,
    /// The mirror, published into a ring of cells. `published` counts
    /// publishes and names the live cell (`published % CELLS`); each cell
    /// carries the count it was filled for. A reader takes the live cell and
    /// checks that count before and after: equal means one release's values,
    /// not refilled underneath.
    ///
    /// A reader never waits or spins for a publisher: the live cell is
    /// always complete, and waiting for another thread is not allowed on the
    /// shard's runtime. It reads twice only if CELLS whole mutations landed
    /// while it read one cell.
    mirror: [ResidentCell; CELLS],
    published: AtomicU64,
    /// `now_ms()` of the last access (lookup via `get_or_reopen`). Drives
    /// the tiering controller's LRU eviction ordering.
    last_access: AtomicU64,
    /// Every acquisition, blocking or asynchronous, read or write, in order
    /// of arrival: no later arrival of either kind overtakes a waiter.
    /// Posted by every release.
    queue: Queue,
    /// Loop rounds of async acquisitions that did not get the lock. A waiter
    /// woken by its release goes round once; a poller goes round as long as
    /// it waits. A test reads it to keep the wait from becoming a poll.
    contended_rounds: AtomicU64,
    /// Test hook: run once by an asynchronous acquisition, between a failed
    /// try and its wait.
    #[cfg(test)]
    between_try_and_wait: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Disk-backed, so it can be evicted and reopened; a flat index lives
    /// in RAM only. Fixed for the life of the entry.
    pub(super) evictable: bool,
}

/// Cells in the mirror's ring. A cell is refilled only after this many more
/// publishes, so a reader sees a refill long before the count could wrap to
/// what it read.
const CELLS: usize = 4;

/// One mirror cell: a snapshot and the publish it was filled for.
#[derive(Default)]
struct ResidentCell {
    /// Publish count this cell holds, or `u64::MAX` while being filled: a
    /// reader seeing that skips the cell.
    stamp: AtomicU64,
    resident_bytes: AtomicU64,
    bytes_ram: AtomicU64,
    bytes_mapped: AtomicU64,
    query_cache_bytes: AtomicU64,
    query_cache_budget: AtomicU64,
    vectors: AtomicU64,
}

/// A cell being filled, in a state no reader may accept.
const FILLING: u64 = u64::MAX;

impl ResidentCell {
    /// Fill the cell for publish `stamp`. The stamp goes to `FILLING`
    /// first, so a reader cannot take the pair while it is half written.
    ///
    /// The fence keeps the fields' stores after `FILLING`: a reader that
    /// sees any new field then sees `FILLING` or later on its recheck. The
    /// release store alone orders only what precedes it.
    fn store(&self, stamp: u64, snapshot: ResidentSnapshot) {
        self.stamp.store(FILLING, Ordering::Release);
        fence(Ordering::Release);
        self.resident_bytes
            .store(snapshot.resident_bytes as u64, Ordering::Relaxed);
        self.bytes_ram.store(snapshot.bytes_ram, Ordering::Relaxed);
        self.bytes_mapped
            .store(snapshot.bytes_mapped, Ordering::Relaxed);
        self.query_cache_bytes
            .store(snapshot.query_cache_bytes, Ordering::Relaxed);
        self.query_cache_budget
            .store(snapshot.query_cache_budget, Ordering::Relaxed);
        self.vectors
            .store(snapshot.vectors as u64, Ordering::Relaxed);
        self.stamp.store(stamp, Ordering::Release);
    }

    /// The snapshot, if this cell holds the one published as `want` and was
    /// not refilled while read.
    #[allow(clippy::cast_possible_truncation)] // byte and row counts on a 64-bit host
    fn load(&self, want: u64, name: &str) -> Option<ResidentSnapshot> {
        if self.stamp.load(Ordering::Acquire) != want {
            return None;
        }
        let resident_bytes = self.resident_bytes.load(Ordering::Relaxed) as usize;
        let bytes_ram = self.bytes_ram.load(Ordering::Relaxed);
        let bytes_mapped = self.bytes_mapped.load(Ordering::Relaxed);
        let query_cache_bytes = self.query_cache_bytes.load(Ordering::Relaxed);
        let query_cache_budget = self.query_cache_budget.load(Ordering::Relaxed);
        // A test parks the reader here, with one field of the pair in hand,
        // and publishes until this very cell is refilled underneath it.
        crate::search_gate_blocking_at!(
            crate::failpoint::SearchFailpoint::ReaderHoldsHalfTheMirror,
            name
        );
        let vectors = self.vectors.load(Ordering::Relaxed) as usize;
        let snapshot = ResidentSnapshot {
            resident_bytes,
            bytes_ram,
            bytes_mapped,
            query_cache_bytes,
            query_cache_budget,
            vectors,
        };
        // The fields' loads stay before the recheck: the fence pairs with
        // the one in `store`, so a field from a refill makes the recheck see
        // that refill. The acquire load alone orders only what follows it.
        fence(Ordering::Acquire);
        // Still the same publish after reading both: nothing refilled the
        // cell underneath this read.
        (self.stamp.load(Ordering::Acquire) == want).then_some(snapshot)
    }
}

/// The mirror's values, from one release of the write lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ResidentSnapshot {
    pub(super) resident_bytes: usize,
    pub(super) bytes_ram: u64,
    pub(super) bytes_mapped: u64,
    pub(super) query_cache_bytes: u64,
    pub(super) query_cache_budget: u64,
    pub(super) vectors: usize,
}

impl IndexLock {
    /// The scoped index name.
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn new(name: &str, mut vindex: Vindex) -> Self {
        vindex.settle_memory();
        let evictable = matches!(vindex.backend, VectorBackend::Disk(_));
        let mirror: [ResidentCell; CELLS] = Default::default();
        // Filled before `vindex` moves into the lock, while nobody else sees it.
        mirror[0].store(0, vindex.memory_snapshot());
        Self {
            name: name.to_owned(),
            mirror,
            published: AtomicU64::new(0),
            last_access: AtomicU64::new(now_ms()),
            queue: Queue::new(),
            contended_rounds: AtomicU64::new(0),
            #[cfg(test)]
            between_try_and_wait: parking_lot::Mutex::new(None),
            evictable,
            inner: RwLock::new(vindex),
        }
    }

    /// Publish the mirror from the backend's numbers: fill the next cell,
    /// then name it by raising the publish count. Called only by the write
    /// guard's `Drop`, so publishes are serial.
    fn publish(&self, vindex: &Vindex) {
        let stamp = self.published.load(Ordering::Relaxed) + 1;
        self.mirror[stamp as usize % CELLS].store(stamp, vindex.memory_snapshot());
        // A test parks the publish here, between filling and naming the
        // cell, to prove a reader takes the previous complete snapshot,
        // without waiting.
        crate::search_gate_blocking_at!(
            crate::failpoint::SearchFailpoint::PublishHoldsHalfTheMirror,
            &self.name
        );
        self.published.store(stamp, Ordering::Release);
    }

    /// The mirror as of the last completed publish: all values from one
    /// release, never a wait. A reader whose cell was refilled under it
    /// takes the newer one: one more cell read, and only after `CELLS` whole
    /// mutations landed meanwhile.
    pub(super) fn snapshot(&self) -> ResidentSnapshot {
        loop {
            let stamp = self.published.load(Ordering::Acquire);
            if let Some(snapshot) = self.mirror[stamp as usize % CELLS].load(stamp, &self.name) {
                return snapshot;
            }
        }
    }

    /// The read guard, blocking: for a thread that is nobody's runtime.
    pub(super) fn read(&self) -> IndexReadGuard<'_> {
        IndexReadGuard {
            guard: Some(self.queue.blocking(|| self.inner.try_read())),
            lock: self,
        }
    }

    /// Blocking write guard, for a thread that is no runtime's. Its release
    /// publishes the mirror and wakes async acquisitions.
    pub(super) fn write(&self) -> IndexWriteGuard<'_> {
        IndexWriteGuard {
            guard: Some(self.queue.blocking(|| self.inner.try_write())),
            lock: self,
        }
    }

    /// Take the read lock without blocking the task's thread, run `f` under
    /// it, release. The guard never outlives the closure, so it cannot be
    /// held across an `.await`. Preferred form:
    /// [`read_async`](Self::read_async) is for callers that must hold the
    /// guard across statements, and the compiler cannot tell that wrapper
    /// from a bare `parking_lot` guard.
    pub(super) async fn with_read<R>(&self, f: impl FnOnce(&Vindex) -> R) -> R {
        let guard = self.read_async().await;
        f(&guard)
    }

    /// [`with_read`](Self::with_read) for the write lock: the mirror is
    /// published when the closure returns, before anything else runs.
    pub(super) async fn with_write<R>(&self, f: impl FnOnce(&mut Vindex) -> R) -> R {
        let mut guard = self.write_async().await;
        f(&mut guard)
    }

    /// The read guard without blocking the task's thread: tried, then waited
    /// for with the runtime free. Must still not be held across an `.await`:
    /// `clippy::await_holding_lock` (denied) does not see through this
    /// wrapper, which is why [`with_read`](Self::with_read) exists.
    pub(super) async fn read_async(&self) -> IndexReadGuard<'_> {
        let guard = self.acquire(|| self.inner.try_read()).await;
        IndexReadGuard {
            guard: Some(guard),
            lock: self,
        }
    }

    /// [`read_async`](Self::read_async) for the write guard.
    pub(super) async fn write_async(&self) -> IndexWriteGuard<'_> {
        let guard = self.acquire(|| self.inner.try_write()).await;
        IndexWriteGuard {
            guard: Some(guard),
            lock: self,
        }
    }

    /// Retry `attempt` in this task's turn until it succeeds, waiting for a
    /// change of the queue in between. Dropped while waiting, it gives its
    /// place up.
    async fn acquire<T>(&self, attempt: impl Fn() -> Option<T>) -> T {
        let mut place = self.queue.place();
        loop {
            let waiting = self.queue.changed();
            tokio::pin!(waiting);
            // Created here, before the attempt below: the queue posts with
            // `notify_waiters`, which reaches every `Notified` created
            // before the post, so a release or turn after this point wakes
            // this task. `enable` adds nothing to that; it matters only for
            // `notify_one`, which the queue does not use.
            waiting.as_mut().enable();
            if let Some(guard) = place.try_enter(&attempt) {
                return guard;
            }
            #[cfg(test)]
            if let Some(hook) = self.between_try_and_wait.lock().take() {
                hook();
            }
            self.contended_rounds.fetch_add(1, Ordering::Relaxed);
            let woken = tokio::time::timeout(ACQUIRE_BACKSTOP, waiting).await;
            #[cfg(test)]
            if woken.is_err() {
                BACKSTOP_EXPIRIES.with(|n| n.set(n.get() + 1));
            }
            let _ = woken;
        }
    }

    /// Whether any operation holds the lock. A reader counts too: it keeps
    /// the entry in use and blocks eviction, though it cannot change the
    /// mirror.
    pub(super) fn is_busy(&self) -> bool {
        self.inner.is_locked()
    }

    /// Stamp this index as accessed now.
    pub(super) fn touch(&self) {
        self.last_access.store(now_ms(), Ordering::Relaxed);
    }

    /// Rounds every asynchronous acquisition of this lock has spent
    /// waiting, in total.
    #[cfg(test)]
    pub(super) fn contended_rounds(&self) -> u64 {
        self.contended_rounds.load(Ordering::Relaxed)
    }

    /// Milliseconds (process clock) of the last recorded access.
    pub(super) fn last_access_ms(&self) -> u64 {
        self.last_access.load(Ordering::Relaxed)
    }
}

/// Write guard on an [`IndexLock`]: the index, mutably. On release: publish
/// the mirror, then wake the waiters.
pub(super) struct IndexWriteGuard<'a> {
    /// `Some` until `Drop`, which releases it by hand so the waiters can
    /// be woken after the release, not before.
    guard: Option<parking_lot::RwLockWriteGuard<'a, Vindex>>,
    lock: &'a IndexLock,
}

impl std::ops::Deref for IndexWriteGuard<'_> {
    type Target = Vindex;
    fn deref(&self) -> &Vindex {
        self.guard.as_deref().expect("held until Drop")
    }
}

impl std::ops::DerefMut for IndexWriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut Vindex {
        self.guard.as_deref_mut().expect("held until Drop")
    }
}

/// Read guard on an [`IndexLock`]. On release the waiters are woken: every
/// release notifies, whichever guard, or a waiting task would sleep through
/// it.
pub(super) struct IndexReadGuard<'a> {
    guard: Option<parking_lot::RwLockReadGuard<'a, Vindex>>,
    lock: &'a IndexLock,
}

impl std::ops::Deref for IndexReadGuard<'_> {
    type Target = Vindex;
    fn deref(&self) -> &Vindex {
        self.guard.as_deref().expect("held until Drop")
    }
}

impl Drop for IndexReadGuard<'_> {
    fn drop(&mut self) {
        drop(self.guard.take());
        self.lock.queue.released();
    }
}

impl Drop for IndexWriteGuard<'_> {
    fn drop(&mut self) {
        // Settle the memory promise and publish while still locked, release,
        // then wake the queue's head: woken before the release it would try,
        // fail and wait again.
        if let Some(mut guard) = self.guard.take() {
            guard.settle_memory();
            self.lock.publish(&guard);
            drop(guard);
        }
        self.lock.queue.released();
    }
}

#[cfg(test)]
mod tests {
    use super::{BACKSTOP_EXPIRIES, IndexLock};
    use crate::shard::{VectorBackend, Vindex};
    use skeg_vector::{FlatIndex, QuantKind};

    #[test]
    fn a_read_in_progress_is_busy_for_eviction() {
        let lock = IndexLock::new(
            "read-busy",
            Vindex::new(
                VectorBackend::Flat(Box::new(FlatIndex::new(4, QuantKind::F32))),
                0,
            ),
        );
        let _read = lock.read();
        assert!(
            lock.is_busy(),
            "a read guard keeps the index in use and eviction must refuse it"
        );
    }

    /// Two readers on threads of their own keep the lock read-held between
    /// them: each takes it again before the other lets go, and lets go
    /// once the other holds it or after `HOLD`. An asynchronous writer waits
    /// on a runtime meanwhile. It must get the lock: readers that arrive
    /// while it waits do not overtake it for ever.
    ///
    /// Scheduling assumed: both reader threads and the runtime's thread are
    /// scheduled; nothing about their order or speed. A reader holds at most
    /// `HOLD` once the writer waits, so the writer's bound is a few `HOLD`s;
    /// `LIMIT` is far above that and far below the relay's length.
    #[test]
    fn a_waiting_async_writer_is_not_overtaken_by_readers_for_ever() {
        let (got, waited, overtaking) = relay_against(|lock, limit| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap();
            rt.block_on(async {
                tokio::time::timeout(limit, async { drop(lock.write_async().await) }).await
            })
            .is_ok()
        });
        assert!(
            got,
            "the writer waited {waited:?} while readers took the lock {overtaking} times after it began waiting"
        );
    }

    /// The relay with readers that take the lock as the shard's runtime
    /// does, through `read_async`.
    #[test]
    fn a_waiting_async_writer_is_not_overtaken_by_async_readers_for_ever() {
        let (got, waited, overtaking) = relay_of(Read::Async, |lock, limit| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap();
            rt.block_on(async {
                tokio::time::timeout(limit, async { drop(lock.write_async().await) }).await
            })
            .is_ok()
        });
        assert!(
            got,
            "the writer waited {waited:?} while readers took the lock {overtaking} times after it began waiting"
        );
    }

    /// A writer given up while it waited leaves no reader behind it: a
    /// blocking reader queued behind it while it waited, and an
    /// asynchronous one after, both go through once it is gone.
    #[test]
    fn a_cancelled_async_writer_holds_no_reader_back() {
        use std::time::{Duration, Instant};
        let lock = std::sync::Arc::new(IndexLock::new(
            "cancelled",
            Vindex::new(
                VectorBackend::Flat(Box::new(FlatIndex::new(4, QuantKind::F32))),
                0,
            ),
        ));
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let held = lock.read();
        let (tx, rx) = std::sync::mpsc::channel();
        rt.block_on(async {
            let writer = lock.write_async();
            tokio::pin!(writer);
            let queued = tokio::time::timeout(Duration::from_millis(1), writer.as_mut()).await;
            assert!(queued.is_err(), "the writer got the lock under a reader");
            assert_eq!(lock.queue.waiting(), 1, "the writer is queued");
            let reader = std::sync::Arc::clone(&lock);
            std::thread::spawn(move || {
                drop(reader.read());
                let _ = tx.send(());
            });
            // The reader is queued behind the writer: it let the queue's
            // mutex go only to sleep on the condvar.
            let deadline = Instant::now() + Duration::from_secs(2);
            while lock.queue.waiting() < 2 {
                assert!(
                    Instant::now() < deadline,
                    "the reader never reached the queue"
                );
                tokio::task::yield_now().await;
            }
        });
        assert!(
            rx.recv_timeout(Duration::from_secs(2)).is_ok(),
            "a blocking read still waits for a writer that is gone"
        );
        drop(held);
        let read = rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(2), lock.read_async())
                .await
                .map(drop)
        });
        assert!(
            read.is_ok(),
            "an asynchronous read waits for a writer that is gone"
        );
        assert_eq!(lock.queue.waiting(), 0, "nobody left in the queue");
    }

    /// Three asynchronous writers take the lock in turn, each asking again
    /// as soon as it lets go, so one is always waiting. A reader that
    /// arrives meanwhile, of either kind, must still get the lock: writers
    /// that arrive after it do not overtake it for ever.
    #[test]
    fn a_reader_is_not_overtaken_by_writers_for_ever() {
        for kind in [Read::Blocking, Read::Async] {
            let (got, waited, overtaking) = writers_against(|lock, limit| {
                let lock = std::sync::Arc::clone(lock);
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_time()
                        .build()
                        .unwrap();
                    match kind {
                        Read::Blocking => drop(lock.read()),
                        Read::Async => drop(rt.block_on(lock.read_async())),
                    }
                    let _ = tx.send(());
                });
                rx.recv_timeout(limit).is_ok()
            });
            assert!(
                got,
                "the reader waited {waited:?} while writers took the lock {overtaking} times after it arrived"
            );
        }
    }

    /// The same three writers against a fourth: it gets the lock, other
    /// writers arriving after it do not take it for ever.
    #[test]
    fn a_writer_is_not_overtaken_by_writers_for_ever() {
        let (got, waited, overtaking) = writers_against(|lock, limit| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap();
            rt.block_on(async {
                tokio::time::timeout(limit, async { drop(lock.write_async().await) }).await
            })
            .is_ok()
        });
        assert!(
            got,
            "the writer waited {waited:?} while writers took the lock {overtaking} times after it arrived"
        );
    }

    /// Run `contender` (whether it got the lock within the limit it is
    /// given) against three asynchronous writers taking the lock in turn:
    /// whether it got it, how long it waited, how many writes began after
    /// it arrived.
    fn writers_against(
        contender: impl FnOnce(&std::sync::Arc<IndexLock>, std::time::Duration) -> bool,
    ) -> (bool, std::time::Duration, u64) {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::time::{Duration, Instant};
        const HOLD: Duration = Duration::from_millis(5);
        const LIMIT: Duration = Duration::from_secs(2);
        let lock = Arc::new(IndexLock::new(
            "writers",
            Vindex::new(
                VectorBackend::Flat(Box::new(FlatIndex::new(4, QuantKind::F32))),
                0,
            ),
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let writes = Arc::new(AtomicU64::new(0));
        let writers: Vec<_> = (0..3)
            .map(|_| {
                let (lock, stop, writes) =
                    (Arc::clone(&lock), Arc::clone(&stop), Arc::clone(&writes));
                std::thread::spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_time()
                        .build()
                        .unwrap();
                    while !stop.load(Ordering::Relaxed) {
                        let g = rt.block_on(lock.write_async());
                        writes.fetch_add(1, Ordering::Relaxed);
                        std::thread::sleep(HOLD);
                        drop(g);
                    }
                })
            })
            .collect();
        let deadline = Instant::now() + LIMIT;
        while writes.load(Ordering::Relaxed) < 6 {
            assert!(Instant::now() < deadline, "the writers never got going");
            std::thread::yield_now();
        }
        let started = Instant::now();
        let writes_before = writes.load(Ordering::Relaxed);
        let got = contender(&lock, LIMIT);
        let waited = started.elapsed();
        let overtaking = writes.load(Ordering::Relaxed) - writes_before;
        stop.store(true, Ordering::Relaxed);
        let deadline = Instant::now() + LIMIT;
        for w in writers {
            while !w.is_finished() {
                assert!(
                    Instant::now() < deadline,
                    "a writer never came back from the lock"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            w.join().unwrap();
        }
        (got, waited, overtaking)
    }

    /// The lock released between an asynchronous waiter's failed try and
    /// its wait: the waiter is woken by that release, not recovered by the
    /// backstop. Deterministic: the release runs inside the waiter's
    /// acquisition, at that point.
    #[test]
    fn a_release_between_try_and_wait_wakes_the_waiter() {
        use std::time::Duration;
        let lock = std::sync::Arc::new(IndexLock::new(
            "release-wakes",
            Vindex::new(
                VectorBackend::Flat(Box::new(FlatIndex::new(4, QuantKind::F32))),
                0,
            ),
        ));
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let (gone_tx, gone_rx) = std::sync::mpsc::channel();
        let holder = {
            let lock = std::sync::Arc::clone(&lock);
            std::thread::spawn(move || {
                let g = lock.read();
                held_tx.send(()).unwrap();
                let _ = go_rx.recv();
                drop(g);
                gone_tx.send(()).unwrap();
            })
        };
        held_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the holder took the lock");
        *lock.between_try_and_wait.lock() = Some(Box::new(move || {
            go_tx.send(()).unwrap();
            gone_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("the holder released");
        }));
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let before = BACKSTOP_EXPIRIES.with(std::cell::Cell::get);
        let got = rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(5), lock.write_async())
                .await
                .map(drop)
        });
        assert!(got.is_ok(), "the writer never got the lock");
        assert_eq!(
            BACKSTOP_EXPIRIES.with(std::cell::Cell::get) - before,
            0,
            "woken by the backstop, not by the release"
        );
        holder.join().unwrap();
    }

    /// The writer ahead cancelled between a queued reader's failed try and
    /// its wait: the reader is woken by the writer leaving the queue, not
    /// recovered by the backstop.
    #[test]
    fn a_cancellation_between_try_and_wait_wakes_the_waiter() {
        use std::time::{Duration, Instant};
        let lock = std::sync::Arc::new(IndexLock::new(
            "cancel-wakes",
            Vindex::new(
                VectorBackend::Flat(Box::new(FlatIndex::new(4, QuantKind::F32))),
                0,
            ),
        ));
        let held = lock.read();
        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
        let (left_tx, left_rx) = std::sync::mpsc::channel();
        let writer = {
            let lock = std::sync::Arc::clone(&lock);
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .build()
                    .unwrap();
                rt.block_on(async {
                    tokio::select! {
                        _ = lock.write_async() => panic!("the writer got the lock under a reader"),
                        _ = cancel_rx => {}
                    }
                });
                left_tx.send(()).unwrap();
            })
        };
        // The writer is queued and past its hook point before the hook is set.
        let deadline = Instant::now() + Duration::from_secs(2);
        while lock.contended_rounds() < 1 {
            assert!(Instant::now() < deadline, "the writer never queued");
            std::thread::yield_now();
        }
        *lock.between_try_and_wait.lock() = Some(Box::new(move || {
            cancel_tx.send(()).unwrap();
            left_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("the writer left");
        }));
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let before = BACKSTOP_EXPIRIES.with(std::cell::Cell::get);
        let got = rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(5), lock.read_async())
                .await
                .map(drop)
        });
        assert!(got.is_ok(), "the reader never got the lock");
        assert_eq!(
            BACKSTOP_EXPIRIES.with(std::cell::Cell::get) - before,
            0,
            "woken by the backstop, not by the cancellation"
        );
        drop(held);
        writer.join().unwrap();
    }

    /// The same relay against the blocking writer, which queues in the
    /// `RwLock` itself: the control that the relay lets a queued writer in.
    #[test]
    fn a_waiting_blocking_writer_is_not_overtaken_by_readers_for_ever() {
        let (got, waited, overtaking) = relay_against(|lock, limit| {
            let lock = std::sync::Arc::clone(lock);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                drop(lock.write());
                let _ = tx.send(());
            });
            rx.recv_timeout(limit).is_ok()
        });
        assert!(
            got,
            "the writer waited {waited:?} while readers took the lock {overtaking} times after it began waiting"
        );
    }

    /// Run `writer` (which returns whether it got the lock within the limit
    /// it is given) against the reader relay: whether it got it, how long it
    /// waited, and how many reads began after it started waiting.
    fn relay_against(
        writer: impl FnOnce(&std::sync::Arc<IndexLock>, std::time::Duration) -> bool,
    ) -> (bool, std::time::Duration, u64) {
        relay_of(Read::Blocking, writer)
    }

    /// How the relay's readers take the lock.
    #[derive(Clone, Copy)]
    enum Read {
        Blocking,
        /// `read_async`, on a runtime of the reader's thread.
        Async,
    }

    fn relay_of(
        kind: Read,
        writer: impl FnOnce(&std::sync::Arc<IndexLock>, std::time::Duration) -> bool,
    ) -> (bool, std::time::Duration, u64) {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::sync::{Arc, mpsc};
        use std::time::{Duration, Instant};
        const HOLD: Duration = Duration::from_millis(50);
        const LIMIT: Duration = Duration::from_secs(2);
        let lock = Arc::new(IndexLock::new(
            "relay",
            Vindex::new(
                VectorBackend::Flat(Box::new(FlatIndex::new(4, QuantKind::F32))),
                0,
            ),
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let reads = Arc::new(AtomicU64::new(0));
        let (to_0, from_1) = mpsc::channel::<()>();
        let (to_1, from_0) = mpsc::channel::<()>();
        let reader = |me: mpsc::Receiver<()>, peer: mpsc::Sender<()>, first: bool| {
            let (lock, stop, reads) = (Arc::clone(&lock), Arc::clone(&stop), Arc::clone(&reads));
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .build()
                    .unwrap();
                let read = || match kind {
                    Read::Blocking => lock.read(),
                    Read::Async => rt.block_on(lock.read_async()),
                };
                if !first && me.recv().is_err() {
                    return;
                }
                let mut held = Some(read());
                loop {
                    reads.fetch_add(1, Ordering::Relaxed);
                    let _ = peer.send(());
                    if let Err(mpsc::RecvTimeoutError::Disconnected) = me.recv_timeout(HOLD) {
                        break;
                    }
                    held = None;
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    held = Some(read());
                }
                drop(held);
            })
        };
        let readers = [reader(from_1, to_1, true), reader(from_0, to_0, false)];
        // The relay is running: the lock is read-held from here on.
        let deadline = Instant::now() + LIMIT;
        while reads.load(Ordering::Relaxed) < 4 {
            assert!(Instant::now() < deadline, "the readers never got going");
            std::thread::yield_now();
        }
        let started = Instant::now();
        let reads_before = reads.load(Ordering::Relaxed);
        let got = writer(&lock, LIMIT);
        let waited = started.elapsed();
        let overtaking = reads.load(Ordering::Relaxed) - reads_before;
        stop.store(true, Ordering::Relaxed);
        // A reader stuck in the lock fails the test rather than hanging it.
        let deadline = Instant::now() + LIMIT;
        for r in readers {
            while !r.is_finished() {
                assert!(
                    Instant::now() < deadline,
                    "a reader never came back from the lock"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            r.join().unwrap();
        }
        (got, waited, overtaking)
    }
}
