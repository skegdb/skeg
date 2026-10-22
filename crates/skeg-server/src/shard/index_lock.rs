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
use tokio::sync::Notify;

use super::{VectorBackend, Vindex, now_ms};

/// Backstop on an async acquisition's wait, not its mechanism. Every release
/// notifies and a waiter registers BEFORE it tries, so no release is missed.
/// Long enough that contention is not a stream of timers, short enough that
/// a missed wakeup costs a second, not a hang.
const ACQUIRE_BACKSTOP: Duration = Duration::from_secs(1);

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
    /// Posted by every release of this lock, for the asynchronous
    /// acquisitions waiting on it.
    released: Notify,
    /// Loop rounds of async acquisitions that did not get the lock. A waiter
    /// woken by its release goes round once; a poller goes round as long as
    /// it waits. A test reads it to keep the wait from becoming a poll.
    contended_rounds: AtomicU64,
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
            released: Notify::new(),
            contended_rounds: AtomicU64::new(0),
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
            guard: Some(self.inner.read()),
            lock: self,
        }
    }

    /// Blocking write guard, for a thread that is no runtime's. Its release
    /// publishes the mirror and wakes async acquisitions.
    pub(super) fn write(&self) -> IndexWriteGuard<'_> {
        IndexWriteGuard {
            guard: Some(self.inner.write()),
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

    /// Retry `attempt` until it succeeds, waiting for a release in between.
    async fn acquire<T>(&self, attempt: impl Fn() -> Option<T>) -> T {
        loop {
            let waiting = self.released.notified();
            tokio::pin!(waiting);
            // Registered here, before the attempt below: from this point
            // any release wakes this task.
            waiting.as_mut().enable();
            if let Some(guard) = attempt() {
                return guard;
            }
            self.contended_rounds.fetch_add(1, Ordering::Relaxed);
            let _ = tokio::time::timeout(ACQUIRE_BACKSTOP, waiting).await;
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
        self.lock.released.notify_waiters();
    }
}

impl Drop for IndexWriteGuard<'_> {
    fn drop(&mut self) {
        // Settle the memory promise and publish while still locked, release,
        // then wake: a waiter woken before the release would try, fail and
        // wait again. `notify_waiters`, not `notify_one`: every waiter gets a
        // try, and a reader waking does not preclude a writer.
        if let Some(mut guard) = self.guard.take() {
            guard.settle_memory();
            self.lock.publish(&guard);
            drop(guard);
        }
        self.lock.released.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::IndexLock;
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
}
