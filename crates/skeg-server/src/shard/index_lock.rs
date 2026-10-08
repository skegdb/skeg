//! The lock of one resident index, with the numbers the shard must know
//! about the index without taking that lock, and the way the shard's
//! runtime takes that lock without ever blocking on it.
//!
//! Its own module so that `inner` is reachable from nowhere else: the
//! mirror is rewritten by the write guard's `Drop`, and the claim that a
//! mutation site cannot bypass it holds only if no sibling module can
//! reach the `RwLock` directly .

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::RwLock;
use tokio::sync::Notify;

use super::{VectorBackend, Vindex, now_ms};

/// A backstop on an asynchronous acquisition's wait, not its mechanism.
/// Every release of this lock notifies, and a waiter registers for the
/// notification BEFORE it tries, so no release can fall between the two and
/// leave it asleep. The timeout only bounds the impossible: long enough
/// that a contended index does not turn into a stream of timers, short
/// enough that a missed wakeup would cost a second rather than a hang.
const ACQUIRE_BACKSTOP: Duration = Duration::from_secs(1);

/// The lock of one resident index, and what the shard must know about the
/// index WITHOUT taking it: its resident RAM and live rows (a mirror of the
/// backend's own numbers), its last access, and whether it can be evicted.
///
/// The mirror is written by the write guard's `Drop`, before the lock is
/// released. The backend is reachable only through this lock and every
/// mutation of it - an insert, a delete, a search's prepare, a flush, a
/// consolidate, the swap at the end of a maintenance job - holds a write
/// guard, so the mirror follows every mutation by construction: a new
/// mutation site cannot forget it. Its granularity is one hold of the
/// guard: while a guard is held (a search walk, for its whole duration)
/// the mirror is the value at the previous release: bounded by one
/// operation, never older, and never absent.
///
/// The two numbers are published together, under a sequence counter, and
/// read together: a reader never sees the bytes of one release with the
/// rows of another (two independent stores).
///
/// On the shard's runtime the lock is taken with [`read_async`] and
/// [`write_async`], which try and then wait to be told of a release; the
/// blocking `read` and `write` are for threads that are nobody's runtime
/// (the search pool, a blocking task). A search walk holds the write lock
/// for its whole duration on a pool thread; a blocking acquisition on the
/// runtime behind it would park every request on the shard.
///
/// [`read_async`]: IndexLock::read_async
/// [`write_async`]: IndexLock::write_async
pub(super) struct IndexLock {
    inner: RwLock<Vindex>,
    /// The scoped index name: the key of the failpoint in the publish, and
    /// what a log line names.
    name: String,
    /// The mirror, published into a ring of cells: `published` counts the
    /// publishes and names the live cell (`published % CELLS`), and each
    /// cell carries the count it was filled for. A reader takes the live
    /// cell and checks that count before and after: equal means the pair
    /// is one release's, and the cell was not refilled underneath it.
    ///
    /// A reader therefore never waits for a publisher and never spins for
    /// one: the live cell is always complete, whatever a publisher in
    /// flight is doing, and this runs on the shard's runtime where waiting
    /// for another thread is not allowed. It reads twice only if CELLS
    /// whole mutations of this index landed while it read four words,
    /// which is progress of the system and not a stall.
    mirror: [ResidentCell; CELLS],
    published: AtomicU64,
    /// `now_ms()` of the last access (lookup via `get_or_reopen`). Drives
    /// the tiering controller's LRU eviction ordering.
    last_access: AtomicU64,
    /// Posted by every release of this lock, for the asynchronous
    /// acquisitions waiting on it.
    released: Notify,
    /// How many times an asynchronous acquisition has gone round its loop
    /// without getting the lock. A waiter woken by the release it was
    /// waiting for goes round once; a waiter that polls goes round as many
    /// times as the wait is long. Read by a test, which is what keeps the
    /// wait from quietly becoming a poll.
    contended_rounds: AtomicU64,
    /// Disk-backed, so it can be evicted and reopened; a flat index lives
    /// in RAM only. Fixed for the life of the entry.
    pub(super) evictable: bool,
}

/// Cells in the mirror's ring. A cell is refilled only after this many
/// further publishes, so a reader of a cell notices a refill long before
/// the count could come back round to what it read.
const CELLS: usize = 4;

/// One cell of the mirror: a pair, and the publish it was filled for.
#[derive(Default)]
struct ResidentCell {
    /// The publish count this cell holds, or `u64::MAX` while it is being
    /// filled: a reader that sees that value knows the cell is mid-write
    /// and looks no further at it.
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
    fn store(&self, stamp: u64, snapshot: ResidentSnapshot) {
        self.stamp.store(FILLING, Ordering::Release);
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

    /// The pair this cell holds if it holds the one published as `want`
    /// and was not refilled while being read; `None` otherwise.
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
        // Still the same publish after reading both: nothing refilled the
        // cell underneath this read.
        (self.stamp.load(Ordering::Acquire) == want).then_some(snapshot)
    }
}

/// The mirror's two numbers, from one release of the write lock.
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
        // Read before the move: nobody else can see the lock yet.
        let mirror: [ResidentCell; CELLS] = Default::default();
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

    /// Publish the mirror from the backend's own numbers: fill the next
    /// cell of the ring, then name it by raising the publish count. Only
    /// ever called by the write guard's `Drop`, so publishes are serial.
    fn publish(&self, vindex: &Vindex) {
        let stamp = self.published.load(Ordering::Relaxed) + 1;
        self.mirror[stamp as usize % CELLS].store(stamp, vindex.memory_snapshot());
        // A test parks the publish here, between filling the cell and
        // naming it, to prove a reader takes the previous complete pair
        // rather than a half-written one, and takes it without waiting.
        crate::search_gate_blocking_at!(
            crate::failpoint::SearchFailpoint::PublishHoldsHalfTheMirror,
            &self.name
        );
        self.published.store(stamp, Ordering::Release);
    }

    /// The mirror as of the last completed publish: both numbers from the
    /// same release, never a mix, and never a wait. A reader that finds
    /// the cell it chose refilled under it takes the newer one instead:
    /// that costs another four words read, and needs `CELLS` whole
    /// mutations of this index to have landed meanwhile.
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

    /// The write guard, blocking: for a thread that is nobody's runtime.
    /// Its release publishes the mirror and wakes the asynchronous
    /// acquisitions.
    pub(super) fn write(&self) -> IndexWriteGuard<'_> {
        IndexWriteGuard {
            guard: Some(self.inner.write()),
            lock: self,
        }
    }

    /// Take the read lock without blocking the calling task's thread, run
    /// `f` under it, and release it: the guard never outlives the closure,
    /// so it cannot be held across an `.await` at all. The preferred form;
    /// [`read_async`](Self::read_async) is for a caller that must hold the
    /// guard across several statements, and the compiler cannot see into a
    /// wrapper to tell it apart from a bare `parking_lot` guard.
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

    /// The read guard, without ever blocking the calling task's thread:
    /// tried, and on failure waited for with the runtime free to run
    /// everything else on the shard meanwhile. The guard must still not be
    /// held across an `.await` (`clippy::await_holding_lock`, denied; it
    /// does not see through this wrapper, which is why
    /// [`with_read`](Self::with_read) exists).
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

    /// Try `attempt` until it succeeds, waiting to be told of a release in
    /// between. The waiter is REGISTERED before each attempt, so a release
    /// landing between the attempt and the wait wakes it instead of being
    /// missed; the backstop covers nothing that is meant to happen.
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

    /// Whether any operation holds the lock. A reader also keeps the entry in
    /// use and makes an eviction refuse it, even though it cannot change the
    /// mirrored values.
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

/// A write guard on an [`IndexLock`]: the index, mutably, and on release
/// the mirror published from what the mutation left, then the waiters
/// woken.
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

/// A read guard on an [`IndexLock`]: the index, and on release the waiters
/// woken. Every release of the lock notifies, whichever guard it was, or a
/// task waiting for the lock would sleep through the release it wanted.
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
        // Settle the memory promise and publish while the lock is still
        // held, release, then wake: a waiter woken before the release would
        // try, fail, and wait once more. `notify_waiters`, not `notify_one`: every waiter gets its
        // own try, and a reader waking does not preclude a writer.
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
