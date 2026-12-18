// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]

//! Typed commit-path failpoints.
//!
//! A committer turns a batch of appends into one write and one sync. To
//! prove that a flush which could not write, or could not sync, says so, a
//! test must fail exactly one of the two syscalls. Environment tricks
//! (read-only directory, `chmod 000`, full disk) cannot: both steps use the
//! same descriptor, and the interesting case is write lands, sync fails.
//!
//! Hence a registry like `skeg-server`'s `failpoint.rs`, with the same three
//! properties and one difference.
//!
//! - **Typed.** The name is an enum variant: a renamed site stops compiling
//!   instead of never firing.
//! - **Absent from a normal build.** Without `cfg(any(test, feature =
//!   "failpoints"))` there is no arming state and [`hit`] folds to `false`:
//!   no branch on the commit path, variant name still type-checked.
//! - **`fired` is recorded and asserted.** An armed point that never fires
//!   lets its test pass for the wrong reason.
//!
//! The difference is the key. `skeg-server` keys on the vindex name, unique
//! between tests only by convention. Here the key is the FILE the committer
//! is about to write: its `PlatformFile` id ([`file_key`]). Site and test
//! hold the same file, so the key is unique by construction and needs no
//! plumbing through the committer. Never printed.
//!
//! Keying by file also fits the sites: a per-file committer owns one file
//! and the shared committer's batch touches several, so "fail THIS file's
//! write, not that one's" is the aggregation case.

use skeg_platform::PlatformFile;

/// A batch-commit step a test can make fail. Always compiled, so [`hit`]
/// type-checks the variant in every build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommitFailpoint {
    /// The `write_vectored_at` that puts a per-file committer's batch on
    /// disk. Nothing is acked yet: every waiter is owed an error and the
    /// write offset must not advance.
    PerFileBatchWrite,
    /// The `sync_data`/`sync_durable` that makes a per-file batch durable.
    /// The bytes ARE on disk, unproven to survive. Waiters are still owed an
    /// error.
    PerFileBatchSync,
    /// One file's combined `write_at` inside the shared (device-global)
    /// committer. Only that file's waiters are affected; the batch's other
    /// files still commit, which the flush result must aggregate.
    SharedBatchWrite,
    /// The single device-wide sync that covers every file a shared-committer
    /// batch wrote.
    SharedBatchSync,
}

/// Reclaim-path points, keyed by the source segment's FILE like the commit
/// points: segment ids are unique only within a store, and two tests both
/// start at the low ids. A store-wide reclaim walks several segments in one
/// call; a test needs to stop one while the earlier ones finish for real.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimFailpoint {
    /// The unlink of one source segment, after its relocations are durable.
    /// On failure the segment must stay as it was, on disk and in the
    /// inventory, so a later pass retries it.
    SourceUnlink,
    /// The durability call on one destination segment, before the source is
    /// unlinked. On failure the unlink must not happen: relocations only in
    /// the page cache are a crash away from lost.
    DestinationSync,
    /// The directory fsync publishing a new segment's name, in the
    /// rotation's blocking preparation. On failure the active segment stays
    /// as it was, nothing published.
    RotationSync,
    /// The directory fsync after a source segment is unlinked. On failure
    /// the segment stays in the inventory, so a later pass makes the removal
    /// durable instead of reporting an erasure a power loss can undo.
    SourceRemovalSync,
}

impl ReclaimFailpoint {
    /// This point's bit in the registry, which it shares with
    /// [`CommitFailpoint`]: one registry, disjoint bits.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            Self::SourceUnlink => 1 << 8,
            Self::DestinationSync => 1 << 9,
            Self::RotationSync => 1 << 10,
            Self::SourceRemovalSync => 1 << 11,
        }
    }
}

impl CommitFailpoint {
    /// This point's bit in the registry. Exhaustive on purpose: a new variant
    /// does not compile until it is given a bit.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            Self::PerFileBatchWrite => 1 << 0,
            Self::PerFileBatchSync => 1 << 1,
            Self::SharedBatchWrite => 1 << 2,
            Self::SharedBatchSync => 1 << 3,
        }
    }
}

/// Registry key for `file`: its `PlatformFile` id. Process-unique per
/// opening, shared by its cloned handles. Compared, never displayed.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn file_key(file: &PlatformFile) -> u64 {
    // The file's id, not the handle's address: an address is reused once a
    // handle drops.
    file.id()
}

/// Serialises tests that assert on the process-wide flush-failure counter.
///
/// One atomic for the process: two tests that each fail a flush see each
/// other's ticks. Every test that fails a flush holds this, whether or not
/// it reads the counter.
///
/// Async: tests hold it across the awaits driving the committer, where a
/// `std::sync::Mutex` is the deadlock `await_holding_lock` denies.
#[cfg(any(test, feature = "failpoints"))]
pub static FLUSH_FAILURE_COUNTER_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The durability model is a process-wide cache: a test that switches it
/// changes the code path of every test beside it. Tests depending on
/// `PerFile` take this for read; a test that switches the model takes it for
/// write. Without it a concurrent switch moves a test off its per-file
/// commit path and its failpoint never fires.
#[cfg(any(test, feature = "failpoints"))]
pub static DURABILITY_MODEL_LOCK: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

#[cfg(any(test, feature = "failpoints"))]
mod state {
    use super::CommitFailpoint;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// One armed (point, file) pair.
    struct Entry {
        bit: u64,
        key: u64,
        armed: bool,
        fired: bool,
    }

    /// Bits with at least one file armed in the process. A disarmed point
    /// costs one relaxed load; the mutex is touched only once that point is
    /// armed.
    static ANY: AtomicU64 = AtomicU64::new(0);
    static ENTRIES: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

    fn with<R>(f: impl FnOnce(&mut Vec<Entry>) -> R) -> R {
        // Poisoned means a test panicked mid-assertion. The state is a few
        // booleans: recover it rather than fail every later test.
        let mut g = ENTRIES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut g)
    }

    fn refresh_any(entries: &[Entry]) {
        let mask = entries.iter().filter(|e| e.armed).fold(0, |m, e| m | e.bit);
        ANY.store(mask, Ordering::Relaxed);
    }

    /// Make `fp` fail for the file `key` names until disarmed. Clears its
    /// fired flag, so [`fired_at`] answers about this arming.
    ///
    /// # Panics
    /// `fp` is ALREADY armed for `key`: file ids are unique, so the same
    /// test armed twice without disarming, and "did it fire?" would be
    /// ambiguous.
    pub fn arm_at(fp: CommitFailpoint, key: u64) {
        with(|entries| {
            match entries
                .iter_mut()
                .find(|e| e.bit == fp.bit() && e.key == key)
            {
                Some(e) => {
                    assert!(!e.armed, "{fp:?} is already armed for this file");
                    e.armed = true;
                    e.fired = false;
                }
                None => entries.push(Entry {
                    bit: fp.bit(),
                    key,
                    armed: true,
                    fired: false,
                }),
            }
            refresh_any(entries);
        });
    }

    /// Stop `fp` failing for `key`. The fired flag is left alone: a test
    /// disarms before it asserts.
    pub fn disarm_at(fp: CommitFailpoint, key: u64) {
        with(|entries| {
            if let Some(e) = entries
                .iter_mut()
                .find(|e| e.bit == fp.bit() && e.key == key)
            {
                e.armed = false;
            }
            refresh_any(entries);
        });
    }

    /// Is `fp` armed for `key`? Records the hit.
    pub fn armed_at(fp: CommitFailpoint, key: u64) -> bool {
        if ANY.load(Ordering::Relaxed) & fp.bit() == 0 {
            return false;
        }
        with(|entries| {
            match entries
                .iter_mut()
                .find(|e| e.bit == fp.bit() && e.key == key && e.armed)
            {
                Some(e) => {
                    e.fired = true;
                    true
                }
                None => false,
            }
        })
    }

    /// Did `fp` fire for `key` since it was armed? Assert it: an armed point
    /// that never fired means the test proved nothing.
    pub fn fired_at(fp: CommitFailpoint, key: u64) -> bool {
        with(|entries| {
            entries
                .iter()
                .any(|e| e.bit == fp.bit() && e.key == key && e.fired)
        })
    }

    /// [`arm_at`] for a reclaim point, keyed by the segment's file.
    pub fn arm_reclaim_at(fp: super::ReclaimFailpoint, key: u64) {
        with(|entries| {
            match entries
                .iter_mut()
                .find(|e| e.bit == fp.bit() && e.key == key)
            {
                Some(e) => {
                    assert!(!e.armed, "{fp:?} is already armed for this segment");
                    e.armed = true;
                    e.fired = false;
                }
                None => entries.push(Entry {
                    bit: fp.bit(),
                    key,
                    armed: true,
                    fired: false,
                }),
            }
            refresh_any(entries);
        });
    }

    /// Is the reclaim point `fp` armed for segment `key`? Records the hit.
    pub fn reclaim_armed_at(fp: super::ReclaimFailpoint, key: u64) -> bool {
        if ANY.load(Ordering::Relaxed) & fp.bit() == 0 {
            return false;
        }
        with(|entries| {
            match entries
                .iter_mut()
                .find(|e| e.bit == fp.bit() && e.key == key && e.armed)
            {
                Some(e) => {
                    e.fired = true;
                    true
                }
                None => false,
            }
        })
    }

    /// Stop the reclaim point `fp` failing for `key`. Tests disarm before
    /// they assert, so an arming never outlives its test.
    pub fn disarm_reclaim_at(fp: super::ReclaimFailpoint, key: u64) {
        with(|entries| {
            if let Some(e) = entries
                .iter_mut()
                .find(|e| e.bit == fp.bit() && e.key == key)
            {
                e.armed = false;
            }
            refresh_any(entries);
        });
    }

    /// Did the reclaim point `fp` fire for segment `key`?
    pub fn fired_reclaim_at(fp: super::ReclaimFailpoint, key: u64) -> bool {
        with(|entries| {
            entries
                .iter()
                .any(|e| e.bit == fp.bit() && e.key == key && e.fired)
        })
    }
}

/// A gate a test can close in front of a rotation's blocking preparation.
/// Parking it is the only way to ask what the store can do WHILE a segment
/// is being made without a machine-specific timing threshold.
#[cfg(any(test, feature = "failpoints"))]
pub mod rotation_gate {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    static GATE: Mutex<()> = Mutex::new(());
    static ENTERED: AtomicU64 = AtomicU64::new(0);

    /// Close the gate. The preparation stops at it until this is dropped.
    pub fn close() -> std::sync::MutexGuard<'static, ()> {
        GATE.lock().expect("the rotation gate is not poisoned")
    }

    /// How many preparations have reached the gate so far.
    #[must_use]
    pub fn entered() -> u64 {
        ENTERED.load(Ordering::Acquire)
    }

    /// Called by the preparation itself, on its blocking thread.
    pub(crate) fn pass() {
        ENTERED.fetch_add(1, Ordering::AcqRel);
        drop(GATE.lock().expect("the rotation gate is not poisoned"));
    }
}

/// A gate a test closes in front of the shared committer's detach of a file:
/// the file's state stays as long as the test likes, whatever the store that
/// attached it has done since. Counts the detaches that reached it and those
/// that went past.
#[cfg(any(test, feature = "failpoints"))]
pub mod detach_gate {
    use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

    static GATE: Mutex<()> = Mutex::new(());
    /// (entered, done)
    static COUNTS: Mutex<(u64, u64)> = Mutex::new((0, 0));
    static MOVED: Condvar = Condvar::new();

    /// Close the gate. A detach stops at it until this is dropped.
    pub fn close() -> MutexGuard<'static, ()> {
        GATE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The detaches that reached the gate, and those done, so far.
    #[must_use]
    pub fn counts() -> (u64, u64) {
        *COUNTS.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Block until `until(entered, done)` holds.
    pub fn wait(until: impl Fn(u64, u64) -> bool) -> (u64, u64) {
        let mut c = COUNTS.lock().unwrap_or_else(PoisonError::into_inner);
        while !until(c.0, c.1) {
            c = MOVED.wait(c).unwrap_or_else(PoisonError::into_inner);
        }
        *c
    }

    /// Use every lock of the gate once. On some platforms (macOS) a lock
    /// allocates on its first use, and a detach that first reaches the gate
    /// while a test measures the heap would put that on what it measures.
    pub fn prime() {
        // `try_lock`: the caller may hold the gate closed.
        drop(GATE.try_lock());
        let _ = counts();
        let _ = table();
        MOVED.notify_all();
    }

    fn moved(f: impl FnOnce(&mut (u64, u64))) {
        f(&mut COUNTS.lock().unwrap_or_else(PoisonError::into_inner));
        MOVED.notify_all();
    }

    /// Called by the committer before it detaches a file.
    pub(crate) fn enter() {
        moved(|c| c.0 += 1);
        drop(GATE.lock().unwrap_or_else(PoisonError::into_inner));
    }

    /// The files the committer's table held after the last detach, and the
    /// files it had room for.
    static TABLE: Mutex<(usize, usize)> = Mutex::new((0, 0));

    /// The table as the last detach left it: (files, room).
    #[must_use]
    pub fn table() -> (usize, usize) {
        *TABLE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Called by the committer once it has, with its table's files and room.
    pub(crate) fn done(files: usize, room: usize) {
        *TABLE.lock().unwrap_or_else(PoisonError::into_inner) = (files, room);
        moved(|c| c.1 += 1);
    }
}

/// Before the shared committer detaches a file.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn at_detach() {
    detach_gate::enter();
}

#[cfg(not(any(test, feature = "failpoints")))]
pub(crate) fn at_detach() {}

/// After the shared committer has handled a detach: its table's files and
/// the room it keeps.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn detached(files: usize, room: usize) {
    detach_gate::done(files, room);
}

#[cfg(not(any(test, feature = "failpoints")))]
pub(crate) fn detached(_files: usize, _room: usize) {}

/// The shared committer's batch buffer, in entries: its capacity after each
/// turn of the committer's loop. The buffer is reused, never shrunk, so its
/// capacity is what the process keeps for it from then on.
#[cfg(any(test, feature = "failpoints"))]
pub mod batch_buffer {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LAST: AtomicUsize = AtomicUsize::new(0);
    static MOST: AtomicUsize = AtomicUsize::new(0);

    /// The capacity the last turn left, of any committer in the process.
    #[must_use]
    pub fn last() -> usize {
        LAST.load(Ordering::Acquire)
    }

    /// The largest capacity any turn has left in this process.
    #[must_use]
    pub fn most() -> usize {
        MOST.load(Ordering::Acquire)
    }

    /// The entries a batch holds at most: it is flushed when it reaches them.
    #[must_use]
    pub fn bound() -> usize {
        crate::commit_trigger::MAX_BATCH_ENTRIES
    }

    pub(crate) fn flushed(capacity: usize) {
        LAST.store(capacity, Ordering::Release);
        MOST.fetch_max(capacity, Ordering::AcqRel);
    }

    /// The process-wide committer's batch buffer brought to [`bound`] and
    /// drained: appends of a file in `dir`, concurrent, until a turn leaves
    /// that capacity, then a flush. The returned guard keeps the file
    /// attached, so its detach does not land inside the caller's measure.
    ///
    /// It reads [`most`], which any committer of the process moves: it says
    /// which instance was warmed only in a process where the global one is
    /// the only committer, as in a test's child process of its own.
    ///
    /// # Errors
    /// The file cannot be made, an append or the flush fails, or 20 rounds
    /// do not reach the bound.
    pub async fn fill_to_bound(dir: &std::path::Path) -> std::io::Result<Box<dyn Send>> {
        let file = std::sync::Arc::new(skeg_platform::PlatformFile::create(
            &dir.join("batch-warm.bin"),
        )?);
        let entry = crate::shared_committer::SharedCommitter::global()
            .attach_held(file, 0, None, None)
            .await;
        for _ in 0..20 {
            if most() >= bound() {
                break;
            }
            let appends = (0..2 * bound())
                .map(|_| entry.append(vec![0; 16], crate::Durability::Relaxed, None));
            for r in futures_util::future::join_all(appends).await {
                r?;
            }
        }
        entry.flush().await?;
        if most() < bound() {
            return Err(std::io::Error::other(format!(
                "the batch buffer reached {} of {} entries",
                most(),
                bound()
            )));
        }
        Ok(Box::new(entry))
    }
}

#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn batch_flushed(capacity: usize) {
    batch_buffer::flushed(capacity);
}

#[cfg(not(any(test, feature = "failpoints")))]
pub(crate) fn batch_flushed(_capacity: usize) {}

/// Gates a test can close in front of one store's snapshot file write, after
/// its entries are captured: puts a compaction between the two with no
/// timing guess. Keyed by store directory and point.
#[cfg(any(test, feature = "failpoints"))]
pub mod snapshot_gate {
    use std::collections::{HashMap, HashSet};
    use std::path::{Path, PathBuf};
    use std::sync::{Condvar, Mutex};

    /// Where the write stops.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Point {
        /// Captured and durable, before the snapshot lock.
        BeforeLock,
        /// Holding the snapshot lock, checked, before the file is written.
        Holding,
    }

    type Key = (PathBuf, Point);

    #[derive(Default)]
    struct State {
        closed: HashSet<Key>,
        entered: HashMap<Key, u64>,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);
    static OPENED: Condvar = Condvar::new();

    fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
        let mut g = STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(g.get_or_insert_with(State::default))
    }

    /// Closed until the returned guard is dropped.
    pub struct Closed(Key);

    impl Drop for Closed {
        fn drop(&mut self) {
            with(|s| s.closed.remove(&self.0));
            OPENED.notify_all();
        }
    }

    /// Close the gate at `point` for the store in `dir`.
    #[must_use]
    pub fn close(dir: &Path, point: Point) -> Closed {
        let key = (dir.to_path_buf(), point);
        with(|s| s.closed.insert(key.clone()));
        Closed(key)
    }

    /// How many snapshot writes of the store in `dir` have reached `point`.
    #[must_use]
    pub fn entered(dir: &Path, point: Point) -> u64 {
        with(|s| {
            s.entered
                .get(&(dir.to_path_buf(), point))
                .copied()
                .unwrap_or(0)
        })
    }

    /// Called by the snapshot write, on a blocking thread.
    pub(crate) fn pass(dir: &Path, point: Point) {
        let key = (dir.to_path_buf(), point);
        let mut g = STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *g.get_or_insert_with(State::default)
            .entered
            .entry(key.clone())
            .or_insert(0) += 1;
        while g.as_ref().is_some_and(|s| s.closed.contains(&key)) {
            g = OPENED
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// The snapshot gates are open unless a test closed one.
#[cfg(not(any(test, feature = "failpoints")))]
pub(crate) async fn wait_before_snapshot_write(_dir: &std::path::Path, _holding: bool) {}

/// Stop here while a test holds this store's snapshot gate at this point.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) async fn wait_before_snapshot_write(dir: &std::path::Path, holding: bool) {
    let point = if holding {
        snapshot_gate::Point::Holding
    } else {
        snapshot_gate::Point::BeforeLock
    };
    let dir = dir.to_path_buf();
    let _ = tokio::task::spawn_blocking(move || snapshot_gate::pass(&dir, point)).await;
}

/// The rotation gate is open unless a test closed it.
#[cfg(not(any(test, feature = "failpoints")))]
pub(crate) fn wait_at_rotation_prep() {}

/// A segment cap a test sets for the stores opened after it, 0 for none:
/// a few records then rotate. Process-wide, for a test alone in its process.
#[cfg(any(test, feature = "failpoints"))]
pub static SEGMENT_CAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `max_seg_size`, or the test's cap when one is set.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn segment_cap(max_seg_size: u64) -> u64 {
    match SEGMENT_CAP.load(std::sync::atomic::Ordering::Acquire) {
        0 => max_seg_size,
        cap => cap,
    }
}

#[cfg(not(any(test, feature = "failpoints")))]
pub(crate) fn segment_cap(max_seg_size: u64) -> u64 {
    max_seg_size
}

/// Stop here while a test holds the gate.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn wait_at_rotation_prep() {
    rotation_gate::pass();
}

#[cfg(any(test, feature = "failpoints"))]
pub use state::{arm_at, arm_reclaim_at, disarm_at, disarm_reclaim_at, fired_at, fired_reclaim_at};

/// Is the reclaim point `fp` armed for the segment `key` names?
///
/// A value, not a `return`, as with [`hit`]: the site has a receipt to keep
/// consistent, so the hit becomes the error the syscall would have returned.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn reclaim_hit(fp: ReclaimFailpoint, key: u64) -> bool {
    state::reclaim_armed_at(fp, key)
}

/// The production expansion: no state, no branch, and the variant is still
/// type-checked.
#[cfg(not(any(test, feature = "failpoints")))]
#[must_use]
pub const fn reclaim_hit(fp: ReclaimFailpoint, key: u64) -> bool {
    let _ = (fp, key);
    false
}

/// Is `fp` armed for the file `key` names? Records the hit.
///
/// A value, not a `return`: a commit site has waiters to ack and an offset
/// to leave alone, so the hit becomes the `io::Error` the syscall would have
/// returned.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
#[inline]
pub fn hit(fp: CommitFailpoint, key: u64) -> bool {
    state::armed_at(fp, key)
}

/// Disabled form: still names the variant (a renamed point fails to compile)
/// and folds to `false`, so the commit path carries no branch.
#[cfg(not(any(test, feature = "failpoints")))]
#[must_use]
#[inline(always)]
pub fn hit(fp: CommitFailpoint, key: u64) -> bool {
    let _ = (fp, key);
    false
}

/// Disabled form, so call sites read the same either way. The value is
/// unused: [`hit`] ignores it.
#[cfg(not(any(test, feature = "failpoints")))]
#[must_use]
#[inline(always)]
pub fn file_key(file: &PlatformFile) -> u64 {
    let _ = file;
    0
}

/// The `io::Error` a fired commit failpoint stands in for.
///
/// Always `ErrorKind::Other`: a caller's `StorageFull` (ENOSPC) branch must
/// not be reachable from an armed failpoint.
#[must_use]
pub(crate) fn injected(what: &'static str) -> std::io::Error {
    std::io::Error::other(format!("commit failpoint: {what}"))
}

/// An explicitly observed open reaching its data. Unobserved opens must
/// allocate and retain nothing for the probe: memory-accounting tests run
/// with failpoints enabled too.
#[cfg(any(test, feature = "failpoints"))]
static DATA_REACHED: std::sync::Mutex<Vec<(usize, std::path::PathBuf, usize)>> =
    std::sync::Mutex::new(Vec::new());
#[cfg(any(test, feature = "failpoints"))]
static DATA_WATCH_IDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A scoped observation, registered by the test before it opens the store.
/// Dropping it removes its path and count from the registry.
#[cfg(any(test, feature = "failpoints"))]
pub struct DataReachedWatch(usize);

#[cfg(any(test, feature = "failpoints"))]
impl Drop for DataReachedWatch {
    fn drop(&mut self) {
        DATA_REACHED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|(id, _, _)| *id != self.0);
    }
}

/// Observe future opens of `dir` until the returned guard is dropped.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn watch_data_reached(dir: &std::path::Path) -> DataReachedWatch {
    let id = DATA_WATCH_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DATA_REACHED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((id, dir.to_path_buf(), 0));
    DataReachedWatch(id)
}

/// Record an open only for observations explicitly registered beforehand.
#[inline]
pub fn note_data_reached(dir: &std::path::Path) {
    #[cfg(any(test, feature = "failpoints"))]
    for (_, path, reached) in DATA_REACHED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter_mut()
    {
        if path == dir {
            *reached = reached.saturating_add(1);
        }
    }
    #[cfg(not(any(test, feature = "failpoints")))]
    let _ = dir;
}

/// Opens seen by the first active observation of `dir`, or zero when there
/// is none. Register with [`watch_data_reached`] before opening the store.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn data_reached(dir: &std::path::Path) -> usize {
    DATA_REACHED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(_, path, _)| path == dir)
        .map_or(0, |(_, _, n)| *n)
}
