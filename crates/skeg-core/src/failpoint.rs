#![deny(unsafe_code)]

//! Typed commit-path failpoints.
//!
//! The committers turn a batch of appends into one write and one sync. A test
//! that wants to prove the *failure* half of that contract - that a flush
//! which could not write, or could not sync, says so instead of answering
//! `Ok(())` - needs to make exactly one of those two syscalls fail on demand.
//! Environmental injection (a read-only directory, `chmod 000`, a full disk)
//! cannot express it: both steps use the same descriptor, and the interesting
//! case is the one where the write lands and the sync does not.
//!
//! So: a registry, shaped like `skeg-server`'s `failpoint.rs`, with the same
//! three properties and one difference.
//!
//! - **Typed, not string-keyed.** The name is an enum variant, so a renamed
//!   site stops compiling instead of quietly never firing.
//! - **Absent from a normal build.** Without `cfg(any(test, feature =
//!   "failpoints"))` the arming state does not exist and [`hit`] is a `const
//!   false`, so the commit path carries no branch - and the variant name is
//!   still type-checked in every build.
//! - **`fired` is recorded and asserted.** An armed point that never fires
//!   makes its test pass for the wrong reason: the flush succeeds, the
//!   assertion about the aftermath holds trivially, and nothing says the
//!   window was entered.
//!
//! The difference is the key. `skeg-server` keys on the vindex name, a string
//! that nothing but convention keeps unique between two tests in one binary.
//! Here the key is the FILE the committer is about to write: its
//! `Arc<PlatformFile>` address, taken with [`file_key`]. Both the site and the
//! test hold the same `Arc`, so the key is unique by construction, needs no
//! plumbing through the committer, and cannot be accidentally shared by two
//! tests. It is meaningless as a name and never printed as one - it exists
//! only to answer "is this the file the test armed?".
//!
//! Keying by file is also what the sites need: a per-file committer owns one
//! file, and the shared committer's batch touches several, so "fail the write
//! of THIS file, but not that one" is exactly the aggregation case.

use skeg_platform::PlatformFile;

/// A step of a batch commit that a test can make fail.
///
/// Always compiled, feature or not, so [`hit`] type-checks the variant name in
/// every build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommitFailpoint {
    /// The `write_vectored_at` that puts a per-file committer's whole batch on
    /// disk. Nothing is acked yet, so this is a plain failure: every waiter in
    /// the batch is owed an error and the write offset must not advance.
    PerFileBatchWrite,
    /// The `sync_data`/`sync_durable` that makes a per-file committer's batch
    /// durable. The bytes ARE on disk; what failed is the proof that they
    /// survive. Waiters are owed an error all the same.
    PerFileBatchSync,
    /// One file's combined `write_at` inside the shared (device-global)
    /// committer. Only that file's waiters are affected - the other files in
    /// the same batch still commit, which is the case the flush result has to
    /// aggregate.
    SharedBatchWrite,
    /// The single device-wide sync that covers every file a shared-committer
    /// batch wrote.
    SharedBatchSync,
}

/// Points on the reclaim path, keyed by the source segment's FILE, like the
/// commit points and for the same reason: a segment id is unique within one
/// store and two tests in one binary both start at the low ids, so an id
/// would let one test's arming stop the other's reclaim. A store-wide
/// reclaim walks several segments in one call, and what a test needs is to
/// stop one of them from finishing while the ones before it finish for
/// real.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimFailpoint {
    /// The unlink of one source segment, after its relocations are durable:
    /// the step whose failure must leave the segment exactly as it was, on
    /// disk and in the inventory, so a later pass tries it again instead of
    /// reporting success over a file it never removed.
    SourceUnlink,
    /// The durability call on one destination segment, before the source is
    /// unlinked: the step whose failure must stop the unlink, because a
    /// source removed while its relocations are only in the page cache is a
    /// crash away from losing them.
    DestinationSync,
    /// The directory fsync that publishes a new segment's name, inside the
    /// rotation's blocking preparation: the step whose failure must leave the
    /// active segment exactly as it was, with nothing published.
    RotationSync,
    /// The directory fsync after a source segment is unlinked: the step whose
    /// failure must leave the segment in the inventory, so a later pass makes
    /// the removal durable instead of reporting an erasure a power loss can
    /// undo.
    SourceRemovalSync,
}

impl ReclaimFailpoint {
    /// This point's bit in the registry, which it shares with
    /// [`CommitFailpoint`]: one registry, disjoint bits.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            ReclaimFailpoint::SourceUnlink => 1 << 8,
            ReclaimFailpoint::DestinationSync => 1 << 9,
            ReclaimFailpoint::RotationSync => 1 << 10,
            ReclaimFailpoint::SourceRemovalSync => 1 << 11,
        }
    }
}

impl CommitFailpoint {
    /// This point's bit in the registry. Exhaustive on purpose: a new variant
    /// does not compile until it is given a bit.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            CommitFailpoint::PerFileBatchWrite => 1 << 0,
            CommitFailpoint::PerFileBatchSync => 1 << 1,
            CommitFailpoint::SharedBatchWrite => 1 << 2,
            CommitFailpoint::SharedBatchSync => 1 << 3,
        }
    }
}

/// The registry key for `file`: the address of the `PlatformFile` the
/// committer is about to write.
///
/// Stable for as long as the `Arc` lives, which is longer than any batch that
/// names it, and unique across live files by construction. Only ever compared,
/// never displayed.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn file_key(file: &PlatformFile) -> u64 {
    // The file's own id, not the handle's address: an address is reused as
    // soon as a handle is dropped, and a whole parallel suite then ran against
    // one test's armed point - "already armed for this file" on a file that
    // test had never seen.
    file.id()
}

/// Serialises the tests that assert on the process-wide flush-failure counter.
///
/// The counter is one atomic for the whole process, so two tests in the same
/// binary that both make a flush fail see each other's ticks. Every test that
/// makes a flush fail holds this first, whether or not it reads the counter -
/// a test that only injects a failure still moves the number a concurrent
/// test is measuring.
///
/// Async, because a test holds it across the awaits that drive the committer;
/// a `std::sync::Mutex` there is the deadlock `await_holding_lock` denies.
#[cfg(any(test, feature = "failpoints"))]
pub static FLUSH_FAILURE_COUNTER_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The durability model is a process-wide cache, so a test that switches it
/// changes the code path under every other test running beside it. Tests that
/// depend on `PerFile` take this for read - they all write the same value, so
/// they do not conflict with each other - and a test that switches the model
/// takes it for write.
///
/// Without it, `a_barrier_that_could_not_sync_reports_the_failure` fails in a
/// parallel run with "the sync failpoint never fired": its per-file commit
/// path was never taken, because a concurrent test had moved the model.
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

    /// Bits with at least one file armed anywhere in the process.
    ///
    /// One relaxed load on a disarmed point; the mutex below is touched only
    /// once a test has armed that exact point.
    static ANY: AtomicU64 = AtomicU64::new(0);
    static ENTRIES: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

    fn with<R>(f: impl FnOnce(&mut Vec<Entry>) -> R) -> R {
        // A poisoned lock here means a test panicked mid-assertion; the state
        // is a few booleans and recovering it is strictly better than turning
        // every later test in the binary into a panic about the first one.
        let mut g = ENTRIES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut g)
    }

    fn refresh_any(entries: &[Entry]) {
        let mask = entries.iter().filter(|e| e.armed).fold(0, |m, e| m | e.bit);
        ANY.store(mask, Ordering::Relaxed);
    }

    /// Make `fp` fail for the file `key` names, until it is disarmed. Clears
    /// its fired flag, so [`fired_at`] answers about this arming.
    ///
    /// # Panics
    ///
    /// If `fp` is ALREADY armed for `key`. Two live `Arc<PlatformFile>`s never
    /// share an address, so this can only mean the same test armed twice
    /// without disarming - and then "did it fire?" is a question about which
    /// arming.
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

    /// [`arm_at`] for a reclaim point, keyed by segment id.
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

    /// Stop the reclaim point `fp` failing for `key`. A test disarms before
    /// it asserts: the key is an `Arc` address, which the allocator is free
    /// to hand to another file once this one is dropped, and an arming left
    /// behind would then stop an unrelated reclaim.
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
///
/// Parking the preparation is the only way to ask what the store can do WHILE
/// a segment is being made: a timing threshold answers the same question with
/// a number that belongs to one machine.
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

/// Gates a test can close in front of the file write of one store's
/// snapshot, after its entries are captured: the only way to put a
/// compaction between the two without a timing guess. Keyed by the store's
/// directory and the point, so a test closing one stops no other.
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
        let mut g = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        with(|s| s.entered.get(&(dir.to_path_buf(), point)).copied().unwrap_or(0))
    }

    /// Called by the snapshot write, on a blocking thread.
    pub(crate) fn pass(dir: &Path, point: Point) {
        let key = (dir.to_path_buf(), point);
        let mut g = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *g.get_or_insert_with(State::default).entered.entry(key.clone()).or_insert(0) += 1;
        while g.as_ref().is_some_and(|s| s.closed.contains(&key)) {
            g = OPENED.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner);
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

/// Stop here while a test holds the gate.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn wait_at_rotation_prep() {
    rotation_gate::pass();
}

#[cfg(any(test, feature = "failpoints"))]
pub use state::{arm_at, arm_reclaim_at, disarm_at, disarm_reclaim_at, fired_at, fired_reclaim_at};

/// Is the reclaim point `fp` armed for the segment `key` names?
///
/// A value, not a `return`, for the same reason [`hit`] is: the site has a
/// receipt to leave consistent, so the hit becomes the error the real
/// syscall would have produced.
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

/// Is `fp` armed for the file `key` names?
///
/// A value, not a `return`: every commit site has waiters to ack and an offset
/// to leave alone, so the hit has to be turned into the same `io::Error` the
/// real syscall would have produced, not jumped over.
///
/// The enabled form. Records the hit.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
#[inline]
pub fn hit(fp: CommitFailpoint, key: u64) -> bool {
    state::armed_at(fp, key)
}

/// The disabled form: still names the variant, so a renamed point fails to
/// compile instead of quietly never firing, and folds to `false` at the call
/// site so the commit path carries no branch.
#[cfg(not(any(test, feature = "failpoints")))]
#[must_use]
#[inline(always)]
pub fn hit(fp: CommitFailpoint, key: u64) -> bool {
    let _ = (fp, key);
    false
}

/// The key of the file a disabled build would have looked up.
///
/// Present so the call sites read the same either way; the value is never
/// used, because [`hit`] ignores it.
#[cfg(not(any(test, feature = "failpoints")))]
#[must_use]
#[inline(always)]
pub fn file_key(file: &PlatformFile) -> u64 {
    let _ = file;
    0
}

/// The `io::Error` a fired commit failpoint stands in for.
///
/// One shape for every point, and deliberately `ErrorKind::Other`: a caller
/// that special-cases `StorageFull` to surface ENOSPC to its own user must not
/// be reachable from an armed failpoint, or a test could pass down a branch no
/// injected failure is allowed to take.
#[must_use]
pub(crate) fn injected(what: &'static str) -> std::io::Error {
    std::io::Error::other(format!("commit failpoint: {what}"))
}

/// Test probe: the store directories whose open reached their data - the
/// first read of the segments. A check that must precede any data access is
/// proven by this staying empty for its directory, which an error message
/// alone cannot prove: an open could read, discard what it found and report
/// the check's error anyway.
#[cfg(any(test, feature = "failpoints"))]
static DATA_REACHED: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());

/// Record that an open of `dir` is about to read its data.
#[inline]
pub fn note_data_reached(dir: &std::path::Path) {
    #[cfg(any(test, feature = "failpoints"))]
    DATA_REACHED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(dir.to_path_buf());
    #[cfg(not(any(test, feature = "failpoints")))]
    let _ = dir;
}

/// How many opens of `dir` have reached its data (see [`note_data_reached`]).
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn data_reached(dir: &std::path::Path) -> usize {
    DATA_REACHED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .filter(|d| *d == dir)
        .count()
}
