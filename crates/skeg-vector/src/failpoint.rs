// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Typed failpoints for the durability window of a segment build.
//!
//! Same shape and the same reasoning as `skeg-server`'s: an enum variant
//! rather than a string key, one `AtomicU64` bitmask, no external crate, and
//! nothing at all in a build without the feature. See that module for why.
//!
//! The points here are the ones environmental injection cannot reach: a fold
//! creates its own staging directory, so "this ONE file inside it fails to
//! write" has no filesystem expression.

/// A point in a durable write this crate performs that a test can make fail.
///
/// Always compiled, feature or not, so [`crate::fp!`] type-checks the variant name in
/// every build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WriteFailpoint {
    /// Writing a segment's `versions.bin` while a fold or flush builds it.
    VersionsSidecarWrite,
    /// Appending a record to the delta WAL.
    DeltaWalAppend,
    /// Appending a record to the delta WAL after half of it was written.
    DeltaWalAppendTorn,
    /// Truncating the delta WAL back to where a failed append began.
    DeltaWalRollback,
    /// Cutting an incomplete final record from the delta WAL at open.
    DeltaWalRepair,
    /// Syncing the delta WAL after that cut, before any append.
    DeltaWalRepairSync,
    /// Syncing the delta WAL after a failed append was truncated back.
    DeltaWalRollbackSync,
    /// Synchronising the delta WAL at a process shutdown barrier.
    DeltaWalSync,
    /// Syncing the IVF sidecar's temporary file, written but not yet renamed.
    IvfSidecarWrite,
    /// Syncing the base directory after the IVF sidecar's rename.
    IvfSidecarDirSync,
    /// Syncing the index directory after `CURRENT` was renamed to name a new
    /// base: the base is published, its durability is not yet certified.
    BaseCurrentDirSync,
    /// Replacing the delta WAL with its compacted copy: the copy is written
    /// and synced, the rename has not happened.
    WalReplaceBeforeRename,
    /// Retiring a run the served layer set no longer holds (unlinking its
    /// marker): a runs-merge whose rows all died, a merge's sources, a fold.
    DroppedRunRemove,
    /// Syncing a run directory after its `run.ok` marker was unlinked: the
    /// retirement happened and is not yet certified.
    RetireDirSync,
    /// Certifying a run's `run.ok`: the marker is written, its syncs have not
    /// run.
    RunMarkerSync,
    /// Reading an entry of the index directory while a reopen discovers its
    /// runs. A read, not a write: the one point here where the environment
    /// cannot make a single entry fail.
    ReopenRunEntry,
    /// Listing the index directory while a reopen discovers its runs.
    ReopenRunListing,
    /// Syncing the index directory after the WAL replacement's rename: the
    /// new WAL is in place, its rename is not yet certified.
    WalReplaceDirSync,
}

impl WriteFailpoint {
    /// This point's bit in the armed mask. Exhaustive on purpose: a new
    /// variant does not compile until it is given a bit.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            Self::VersionsSidecarWrite => 1 << 0,
            Self::DeltaWalAppend => 1 << 1,
            Self::DeltaWalSync => 1 << 2,
            Self::IvfSidecarWrite => 1 << 3,
            Self::IvfSidecarDirSync => 1 << 4,
            Self::BaseCurrentDirSync => 1 << 5,
            Self::WalReplaceBeforeRename => 1 << 6,
            Self::DroppedRunRemove => 1 << 7,
            Self::RetireDirSync => 1 << 8,
            Self::RunMarkerSync => 1 << 9,
            Self::ReopenRunEntry => 1 << 10,
            Self::ReopenRunListing => 1 << 11,
            Self::DeltaWalAppendTorn => 1 << 12,
            Self::DeltaWalRollback => 1 << 13,
            Self::DeltaWalRepair => 1 << 14,
            Self::DeltaWalRepairSync => 1 << 15,
            Self::DeltaWalRollbackSync => 1 << 16,
            Self::WalReplaceDirSync => 1 << 17,
        }
    }
}

#[cfg(any(test, feature = "failpoints"))]
mod armed_state {
    use super::WriteFailpoint;
    use std::cell::Cell;

    thread_local! {
        /// PER THREAD, not process-wide.
        ///
        /// The harness runs a crate's tests in parallel threads, so a global
        /// mask means a test that arms a point fails whichever unrelated test
        /// happens to be running beside it. That is how this was first
        /// written, and it took exactly one run to show: a fold in another
        /// test came back "failpoint: versions.bin write refused".
        ///
        /// The cost is a real constraint rather than a free win - the site has
        /// to fire on the thread that armed it. Every point here does: they
        /// all sit on the caller's own thread, not on a shard worker and not
        /// inside a rayon pool. `fired` is what turns that from a note into
        /// something a test can check.
        static ARMED: Cell<u64> = const { Cell::new(0) };
        /// Points that have actually FIRED since they were armed.
        ///
        /// An armed point that never fires makes its test pass for the wrong
        /// reason: the operation succeeds, the assertion about the aftermath
        /// holds trivially, and nothing says the window was never entered. A
        /// site moved onto another thread, or behind a branch that no longer
        /// runs, fails silently that way.
        static FIRED: Cell<u64> = const { Cell::new(0) };
        /// Points whose step completed, armed or not: what shows that a
        /// barrier ran, which its success alone cannot.
        static PASSED: Cell<u64> = const { Cell::new(0) };
    }

    /// Record that the step at `fp` completed.
    pub fn pass(fp: WriteFailpoint) {
        PASSED.with(|p| p.set(p.get() | fp.bit()));
    }

    /// Did the step at `fp` complete since the last call? Clears the record.
    #[must_use]
    pub fn take_passed(fp: WriteFailpoint) -> bool {
        PASSED.with(|p| {
            let hit = p.get() & fp.bit() != 0;
            p.set(p.get() & !fp.bit());
            hit
        })
    }

    /// Make `fp` fail on THIS THREAD until it is disarmed. Clears its fired
    /// flag, so [`fired`] answers about this arming and not an earlier one.
    pub fn arm(fp: WriteFailpoint) {
        ARMED.with(|a| a.set(a.get() | fp.bit()));
        FIRED.with(|f| f.set(f.get() & !fp.bit()));
    }

    /// Stop `fp` failing. The fired flag is left alone: a test disarms before
    /// it asserts.
    pub fn disarm(fp: WriteFailpoint) {
        ARMED.with(|a| a.set(a.get() & !fp.bit()));
    }

    /// Disarm every point. Cheap insurance at the end of a test, and it too
    /// leaves the fired flags for the assertions that follow.
    pub fn disarm_all() {
        ARMED.with(|a| a.set(0));
    }

    /// Is `fp` armed? Called by [`crate::fp`], not usually by hand. Records
    /// the hit.
    #[must_use]
    pub fn armed(fp: WriteFailpoint) -> bool {
        let hit = ARMED.with(Cell::get) & fp.bit() != 0;
        if hit {
            FIRED.with(|f| f.set(f.get() | fp.bit()));
        }
        hit
    }

    /// Did `fp` fire since it was armed? Assert it: an armed point that never
    /// fired means the test proved nothing.
    #[must_use]
    pub fn fired(fp: WriteFailpoint) -> bool {
        FIRED.with(Cell::get) & fp.bit() != 0
    }
}

#[cfg(any(test, feature = "failpoints"))]
pub use armed_state::{arm, armed, disarm, disarm_all, fired, pass, take_passed};

/// A point in a maintenance build where a test can hold the building thread,
/// to put another operation between two of its steps deterministically.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuildStage {
    /// The staging directory was just prepared, still empty.
    StagingPrepared,
    /// The base files were written into the staging directory; its version
    /// column is next.
    BaseWritten,
    /// A fold's graph build began, on the thread pool the fold was given: a
    /// hook reads that pool's size with `rayon::current_num_threads`.
    GraphBuilding,
}

/// Hooks on [`BuildStage`]s, by path: process-wide, because a build runs on
/// whatever thread the caller chose, and scoped to paths under a prefix so
/// tests running side by side do not hold each other's builds.
#[cfg(any(test, feature = "failpoints"))]
pub mod stages {
    use super::BuildStage;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    type Hook = Arc<dyn Fn(BuildStage, &Path) + Send + Sync>;
    static HOOKS: Mutex<Vec<(u64, PathBuf, Hook)>> = Mutex::new(Vec::new());
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Call `hook` at every stage reached under `prefix` until the returned
    /// guard is dropped.
    pub fn on(
        prefix: &Path,
        hook: impl Fn(BuildStage, &Path) + Send + Sync + 'static,
    ) -> Registered {
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        HOOKS
            .lock()
            .unwrap()
            .push((id, prefix.to_path_buf(), Arc::new(hook)));
        Registered(id)
    }

    pub struct Registered(u64);

    impl Drop for Registered {
        fn drop(&mut self) {
            HOOKS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|(id, ..)| *id != self.0);
        }
    }

    /// Run the hooks registered for `path`, outside the registry lock.
    pub fn reached(stage: BuildStage, path: &Path) {
        let hooks: Vec<Hook> = HOOKS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|(_, p, _)| path.starts_with(p))
            .map(|(_, _, h)| Arc::clone(h))
            .collect();
        for h in hooks {
            h(stage, path);
        }
    }
}

/// Mark that a build reached `$stage` for `$path`; nothing without the feature.
#[macro_export]
macro_rules! build_stage {
    ($stage:expr, $path:expr) => {
        #[cfg(any(test, feature = "failpoints"))]
        $crate::failpoint::stages::reached($stage, $path);
        #[cfg(not(any(test, feature = "failpoints")))]
        let _: ($crate::failpoint::BuildStage, &std::path::Path) = ($stage, $path);
    };
}

/// Fail at `$fp` with `$err` when the point is armed.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! fp {
    ($fp:expr, $err:expr) => {
        if $crate::failpoint::armed($fp) {
            return $err;
        }
    };
}

/// The disabled expansion: still names the variant, so a renamed point fails
/// to compile instead of quietly never firing.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! fp {
    ($fp:expr, $err:expr) => {
        let _: $crate::failpoint::WriteFailpoint = $fp;
    };
}

#[cfg(test)]
mod tests {
    use super::{WriteFailpoint, arm, armed, disarm_all, fired};

    fn guarded(fp: WriteFailpoint) -> std::io::Result<()> {
        crate::fp!(
            fp,
            Err(std::io::Error::other("failpoint: sidecar write refused"))
        );
        Ok(())
    }

    /// One test, not two: the mask is per thread, so splitting this would
    /// only produce two tests that cannot see each other.
    #[test]
    fn points_fire_only_while_armed_and_only_the_one_armed() {
        disarm_all();
        assert!(guarded(WriteFailpoint::VersionsSidecarWrite).is_ok());
        arm(WriteFailpoint::VersionsSidecarWrite);
        assert!(!fired(WriteFailpoint::VersionsSidecarWrite), "not yet");
        assert!(guarded(WriteFailpoint::VersionsSidecarWrite).is_err());
        assert!(
            fired(WriteFailpoint::VersionsSidecarWrite),
            "and now it has: an armed point that never fires makes its test \
             pass for the wrong reason"
        );
        assert!(!armed(WriteFailpoint::DeltaWalAppend));
        assert!(!fired(WriteFailpoint::DeltaWalAppend));
        disarm_all();
        assert!(guarded(WriteFailpoint::VersionsSidecarWrite).is_ok());
    }
}

/// A point in a disk index's reopen where a test can look at what the reopen
/// holds, and hold it there.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReopenCheckpoint {
    /// The delta WAL read whole and decoded; nothing applied yet.
    WalDecoded,
    /// The decoded operations applied; the WAL's bytes still held.
    WalReplayed,
}

/// What a reopen holds at a [`ReopenCheckpoint`].
#[derive(Clone, Debug)]
pub struct AtCheckpoint {
    pub point: ReopenCheckpoint,
    pub dir: std::path::PathBuf,
    pub read_only: bool,
    /// Bytes of the delta WAL read.
    pub wal_bytes: usize,
    /// Operations decoded from it.
    pub wal_ops: usize,
}

#[cfg(any(test, feature = "failpoints"))]
type Observer = std::sync::Arc<dyn Fn(&AtCheckpoint) + Send + Sync>;

#[cfg(any(test, feature = "failpoints"))]
static OBSERVER: std::sync::Mutex<Option<Observer>> = std::sync::Mutex::new(None);

/// Call `f` at every reopen checkpoint, on the reopening thread, until
/// [`unobserve`]: what it does there (count, wait) the reopen waits for.
#[cfg(any(test, feature = "failpoints"))]
pub fn observe(f: impl Fn(&AtCheckpoint) + Send + Sync + 'static) {
    *OBSERVER.lock().unwrap() = Some(std::sync::Arc::new(f));
}

#[cfg(any(test, feature = "failpoints"))]
pub fn unobserve() {
    *OBSERVER.lock().unwrap() = None;
}

/// A reopen reached `at`: the observer, if one is set, sees it.
#[cfg(any(test, feature = "failpoints"))]
pub fn checkpoint(at: AtCheckpoint) {
    let observer = OBSERVER.lock().unwrap().clone();
    if let Some(f) = observer {
        f(&at);
    }
}

/// Threads of the capped pool the last rebuild ran on, and of the pool the
/// last parallel `TurboQuant` encode ran on: for a test that a rebuild's
/// encode kept to its pool.
#[cfg(any(test, feature = "failpoints"))]
pub static REBUILD_POOL_THREADS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// See [`REBUILD_POOL_THREADS`].
#[cfg(any(test, feature = "failpoints"))]
pub static TQ_ENCODE_POOL_THREADS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
