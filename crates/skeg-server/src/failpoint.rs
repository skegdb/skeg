// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Typed write-path failpoints.
//!
//! A correctness test for a crash window needs to make ONE step of a
//! multi-step write fail, on purpose, at a named point. The convention this
//! repo grew up with is environmental - a directory where a file is expected,
//! `chmod 000`, a quota set below the current count - and it still covers most
//! of what the suite needs. It stops covering the interesting windows the
//! moment two steps of the same operation touch the same files: "the
//! destination write fails but the source delete does not" cannot be expressed
//! by taking permissions off a directory both of them use.
//!
//! So: a failpoint registry, and a deliberately small one.
//!
//! - **Typed, not string-keyed.** A `fail::cfg("shard::reshard_dst", ...)`
//!   registry answers "no such point" by doing nothing, so a renamed site
//!   turns a passing test into a passing test that verifies nothing. Here the
//!   name is an enum variant: rename the site and the test stops compiling.
//! - **No external crate.** One `AtomicU64` bitmask and a macro.
//! - **Absent from a normal build.** Without `cfg(any(test, feature =
//!   "failpoints"))` the arming state does not exist and [`crate::fp!`] expands to a
//!   type annotation, so the write path carries no branch at all - and the
//!   variant name is still checked by the compiler.
//!
//! There are two ways to arm a point, and which one a site can use is decided
//! by the thread it runs on.
//!
//! - `arm` is PER THREAD, so a test that arms a point cannot fail a test
//!   running beside it. It only reaches sites that run on the caller's own
//!   thread: the coordinator half of `ShardSet` does, a shard worker does not
//!   (`run_shard` spawns the request onto its own runtime thread).
//! - `arm_at` is process-wide but SCOPED TO A KEY - the vindex name - so a
//!   site inside a shard worker is reachable while two tests naming different
//!   indexes still cannot see each other. Every test in this repo builds its
//!   own index under its own name, so that is the whole isolation rule - and
//!   it is a rule about NAMES, which nothing but convention keeps unique.
//!   `arm_at` therefore refuses to arm a point that is already armed for the
//!   same key: two tests in one binary sharing a name would otherwise fail
//!   each other at random, which is the failure mode a per-thread mask exists
//!   to avoid and this one has to catch instead.
//!
//! Both record whether the point actually FIRED, and every test asserts it: an
//! armed point that never fires makes its test pass for the wrong reason.

/// A point on the server's vector write path that a test can make fail.
///
/// Always compiled, feature or not, so `fp!(...)` type-checks the variant name
/// in every build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WriteFailpoint {
    /// The `Vset` that writes the moved row to its new owner during a reshard.
    ReshardDestinationWrite,
    /// The `Vdel` that removes the source copy once the move committed.
    ReshardSourceDelete,
    /// The `Vset` that writes a boundary replica during an overlap.
    OverlapReplicaWrite,
    /// The `Vdel` cleaning up the old copy after a routed overwrite committed.
    OverwriteOldCopyDelete,
    /// Writing a VSET's payload blob to the vLog, BEFORE the commit point.
    /// Nothing is published yet, so this one is a plain failure.
    PayloadPrepare,
    /// The vector write that IS the commit point: the WAL append the engine
    /// performs under the vindex write lock.
    VectorCommit,
    /// Indexing the payload's fields, immediately AFTER the commit point.
    PayloadApply,
    /// Reclaiming the blob a committed VSET superseded. Post-commit.
    PayloadPostCommitCleanup,
    /// Reclaiming a deleted row's blob, after the tombstone is durable.
    VdelBlobDelete,
    /// The blob sweep a `VINDEX.DROP` runs once the catalogue no longer names
    /// the index.
    DropBlobSweep,
    /// Removing a dropped vindex's directory, after the drop is committed.
    DropDirRemove,
    /// The directory sync that certifies a vindex registry, AFTER its rename
    /// published it. Keyed by the shard directory; fires once.
    RegistryDirSync,
    /// The same sync, failing every time until disarmed.
    RegistryDirSyncPersistent,
    /// Publishing a namespace's certification: the registry's temporary is
    /// written and synced, not yet renamed into place. Keyed by the index.
    ProvenancePublish,
    /// The directory sync after that rename. Keyed by the index.
    ProvenanceDirSync,
    /// One record the converter carries into its destination. Keyed by the
    /// record's key, as text.
    ConvertedRecordWrite,
    /// The routed writer's measure of its largest payload record, taken as
    /// none: what a shard whose payloads grew between the measure and the
    /// replay would show. Keyed by the index.
    RoutedLargestUnderstated,
    /// The destination's enumeration for its verification, failing to read
    /// after `k` of a shard's records. Keyed by `<shard dir>:<k>`; `k` at the
    /// shard's count is after its last record, before the answer that ends it.
    VerifyEnumerationError,
    /// The same, the engine refusing the memory the next record needs.
    VerifyEnumerationRefused,
    /// The same, the shard no longer answering: an enumeration cut short,
    /// not a cancelled future.
    VerifyEnumerationInterrupted,
    /// A read of the source failing: the `k`-th vector read of an index's
    /// files on a shard, keyed `<index>@shard-<s>:vector:<k>`, or the `k`-th
    /// value read of a shard's records, keyed `shard-<s>:value:<k>`.
    SourceReadError,
    /// A placement job, its work done, failing before it asks to publish.
    /// Keyed by the scoped index name.
    PlacementJobError,
    /// A placement job's training panicking on its blocking thread.
    PlacementTrainingPanic,
    /// Saving a trained router's sidecar, after the job won publication.
    RouterSave,
    /// The sidecar's temporary written, not yet synced. The next three are the
    /// same file's sync, its rename, and the directory's sync. Keyed by the
    /// sidecar's path.
    RouterWrite,
    RouterFileSync,
    RouterRename,
    RouterDirSync,
    /// The directory sync that makes the engine's WAL replacement durable,
    /// failing every time until disarmed, in the engine calls a shard worker
    /// makes for the vindex: a vector commit and a consolidation's finish.
    /// Keyed by the index.
    WalRenameDirSync,
    /// A credentials file (`auth.kdb` or its `.quotas`) being replaced: its
    /// temporary written, not yet synced. Keyed by the file's path.
    CredentialWrite,
    /// The same temporary's sync, before its rename.
    CredentialFileSync,
    /// The rename that publishes it: the commit.
    CredentialRename,
    /// The directory sync after that rename.
    CredentialDirSync,
    /// A tenant's erase, refused before any shard is swept. Keyed by
    /// `ShardSet::erase_key`.
    TenantErase,
    /// The shard's `VLog` barrier a maintenance job runs before it publishes.
    /// Keyed by the scoped index name.
    PayloadBarrier,
}

impl WriteFailpoint {
    /// This point's bit in the armed mask. Exhaustive on purpose: a new
    /// variant does not compile until it is given a bit.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            Self::ReshardDestinationWrite => 1 << 0,
            Self::ReshardSourceDelete => 1 << 1,
            Self::OverlapReplicaWrite => 1 << 2,
            Self::OverwriteOldCopyDelete => 1 << 3,
            Self::PayloadPrepare => 1 << 4,
            Self::VectorCommit => 1 << 5,
            Self::PayloadApply => 1 << 6,
            Self::PayloadPostCommitCleanup => 1 << 7,
            Self::VdelBlobDelete => 1 << 8,
            Self::DropBlobSweep => 1 << 9,
            Self::DropDirRemove => 1 << 10,
            Self::RegistryDirSync => 1 << 11,
            Self::RegistryDirSyncPersistent => 1 << 12,
            Self::ProvenancePublish => 1 << 13,
            Self::ProvenanceDirSync => 1 << 14,
            Self::ConvertedRecordWrite => 1 << 15,
            Self::RoutedLargestUnderstated => 1 << 16,
            Self::VerifyEnumerationError => 1 << 17,
            Self::VerifyEnumerationRefused => 1 << 18,
            Self::VerifyEnumerationInterrupted => 1 << 19,
            Self::SourceReadError => 1 << 20,
            Self::PlacementJobError => 1 << 21,
            Self::PlacementTrainingPanic => 1 << 22,
            Self::RouterSave => 1 << 23,
            Self::CredentialWrite => 1 << 24,
            Self::CredentialFileSync => 1 << 25,
            Self::CredentialRename => 1 << 26,
            Self::CredentialDirSync => 1 << 27,
            Self::TenantErase => 1 << 28,
            Self::PayloadBarrier => 1 << 29,
            Self::RouterWrite => 1 << 30,
            Self::RouterFileSync => 1 << 31,
            Self::RouterRename => 1 << 32,
            Self::RouterDirSync => 1 << 33,
            Self::WalRenameDirSync => 1 << 34,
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
pub use armed_state::{arm, armed, disarm, disarm_all, fired};

#[cfg(any(test, feature = "failpoints"))]
mod keyed_state {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// One armed (point, key) pair.
    struct Entry {
        bit: u64,
        key: String,
        armed: bool,
        fired: bool,
    }

    /// A process-wide, key-scoped arming table for one FAMILY of failpoints.
    ///
    /// One instance per enum, so a bit means the same thing everywhere it is
    /// read: two enums sharing a table would have `1 << 0` name two different
    /// sites, and arming one would fire the other.
    pub struct KeyedRegistry {
        /// Bits with at least one key armed anywhere in the process.
        ///
        /// The guarded sites sit on hot paths, and under `cargo test
        /// --workspace` the feature is on for every consumer of this crate -
        /// so the cost of a DISARMED point has to be nothing worth measuring.
        /// One relaxed load, and the mutex below is touched only once a test
        /// has armed that exact point.
        any: AtomicU64,
        state: Mutex<Vec<Entry>>,
    }

    impl KeyedRegistry {
        pub const fn new() -> Self {
            Self {
                any: AtomicU64::new(0),
                state: Mutex::new(Vec::new()),
            }
        }

        fn with<R>(&self, f: impl FnOnce(&mut Vec<Entry>) -> R) -> R {
            // A poisoned lock here means a test panicked mid-assertion; the
            // state is a few booleans and recovering it is strictly better
            // than turning every later test in the binary into a panic about
            // the first one.
            let mut g = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            f(&mut g)
        }

        fn refresh_any(&self, entries: &[Entry]) {
            let mask = entries.iter().filter(|e| e.armed).fold(0, |m, e| m | e.bit);
            self.any.store(mask, Ordering::Relaxed);
        }

        /// Make `bit` fail wherever it is reached FOR `key`, until disarmed.
        /// Clears its fired flag, so [`KeyedRegistry::fired`] answers about
        /// this arming.
        ///
        /// # Panics
        ///
        /// If `bit` is ALREADY armed for `key`. The mask is process-wide and
        /// the key is a plain string, so isolation between two tests in one
        /// binary rests entirely on their choosing different keys. Nothing
        /// enforces that, and when it is broken the symptom is a test failing
        /// because of what another test armed - the exact kind of failure that
        /// gets rerun until it passes. A test that arms in a loop disarms each
        /// time round, so this is never a legitimate state.
        pub fn arm(&self, bit: u64, key: &str, what: &dyn std::fmt::Debug) {
            self.with(|entries| {
                match entries.iter_mut().find(|e| e.bit == bit && e.key == key) {
                    Some(e) => {
                        assert!(
                            !e.armed,
                            "{what:?} is already armed for '{key}': two tests in this \
                             binary are sharing a failpoint key, so each can make \
                             the other fail. Give them different keys."
                        );
                        e.armed = true;
                        e.fired = false;
                    }
                    None => entries.push(Entry {
                        bit,
                        key: key.to_owned(),
                        armed: true,
                        fired: false,
                    }),
                }
                self.refresh_any(entries);
            });
        }

        /// Stop `bit` failing for `key`. The fired flag is left alone: a test
        /// disarms before it asserts.
        pub fn disarm(&self, bit: u64, key: &str) {
            self.with(|entries| {
                if let Some(e) = entries.iter_mut().find(|e| e.bit == bit && e.key == key) {
                    e.armed = false;
                }
                self.refresh_any(entries);
            });
        }

        /// Is `bit` armed for `key`? Records the hit.
        pub fn armed(&self, bit: u64, key: &str) -> bool {
            if self.any.load(Ordering::Relaxed) & bit == 0 {
                return false;
            }
            self.with(|entries| {
                match entries
                    .iter_mut()
                    .find(|e| e.bit == bit && e.key == key && e.armed)
                {
                    Some(e) => {
                        e.fired = true;
                        true
                    }
                    None => false,
                }
            })
        }

        /// Did `bit` fire for `key` since it was armed? Assert it: an armed
        /// point that never fired means the test proved nothing.
        pub fn fired(&self, bit: u64, key: &str) -> bool {
            self.with(|entries| {
                entries
                    .iter()
                    .any(|e| e.bit == bit && e.key == key && e.fired)
            })
        }
    }
}

#[cfg(any(test, feature = "failpoints"))]
mod armed_at_state {
    use super::WriteFailpoint;
    use super::keyed_state::KeyedRegistry;

    static WRITE: KeyedRegistry = KeyedRegistry::new();

    /// Make `fp` fail wherever it is reached FOR `key`, until it is disarmed.
    /// Clears its fired flag, so [`fired_at`] answers about this arming.
    ///
    /// # Panics
    ///
    /// If `fp` is ALREADY armed for `key`; see `KeyedRegistry::arm`.
    pub fn arm_at(fp: WriteFailpoint, key: &str) {
        WRITE.arm(fp.bit(), key, &fp);
    }

    /// Stop `fp` failing for `key`. The fired flag is left alone: a test
    /// disarms before it asserts.
    pub fn disarm_at(fp: WriteFailpoint, key: &str) {
        WRITE.disarm(fp.bit(), key);
    }

    /// Is `fp` armed for `key`? Called by [`crate::fp_at`], not usually by
    /// hand. Records the hit.
    #[must_use]
    pub fn armed_at(fp: WriteFailpoint, key: &str) -> bool {
        WRITE.armed(fp.bit(), key)
    }

    /// Did `fp` fire for `key` since it was armed? Assert it: an armed point
    /// that never fired means the test proved nothing.
    #[must_use]
    pub fn fired_at(fp: WriteFailpoint, key: &str) -> bool {
        WRITE.fired(fp.bit(), key)
    }
}

#[cfg(any(test, feature = "failpoints"))]
pub use armed_at_state::{arm_at, armed_at, disarm_at, fired_at};

/// A point on the INGRESS path - accept, buffer growth, connection close -
/// that a test can make fail.
///
/// Its own enum, not more variants on [`WriteFailpoint`]. The two families
/// have nothing to do with each other: one guards a durable write, the other
/// guards an allocation, and a single enum would let an ingress test arm a
/// bit a shard worker reads. Its own registry too, so the bits cannot collide.
///
/// KEYED, always. A connection runs on a task the accept loop spawned, so it
/// is never on the thread that armed anything, and the per-thread mask cannot
/// reach it. The key is the LISTENER PORT as a string: every test in this
/// binary binds port 0 and gets its own, so isolation does not depend on
/// anyone remembering to choose a unique name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IngressFailpoint {
    /// The mid-frame `grow_to` in the RESP3 read loop: refuse the growth as if
    /// the class cap were full, so the stall and the typed refusal can be
    /// driven without really exhausting a budget.
    GrowRefusedMidFrame,
    /// The point where a closing connection is about to release its budget.
    /// Marks that the close path was actually reached, so "the budget came
    /// back" cannot pass on a connection that never got that far.
    ReleaseDeferredOnClose,
    /// The point in the RESP3 read loop where a drained input buffer makes the
    /// connection emit everything it has in flight. Armed, the pipeline is
    /// HELD instead: replies keep their reservations and accumulate until the
    /// peer stops writing.
    ///
    /// It exists so a test of the pipeline's RUNNING SUM does not depend on
    /// how the kernel split the burst into reads. Without it, whether several
    /// reservations are ever outstanding at once is decided by whether the
    /// server drained between two of the client's writes - which is a race the
    /// test cannot see and cannot control, and which made
    /// `pipelined_vgraph_count_2048_reads_are_reserved_not_left_uncharged`
    /// fail once under a parallel build and pass six times in isolation.
    HoldPipelineDrain,
    /// The point in a KV read where the size measured before the fetch is found
    /// to be stale. Armed for a key, the FIRST attempt at reading that key
    /// treats it as having moved, so the re-measure-and-retry path runs.
    ///
    /// It exists because that staleness is a window between two steps of one
    /// read, and a test can only hope to land a write inside it: under less
    /// scheduling pressure the hope fails, and
    /// `a_value_rewritten_under_a_read_is_still_answered` went red in a serial
    /// qualification having proved nothing - which is what its own assertion
    /// said would happen. Arm it on a key nothing else is writing: on a churned
    /// key it would spend the single retry the path allows, and a genuine race
    /// in the second window would then be refused.
    StaleReadMeasurement,
}

impl IngressFailpoint {
    /// This point's bit in its own registry. Exhaustive on purpose: a new
    /// variant does not compile until it is given a bit.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            Self::GrowRefusedMidFrame => 1 << 0,
            Self::ReleaseDeferredOnClose => 1 << 1,
            Self::HoldPipelineDrain => 1 << 2,
            Self::StaleReadMeasurement => 1 << 3,
        }
    }
}

#[cfg(any(test, feature = "failpoints"))]
mod ingress_at_state {
    use super::IngressFailpoint;
    use super::keyed_state::KeyedRegistry;

    static INGRESS: KeyedRegistry = KeyedRegistry::new();

    /// Make `fp` fail for the listener on `key`, until it is disarmed.
    ///
    /// # Panics
    ///
    /// If `fp` is ALREADY armed for `key`; see `KeyedRegistry::arm`.
    pub fn arm_ingress_at(fp: IngressFailpoint, key: &str) {
        INGRESS.arm(fp.bit(), key, &fp);
    }

    /// Stop `fp` failing for `key`. The fired flag is left for the assertion.
    pub fn disarm_ingress_at(fp: IngressFailpoint, key: &str) {
        INGRESS.disarm(fp.bit(), key);
    }

    /// Is `fp` armed for `key`? Records the hit.
    #[must_use]
    pub fn armed_ingress_at(fp: IngressFailpoint, key: &str) -> bool {
        INGRESS.armed(fp.bit(), key)
    }

    /// Did `fp` fire for `key` since it was armed? Every ingress failpoint
    /// test asserts this.
    #[must_use]
    pub fn fired_ingress_at(fp: IngressFailpoint, key: &str) -> bool {
        INGRESS.fired(fp.bit(), key)
    }
}

#[cfg(any(test, feature = "failpoints"))]
pub use ingress_at_state::{arm_ingress_at, armed_ingress_at, disarm_ingress_at, fired_ingress_at};

/// A point where a write is REFUSED before any of it happens.
///
/// Its own family, next to [`WriteFailpoint`] and [`IngressFailpoint`], and
/// for the same reason as those two: the bits must not collide and an
/// admission test must not be able to arm a point a durable write reads.
///
/// The conditions here are real and reachable, but not on demand. A memory
/// refusal needs a governor with no headroom while a write is in flight; a
/// quota refusal needs a tenant already at its ceiling, and the native
/// listener - which is always tenant `0` - has no limits to be at. Arming the
/// point is how the SAME condition is put on both wires, so the two answers
/// can be compared.
///
/// KEYED on the vindex name, like [`WriteFailpoint`]: the site runs inside a
/// shard worker, never on the thread that armed it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionFailpoint {
    /// The memory governor's answer at the VSET admission step: refuse as if
    /// the headroom were gone.
    MemoryRefusedAtVset,
    /// The tenant vector quota's answer at the VSET admission step: refuse as
    /// if the tenant were at its limit.
    QuotaRefusedAtVset,
    /// The bounded VSEARCH pool's answer: refuse as if every worker permit
    /// were taken. Saturating a real pool from a socket test means racing a
    /// semaphore, which is not something a deterministic test may do.
    VsearchQueueFullAtSearch,
}

impl AdmissionFailpoint {
    /// This point's bit in its own registry. Exhaustive on purpose: a new
    /// variant does not compile until it is given a bit.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            Self::MemoryRefusedAtVset => 1 << 0,
            Self::QuotaRefusedAtVset => 1 << 1,
            Self::VsearchQueueFullAtSearch => 1 << 2,
        }
    }
}

#[cfg(any(test, feature = "failpoints"))]
mod admission_at_state {
    use super::AdmissionFailpoint;
    use super::keyed_state::KeyedRegistry;

    static ADMISSION: KeyedRegistry = KeyedRegistry::new();

    /// Make `fp` refuse for the vindex named `key`, until it is disarmed.
    ///
    /// # Panics
    ///
    /// If `fp` is ALREADY armed for `key`; see `KeyedRegistry::arm`.
    pub fn arm_admission_at(fp: AdmissionFailpoint, key: &str) {
        ADMISSION.arm(fp.bit(), key, &fp);
    }

    /// Stop `fp` refusing for `key`. The fired flag is left for the assertion.
    pub fn disarm_admission_at(fp: AdmissionFailpoint, key: &str) {
        ADMISSION.disarm(fp.bit(), key);
    }

    /// Is `fp` armed for `key`? Records the hit.
    #[must_use]
    pub fn armed_admission_at(fp: AdmissionFailpoint, key: &str) -> bool {
        ADMISSION.armed(fp.bit(), key)
    }

    /// Did `fp` fire for `key` since it was armed? Every admission failpoint
    /// test asserts this: a refusal that never happened proves nothing about
    /// how a refusal is reported.
    #[must_use]
    pub fn fired_admission_at(fp: AdmissionFailpoint, key: &str) -> bool {
        ADMISSION.fired(fp.bit(), key)
    }
}

#[cfg(any(test, feature = "failpoints"))]
pub use admission_at_state::{
    arm_admission_at, armed_admission_at, disarm_admission_at, fired_admission_at,
};

/// A point on the PLACEMENT path - the moment an owner map is published -
/// that a test can PARK rather than fail.
///
/// Its own family, its own registry, for the same reason as the three above:
/// the bits must not collide.
///
/// A gate, not a failure. The other families answer "make this step fail";
/// the question here is "what does a concurrent VSET/VDEL observe WHILE the
/// placement of an index is being replaced", and a failure cannot express it -
/// there is nothing wrong with the publish, the whole point is that it takes
/// time and something else runs during it. So the site parks until the test
/// releases it, which turns a microsecond-wide race window into one the test
/// opens and closes by hand.
///
/// KEYED on the vindex name, and process-wide: the publish runs on whatever
/// task called it, which is never the thread that armed the gate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlacementFailpoint {
    /// The shard worker, running a `SET` it received, before the write: what
    /// a write waiting on the group commit looks like to a task beside it.
    /// Keyed by the key as its owner wrote it.
    KvSetHeld,
    /// The same for a `VSET` row, before anything of it is written. Keyed
    /// `<scoped index>#<id>`.
    VsetHeld,
    /// The shard worker, its `VSET` ended whatever the outcome - written,
    /// the superseded blob reclaimed or left, or refused - and before it
    /// answers, whether or not anyone still waits for the answer. Keyed
    /// `<scoped index>#<id>`.
    VsetDone,
    /// A reshard's job with its router published and its moves not begun.
    /// Keyed by the scoped index name.
    ReshardMovesPending,
    /// A maintenance job past its payload barrier and before the lock it
    /// publishes under: writes can still land. Keyed by the scoped index name.
    AfterPayloadBarrier,
    /// Inside the exclusive placement section of `rebuild_owner_maps`,
    /// immediately before the wholesale `owners.insert(name, map)`. Every
    /// shard has been scanned; nothing is published yet.
    OwnerMapPublish,
    /// The shard worker, holding a converted write and the credit for its
    /// buffers, before it applies the write: a slow writer, with the caller
    /// free to give up meanwhile.
    ConvertedWriteHeld,
    /// The shard worker, a converted write applied, before it answers.
    ConvertedWriteApplied,
    /// The shard worker, a converted write answered, before its task ends
    /// and is reaped.
    ConvertedWriteAnswered,
    /// A converted record's write answered and its credit released by the
    /// shard, before its caller goes on: a caller slow to resume.
    ConvertedRecordAcked,
    /// The routed writer's merge thread, returned - its channel closed, its
    /// error if any decided - before it is joined. SYNCHRONOUS: the thread
    /// parks.
    RoutedMergeStopped,
    /// A refused connection's answer, its task started, before it writes.
    /// Keyed by the listener's port.
    RefusalAnswering,
    /// An accepted connection's task, before its handler starts: a runtime
    /// slow to run it. Keyed by the listener's port.
    ConnectionStarting,
    /// An ingress charge on the class share, before the governor is asked.
    /// SYNCHRONOUS: the thread parks. Keyed by the class's address.
    IngressClassCharged,
    /// The shard worker, a window of the destination's enumeration built,
    /// before it answers: the caller free to give up meanwhile. Keyed by the
    /// shard's directory.
    WindowBuilt,
    /// The shard worker, a read with its credit answered, before it sends
    /// the answer: the caller free to give up meanwhile. Keyed by the
    /// shard's directory.
    ReadAnswered,
    /// A placement job's training, on its blocking thread, its samples in
    /// hand. SYNCHRONOUS: the thread parks. Keyed by the scoped index name.
    PlacementTraining,
    /// A placement job, its work done, before it asks to publish: the
    /// decision still pending.
    PlacementBeforeArbitration,
    /// A placement job that won publication, before its commit.
    PlacementPublishWon,
    /// A routed `VSET`, its new copy written by the new owner and not yet
    /// published in the owner map: the caller free to give up meanwhile.
    /// Keyed `<index>#<id>`.
    RoutedVsetBeforePublish,
    /// A drop, every shard's copy removed and the catalogue lock held,
    /// before it takes the index's placement exclusively to remove its
    /// derived state. Keyed by the index's name.
    DropBeforeRouterState,
    /// An explicit consolidate's build, on its blocking thread, before it
    /// starts: the index lock is not held. SYNCHRONOUS: the thread parks.
    /// Keyed by the scoped index name.
    ConsolidateBuild,
    /// The shard worker, a vindex create received, before it makes the
    /// index: the other shards free to finish theirs. Keyed by the shard's
    /// directory.
    VindexCreateHeld,
    /// The shard worker, a vindex drop received, before it removes the
    /// index. Keyed by the shard's directory.
    VindexDropHeld,
    /// The shard worker, a vindex alter received, before it changes the
    /// contract. Keyed by the shard's directory.
    VindexAlterHeld,
    /// The reopen of an evicted index, its files open and not yet in service:
    /// an alter can land here. Keyed by the shard's directory.
    ReopenBeforePublish,
    /// An alter's codes, on their blocking thread, before the first vector is
    /// read: no lock is held. SYNCHRONOUS: the thread parks. Keyed by the
    /// shard's directory.
    RecodeBuild,
    /// An alter that needs codes, its change checked, before it waits for
    /// the one ahead of it. Keyed by the store's root.
    AlterBeforeTurn,
    /// The shard worker, an explicit consolidate received with its turn,
    /// before it starts. Keyed by the shard's directory.
    ConsolidateHeld,
}

/// Gates on the read path. A gate is not a refusal: the site PARKS there
/// until a test releases it, which is how a shard that never answers is
/// produced on purpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchFailpoint {
    /// The shard worker, after it has resolved the vindex and before it
    /// answers a `Vsearch`: the caller is waiting on this reply with a pool
    /// permit in hand.
    ShardHoldsTheReply,
    /// The coordinator of a routed search, after every searched shard has
    /// answered and before it asks the other shards for their copy's
    /// identity: the answers in hand name the incarnation they came from.
    CoordinatorHoldsBeforeProbe,
    /// The search walk, on the pool thread, after it has taken the index's
    /// write lock and before it walks: the lock every other reader of the
    /// index would wait on. A SYNCHRONOUS park (the walk is not async): in
    /// inline mode (no pool) it would park the shard's runtime itself, so
    /// a test arming it runs with a pool.
    WalkHoldsTheIndexLock,
    /// The idle maintenance sweep, after it has resolved one index's entry
    /// and before that index's tick: the sweep holds a clone of the entry
    /// here and of no other.
    SweepHoldsTheEntry,
    /// The idle maintenance sweep, after it has read one index's delta
    /// length and before that index's tick: the window in which a search
    /// can take the index's lock ahead of the tick.
    SweepBeforeTheTick,
    /// The mirror's publish, between its two stores: the window a torn
    /// read would have to land in. SYNCHRONOUS, in a write guard's `Drop`,
    /// so a test arms it only for a guard released on the pool.
    PublishHoldsHalfTheMirror,
    /// The integrity check, after taking the index read lock and before
    /// walking the graph. Synchronous because the check itself is synchronous;
    /// it must run on the blocking pool rather than the shard runtime.
    CheckHoldsTheIndexLock,
    /// VINDEX.INFO, after taking the index read lock and before reading the
    /// active base graph's filesystem timestamp. The lock and filesystem work
    /// must live on the blocking pool.
    InfoHoldsTheIndexLock,
    /// A reader of the mirror, between its two fields: the window in which
    /// a refill of the cell it chose would hand it a mixed pair.
    /// SYNCHRONOUS, like the publish gate.
    ReaderHoldsHalfTheMirror,
    /// One payload read of a WITHPAYLOAD search, before it asks the value
    /// log: keyed by the row's id, so a test can park one read while the
    /// others finish and see what order the answer comes back in.
    PayloadReadHolds,
    /// The periodic payload fold has persisted and validated `payload.idx`,
    /// but has not yet taken the write lock to decide whether its epoch still
    /// matches.  This is the real race window a VSET/VDEL must survive.
    PayloadFoldBeforeSwap,
    /// A cold payload rebuild has its private index and reservation ready,
    /// but has not yet taken the write lock to publish either. A concurrent
    /// VSET/VDEL here must make the rebuild refuse rather than overwrite it.
    PayloadRebuildBeforePublish,
    /// Shutdown has drained accepted requests and is about to join the
    /// background task set. A test holds an actual periodic snapshot here
    /// to prove that shutdown drains it rather than aborting it.
    ShutdownBeforeBackgroundDrain,
    /// The shard worker, after a read has read what it answers with and
    /// before it answers: the shard holds the reply the caller's credit was
    /// admitted for. A bounded KV read (`GET`/`MGET`) is keyed by the first
    /// key of the batch, as its owner wrote it; a `VGET` by its index's name.
    ShardHoldsTheRead,
    /// The shard worker, after a KV read's sizes are measured and before it
    /// answers: the shard holds the keys the caller sent it. Keyed as
    /// [`SearchFailpoint::ShardHoldsTheRead`].
    ShardHoldsTheSizes,
    /// The shard worker, its reply built and not yet sent: the reply exists
    /// and only the worker has it. Keyed as [`SearchFailpoint::ShardHoldsTheRead`].
    ShardAnswered,
    /// The search worker, after the walk has released the index's lock and
    /// before its hits' payloads are attached: a write to a scored row can
    /// land here. Keyed by the index's name.
    WalkReleasedTheIndex,
    /// A whole-row read (`VGET ... WITHPAYLOAD`), after it has read the row's
    /// payload and before it checks the row is still the one it read: an
    /// overwrite, a delete or a drop and re-create can land here. Keyed by
    /// the index's name.
    RowReadBeforeRecheck,
}

impl SearchFailpoint {
    /// One bit per variant, for the keyed gate.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            Self::ShardHoldsTheReply => 1 << 0,
            Self::CoordinatorHoldsBeforeProbe => 1 << 1,
            Self::WalkHoldsTheIndexLock => 1 << 2,
            Self::SweepHoldsTheEntry => 1 << 3,
            Self::SweepBeforeTheTick => 1 << 4,
            Self::PublishHoldsHalfTheMirror => 1 << 5,
            Self::CheckHoldsTheIndexLock => 1 << 6,
            Self::ReaderHoldsHalfTheMirror => 1 << 7,
            Self::InfoHoldsTheIndexLock => 1 << 8,
            Self::PayloadReadHolds => 1 << 9,
            Self::PayloadFoldBeforeSwap => 1 << 10,
            Self::PayloadRebuildBeforePublish => 1 << 11,
            Self::ShutdownBeforeBackgroundDrain => 1 << 12,
            Self::ShardHoldsTheRead => 1 << 13,
            Self::ShardHoldsTheSizes => 1 << 14,
            Self::ShardAnswered => 1 << 15,
            Self::WalkReleasedTheIndex => 1 << 16,
            Self::RowReadBeforeRecheck => 1 << 17,
        }
    }
}

impl PlacementFailpoint {
    /// This point's bit in its own registry. Exhaustive on purpose: a new
    /// variant does not compile until it is given a bit.
    #[cfg(any(test, feature = "failpoints"))]
    const fn bit(self) -> u64 {
        match self {
            Self::OwnerMapPublish => 1 << 0,
            Self::ConvertedWriteHeld => 1 << 1,
            Self::ConvertedRecordAcked => 1 << 2,
            Self::RoutedMergeStopped => 1 << 3,
            Self::ConvertedWriteApplied => 1 << 4,
            Self::ConvertedWriteAnswered => 1 << 5,
            Self::RefusalAnswering => 1 << 6,
            Self::IngressClassCharged => 1 << 7,
            Self::WindowBuilt => 1 << 8,
            Self::ReadAnswered => 1 << 9,
            Self::PlacementTraining => 1 << 10,
            Self::PlacementBeforeArbitration => 1 << 11,
            Self::PlacementPublishWon => 1 << 12,
            Self::KvSetHeld => 1 << 13,
            Self::VsetHeld => 1 << 14,
            Self::ReshardMovesPending => 1 << 15,
            Self::ConnectionStarting => 1 << 16,
            Self::AfterPayloadBarrier => 1 << 17,
            Self::RoutedVsetBeforePublish => 1 << 18,
            Self::VsetDone => 1 << 19,
            Self::DropBeforeRouterState => 1 << 20,
            Self::ConsolidateBuild => 1 << 21,
            Self::VindexCreateHeld => 1 << 22,
            Self::VindexDropHeld => 1 << 23,
            Self::VindexAlterHeld => 1 << 24,
            Self::ReopenBeforePublish => 1 << 25,
            Self::RecodeBuild => 1 << 26,
            Self::AlterBeforeTurn => 1 << 27,
            Self::ConsolidateHeld => 1 << 28,
        }
    }
}

// Two gates on one bit arm and release each other: refused at build time.
#[cfg(any(test, feature = "failpoints"))]
const _: () = {
    use PlacementFailpoint::*;
    let all = [
        OwnerMapPublish,
        ConvertedWriteHeld,
        ConvertedWriteApplied,
        ConvertedWriteAnswered,
        ConvertedRecordAcked,
        RoutedMergeStopped,
        RefusalAnswering,
        IngressClassCharged,
        WindowBuilt,
        ReadAnswered,
        PlacementTraining,
        PlacementBeforeArbitration,
        PlacementPublishWon,
        KvSetHeld,
        VsetHeld,
        ReshardMovesPending,
        ConnectionStarting,
        AfterPayloadBarrier,
        RoutedVsetBeforePublish,
        VsetDone,
        DropBeforeRouterState,
        ConsolidateBuild,
        VindexCreateHeld,
        VindexDropHeld,
        VindexAlterHeld,
        ReopenBeforePublish,
        RecodeBuild,
        AlterBeforeTurn,
        ConsolidateHeld,
    ];
    let mut seen = 0u64;
    let mut i = 0;
    while i < all.len() {
        assert!(seen & all[i].bit() == 0, "two placement gates share a bit");
        seen |= all[i].bit();
        i += 1;
    }
};

#[cfg(any(test, feature = "failpoints"))]
mod gate_state {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// How long a parked site waits before it gives up and panics. A gate a
    /// test forgets to release must not turn into a suite that hangs until CI
    /// kills it with no name attached to the hang.
    const MAX_PARK: Duration = Duration::from_secs(60);
    /// How often the park loop re-checks. Only reached when the watch channel
    /// says nothing, which is every 250 ms of a legitimate park.
    const POLL: Duration = Duration::from_millis(250);

    /// One armed (point, key) pair, plus the two signals a gate needs that a
    /// failure point does not: "the site was reached" and "the site may go on".
    struct Entry {
        bit: u64,
        key: String,
        armed: bool,
        /// The site was actually REACHED. Same role as `fired` in
        /// [`super::keyed_state::KeyedRegistry`]: a gate nothing ever entered
        /// makes its test pass for the wrong reason.
        fired: bool,
        /// Flipped true when the site is entered, so [`KeyedGate::wait_reached`]
        /// can await it without polling a boolean.
        reached: tokio::sync::watch::Sender<bool>,
        /// Number of entries since the gate was armed. `fired` proves one
        /// entrant; a concurrency test needs to prove the second task reached
        /// the very same gate before releasing either task.
        entries: tokio::sync::watch::Sender<u64>,
        /// Flipped true by [`KeyedGate::release`], which is what unparks the
        /// site.
        release: tokio::sync::watch::Sender<bool>,
    }

    /// A process-wide, key-scoped registry of GATES for one family.
    ///
    /// Deliberately shaped like `KeyedRegistry` - same `any` fast path, same
    /// "arming an armed key is a bug" rule - because the isolation story is
    /// identical: the mask is process-wide and what keeps two tests apart is
    /// their choosing different vindex names.
    pub struct KeyedGate {
        /// Bits with at least one key armed anywhere in the process. The
        /// guarded site sits on the placement path, so a DISARMED gate has to
        /// cost one relaxed load and nothing else.
        any: AtomicU64,
        state: Mutex<Vec<Entry>>,
    }

    impl KeyedGate {
        pub const fn new() -> Self {
            Self {
                any: AtomicU64::new(0),
                state: Mutex::new(Vec::new()),
            }
        }

        fn with<R>(&self, f: impl FnOnce(&mut Vec<Entry>) -> R) -> R {
            let mut g = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            f(&mut g)
        }

        fn refresh_any(&self, entries: &[Entry]) {
            let mask = entries.iter().filter(|e| e.armed).fold(0, |m, e| m | e.bit);
            self.any.store(mask, Ordering::Relaxed);
        }

        /// Arm the gate at `bit` for `key`: the next task to reach that site
        /// parks there until [`KeyedGate::release`].
        ///
        /// # Panics
        ///
        /// If `bit` is ALREADY armed for `key` - two tests in one binary
        /// sharing a key can each park the other, which is exactly the
        /// failure mode that gets rerun until it passes.
        pub fn arm(&self, bit: u64, key: &str, what: &dyn std::fmt::Debug) {
            self.with(|entries| {
                match entries.iter_mut().find(|e| e.bit == bit && e.key == key) {
                    Some(e) => {
                        assert!(
                            !e.armed,
                            "{what:?} is already armed for '{key}': two tests in this \
                             binary are sharing a gate key, so each can park the \
                             other. Give them different keys."
                        );
                        e.armed = true;
                        e.fired = false;
                        e.reached.send_replace(false);
                        e.entries.send_replace(0);
                        e.release.send_replace(false);
                    }
                    None => entries.push(Entry {
                        bit,
                        key: key.to_owned(),
                        armed: true,
                        fired: false,
                        reached: tokio::sync::watch::Sender::new(false),
                        entries: tokio::sync::watch::Sender::new(0),
                        release: tokio::sync::watch::Sender::new(false),
                    }),
                }
                self.refresh_any(entries);
            });
        }

        /// Enter the gate. Records the hit, wakes anyone in
        /// [`KeyedGate::wait_reached`], and parks until released.
        ///
        /// # Panics
        ///
        /// If the gate is never released within [`MAX_PARK`]: a forgotten
        /// release must name itself instead of hanging the suite.
        pub async fn enter(&self, bit: u64, key: &str, what: &(dyn std::fmt::Debug + Sync)) {
            if self.any.load(Ordering::Relaxed) & bit == 0 {
                return;
            }
            let waiter = self.with(|entries| {
                entries
                    .iter_mut()
                    .find(|e| e.bit == bit && e.key == key && e.armed)
                    .map(|e| {
                        e.fired = true;
                        e.reached.send_replace(true);
                        // `borrow()` keeps watch's read lock until its Ref
                        // drops.  Do not call `send_replace()` while that
                        // Ref is still an argument expression: it needs the
                        // same lock in write mode.
                        let count = *e.entries.borrow();
                        e.entries.send_replace(count + 1);
                        e.release.subscribe()
                    })
            });
            let Some(mut rx) = waiter else { return };
            let since = Instant::now();
            loop {
                if *rx.borrow_and_update() {
                    return;
                }
                match tokio::time::timeout(POLL, rx.changed()).await {
                    // Released, or the registry entry went away (it never
                    // does - the Vec only grows - but a dead sender is not a
                    // reason to park forever).
                    Ok(Ok(()) | Err(_)) => {}
                    Err(_) => assert!(
                        since.elapsed() < MAX_PARK,
                        "{what:?} parked at '{key}' for {:?} and was never released",
                        since.elapsed()
                    ),
                }
            }
        }

        /// [`KeyedGate::enter`] for a site that is not async: parks the
        /// calling THREAD, polling the release at [`POLL`] intervals. For a
        /// site on a pool thread; a site on a runtime thread would park the
        /// runtime.
        ///
        /// # Panics
        ///
        /// If the gate is never released within [`MAX_PARK`].
        pub fn enter_blocking(&self, bit: u64, key: &str, what: &(dyn std::fmt::Debug + Sync)) {
            if self.any.load(Ordering::Relaxed) & bit == 0 {
                return;
            }
            let waiter = self.with(|entries| {
                entries
                    .iter_mut()
                    .find(|e| e.bit == bit && e.key == key && e.armed)
                    .map(|e| {
                        e.fired = true;
                        e.reached.send_replace(true);
                        e.release.subscribe()
                    })
            });
            let Some(rx) = waiter else { return };
            let since = Instant::now();
            while !*rx.borrow() {
                assert!(
                    since.elapsed() < MAX_PARK,
                    "{what:?} parked at '{key}' for {:?} and was never released",
                    since.elapsed()
                );
                std::thread::sleep(POLL);
            }
        }

        /// Wait until the site guarded by `bit`/`key` has been ENTERED.
        ///
        /// # Panics
        ///
        /// If the site is not reached within [`MAX_PARK`].
        pub async fn wait_reached(&self, bit: u64, key: &str, what: &(dyn std::fmt::Debug + Sync)) {
            let waiter = self.with(|entries| {
                entries
                    .iter()
                    .find(|e| e.bit == bit && e.key == key)
                    .map(|e| e.reached.subscribe())
            });
            let Some(mut rx) = waiter else {
                panic!("{what:?} was never armed for '{key}'")
            };
            let since = Instant::now();
            loop {
                if *rx.borrow_and_update() {
                    return;
                }
                match tokio::time::timeout(POLL, rx.changed()).await {
                    Ok(Ok(()) | Err(_)) => {}
                    Err(_) => assert!(
                        since.elapsed() < MAX_PARK,
                        "{what:?} at '{key}' was not reached in {:?}",
                        since.elapsed()
                    ),
                }
            }
        }

        /// Tasks that have entered `bit` for `key` since it was armed.
        pub fn entries(&self, bit: u64, key: &str) -> u64 {
            self.with(|entries| {
                entries
                    .iter()
                    .find(|e| e.bit == bit && e.key == key)
                    .map_or(0, |e| *e.entries.borrow())
            })
        }

        /// Wait until at least `wanted` tasks have entered one armed gate.
        /// This is stronger than [`Self::wait_reached`]: it distinguishes a
        /// real two-future overlap from a first task merely staying parked
        /// while the second was never polled.
        pub async fn wait_entries(
            &self,
            bit: u64,
            key: &str,
            wanted: u64,
            what: &(dyn std::fmt::Debug + Sync),
        ) {
            let waiter = self.with(|entries| {
                entries
                    .iter()
                    .find(|e| e.bit == bit && e.key == key)
                    .map(|e| e.entries.subscribe())
            });
            let Some(mut rx) = waiter else {
                panic!("{what:?} was never armed for '{key}'")
            };
            let since = Instant::now();
            loop {
                if *rx.borrow_and_update() >= wanted {
                    return;
                }
                match tokio::time::timeout(POLL, rx.changed()).await {
                    Ok(Ok(()) | Err(_)) => {}
                    Err(_) => assert!(
                        since.elapsed() < MAX_PARK,
                        "{what:?} at '{key}' did not receive {wanted} entries in {:?}",
                        since.elapsed()
                    ),
                }
            }
        }

        /// Let the parked site go on, and disarm: a second pass through the
        /// same site in the same test must not park again. The fired flag is
        /// left alone for the assertion that follows.
        pub fn release(&self, bit: u64, key: &str) {
            self.with(|entries| {
                if let Some(e) = entries.iter_mut().find(|e| e.bit == bit && e.key == key) {
                    e.armed = false;
                    e.release.send_replace(true);
                }
                self.refresh_any(entries);
            });
        }

        /// Was the gate at `bit`/`key` ever entered since it was armed?
        pub fn fired(&self, bit: u64, key: &str) -> bool {
            self.with(|entries| {
                entries
                    .iter()
                    .any(|e| e.bit == bit && e.key == key && e.fired)
            })
        }
    }
}

#[cfg(any(test, feature = "failpoints"))]
mod placement_gate_state {
    use super::PlacementFailpoint;
    use super::gate_state::KeyedGate;

    static PLACEMENT: KeyedGate = KeyedGate::new();

    /// Park the next task that reaches `fp` for the vindex named `key`, until
    /// [`release_gate_at`].
    ///
    /// # Panics
    ///
    /// If `fp` is ALREADY armed for `key`; see `KeyedGate::arm`.
    pub fn arm_gate_at(fp: PlacementFailpoint, key: &str) {
        PLACEMENT.arm(fp.bit(), key, &fp);
    }

    /// Enter `fp` for `key`: park if armed, return immediately if not. Called
    /// by [`crate::gate_at`], not usually by hand.
    ///
    /// # Panics
    ///
    /// If the gate is armed and never released; see `KeyedGate::enter`.
    pub async fn gate_at(fp: PlacementFailpoint, key: &str) {
        PLACEMENT.enter(fp.bit(), key, &fp).await;
    }

    /// [`gate_at`] for a site that is not async: parks the thread.
    ///
    /// # Panics
    ///
    /// If the gate is armed and never released; see `KeyedGate::enter_blocking`.
    pub fn gate_blocking_at(fp: PlacementFailpoint, key: &str) {
        PLACEMENT.enter_blocking(fp.bit(), key, &fp);
    }

    /// Wait until the site guarded by `fp` for `key` is parked in the gate.
    ///
    /// # Panics
    ///
    /// If `fp` was never armed for `key`, or the site is not reached in time.
    pub async fn wait_reached(fp: PlacementFailpoint, key: &str) {
        PLACEMENT.wait_reached(fp.bit(), key, &fp).await;
    }

    /// Wait until `wanted` tasks have entered this keyed gate.
    pub async fn wait_entries_at(fp: PlacementFailpoint, key: &str, wanted: u64) {
        PLACEMENT.wait_entries(fp.bit(), key, wanted, &fp).await;
    }

    /// Tasks that have entered this keyed gate since it was armed.
    #[must_use]
    pub fn entries_at(fp: PlacementFailpoint, key: &str) -> u64 {
        PLACEMENT.entries(fp.bit(), key)
    }

    /// Let the parked site go on, and disarm it.
    pub fn release_gate_at(fp: PlacementFailpoint, key: &str) {
        PLACEMENT.release(fp.bit(), key);
    }

    /// Did `fp` fire for `key` since it was armed? Every gate test asserts
    /// this: a gate nothing entered proves nothing about the window.
    #[must_use]
    pub fn fired_gate_at(fp: PlacementFailpoint, key: &str) -> bool {
        PLACEMENT.fired(fp.bit(), key)
    }
}

#[cfg(any(test, feature = "failpoints"))]
pub use placement_gate_state::{
    arm_gate_at, entries_at, fired_gate_at, gate_at, gate_blocking_at, release_gate_at,
    wait_entries_at, wait_reached,
};

/// Refused connections' answers whose task is alive, by listener key.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) static REFUSAL_ANSWERS_ALIVE: std::sync::Mutex<
    std::collections::BTreeMap<String, usize>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The native loop's feeds that held payload, by listener key: how many, how
/// many grew the parser's buffer, and how many held more than the connection
/// was charged at that moment.
#[cfg(any(test, feature = "failpoints"))]
static NATIVE_PEAKS: std::sync::Mutex<std::collections::BTreeMap<String, (u64, u64, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// One feed on the listener `key`: the read buffer's capacity and the
/// parser's payload buffer before it and after it, against what the
/// connection held. A grown buffer was allocated beside the old one.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn native_feed(key: &str, input: usize, before: usize, after: usize, held: u64) {
    let grew = after > before;
    let peak = (input + after + if grew { before } else { 0 }) as u64;
    let mut peaks = NATIVE_PEAKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = peaks.entry(key.to_owned()).or_default();
    entry.0 += 1;
    entry.1 += u64::from(grew);
    entry.2 += u64::from(peak > held);
}

/// The native listener `key`'s feeds: (with payload, that grew it, held past the charge).
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn native_feeds(key: &str) -> (u64, u64, u64) {
    NATIVE_PEAKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(key)
        .copied()
        .unwrap_or_default()
}

/// Accept errors queued for the listener `key`, as raw OS error codes, and
/// how many accepts it has run: each accept takes the next code, if any,
/// before it reaches the socket.
#[cfg(any(test, feature = "failpoints"))]
static ACCEPT_FAULTS: std::sync::Mutex<
    std::collections::BTreeMap<String, (std::collections::VecDeque<i32>, u64)>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Make the next accepts of the listener `key` fail with these OS errors, in order.
#[cfg(any(test, feature = "failpoints"))]
pub fn inject_accept_errors(key: &str, codes: impl IntoIterator<Item = i32>) {
    let mut faults = ACCEPT_FAULTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    faults.entry(key.to_owned()).or_default().0.extend(codes);
}

/// Per listener: how many failed accepts it has retried, and the OS error
/// of the last one.
#[cfg(any(test, feature = "failpoints"))]
static ACCEPT_RETRIES: std::sync::Mutex<std::collections::BTreeMap<String, (u64, Option<i32>)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Forget the listener `key`'s queued errors and counts.
#[cfg(any(test, feature = "failpoints"))]
pub fn clear_accept_errors(key: &str) {
    ACCEPT_FAULTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(key);
    ACCEPT_RETRIES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(key);
}

/// The listener `key` is retrying after `e`.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn accept_retried(key: &str, e: &std::io::Error) {
    let mut retries = ACCEPT_RETRIES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = retries.entry(key.to_owned()).or_default();
    entry.0 += 1;
    entry.1 = e.raw_os_error();
}

/// Failed accepts the listener `key` has retried, and the OS error of the last.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn accept_retries(key: &str) -> (u64, Option<i32>) {
    ACCEPT_RETRIES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(key)
        .copied()
        .unwrap_or_default()
}

/// One accept on the listener `key`: counted, and failed when an error is queued.
#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn accept_fault(key: &str) -> Option<std::io::Error> {
    let mut faults = ACCEPT_FAULTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = faults.entry(key.to_owned()).or_default();
    entry.1 += 1;
    entry.0.pop_front().map(std::io::Error::from_raw_os_error)
}

/// Accepts the listener `key` has run, failed ones included.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn accept_attempts(key: &str) -> u64 {
    ACCEPT_FAULTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(key)
        .map_or(0, |e| e.1)
}

/// Refused connections' answers alive on the listener `key`.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn refusal_answers_alive(key: &str) -> usize {
    REFUSAL_ANSWERS_ALIVE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(key)
        .copied()
        .unwrap_or(0)
}

#[cfg(any(test, feature = "failpoints"))]
mod search_gate_state {
    use super::SearchFailpoint;
    use super::gate_state::KeyedGate;

    static SEARCH: KeyedGate = KeyedGate::new();

    /// Park the next task that reaches `fp` for the vindex named `key`, until
    /// [`release_search_gate_at`].
    ///
    /// # Panics
    ///
    /// If `fp` is ALREADY armed for `key`; see `KeyedGate::arm`.
    pub fn arm_search_gate_at(fp: SearchFailpoint, key: &str) {
        SEARCH.arm(fp.bit(), key, &fp);
    }

    /// Enter `fp` for `key`: park if armed, return immediately if not.
    ///
    /// # Panics
    ///
    /// If the gate is armed and never released; see `KeyedGate::enter`.
    pub async fn search_gate_at(fp: SearchFailpoint, key: &str) {
        SEARCH.enter(fp.bit(), key, &fp).await;
    }

    /// [`search_gate_at`] for a site that is not async: parks the thread.
    ///
    /// # Panics
    ///
    /// If the gate is armed and never released; see `KeyedGate::enter_blocking`.
    pub fn search_gate_blocking_at(fp: SearchFailpoint, key: &str) {
        SEARCH.enter_blocking(fp.bit(), key, &fp);
    }

    /// Wait until the site guarded by `fp` for `key` is parked in the gate.
    ///
    /// # Panics
    ///
    /// If `fp` was never armed for `key`, or the site is not reached in time.
    pub async fn wait_search_reached(fp: SearchFailpoint, key: &str) {
        SEARCH.wait_reached(fp.bit(), key, &fp).await;
    }

    /// Wait until `wanted` tasks have entered this keyed search gate.
    pub async fn wait_search_entries_at(fp: SearchFailpoint, key: &str, wanted: u64) {
        SEARCH.wait_entries(fp.bit(), key, wanted, &fp).await;
    }

    /// [`wait_search_reached`] for a test with no runtime of its own:
    /// parks the calling thread until the site is entered.
    ///
    /// # Panics
    ///
    /// If the site is not reached within a generous bound.
    pub fn wait_search_reached_blocking(fp: SearchFailpoint, key: &str) {
        let since = std::time::Instant::now();
        while !fired_search_gate_at(fp, key) {
            assert!(
                since.elapsed() < std::time::Duration::from_secs(60),
                "{fp:?} was not reached for '{key}'"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Let the parked site go on, and disarm it.
    pub fn release_search_gate_at(fp: SearchFailpoint, key: &str) {
        SEARCH.release(fp.bit(), key);
    }

    /// [`wait_search_reached`] for a site `task` should reach: `Err` with the
    /// task's output as soon as the task ends without reaching it, so a test
    /// fails on its own assertion instead of waiting out the park bound.
    pub async fn search_reached_or_ended<T: std::fmt::Debug>(
        fp: SearchFailpoint,
        key: &str,
        task: &mut tokio::task::JoinHandle<T>,
    ) -> Result<(), String> {
        let since = std::time::Instant::now();
        loop {
            if SEARCH.fired(fp.bit(), key) {
                return Ok(());
            }
            if task.is_finished() {
                return Err(format!("ended before {fp:?} at '{key}': {:?}", task.await));
            }
            if since.elapsed() > std::time::Duration::from_secs(60) {
                return Err(format!("{fp:?} at '{key}' not reached in 60 s"));
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    /// Did `fp` fire for `key` since it was armed?
    #[must_use]
    pub fn fired_search_gate_at(fp: SearchFailpoint, key: &str) -> bool {
        SEARCH.fired(fp.bit(), key)
    }
}

#[cfg(any(test, feature = "failpoints"))]
pub use search_gate_state::{
    arm_search_gate_at, fired_search_gate_at, release_search_gate_at, search_gate_at,
    search_gate_blocking_at, search_reached_or_ended, wait_search_entries_at, wait_search_reached,
    wait_search_reached_blocking,
};

/// PARK at `$fp` for `$key` while the gate is armed.
///
/// Expands to an `.await`, so the site must be in an async fn. In a build
/// without the failpoints the placement path carries no run-time branch and
/// no await at all.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! gate_at {
    ($fp:expr, $key:expr) => {
        $crate::failpoint::gate_at($fp, $key).await
    };
}

/// The disabled expansion: still names the variant, so a renamed point fails
/// to compile instead of quietly never parking. The key is type-checked and
/// never evaluated: a site on a request path may build it with `format!`.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! gate_at {
    ($fp:expr, $key:expr) => {{
        let _: $crate::failpoint::PlacementFailpoint = $fp;
        if false {
            let _ = &$key;
        }
    }};
}

/// Park the calling THREAD at the gate `$fp` for `$key` if it is armed: for
/// a site that is not async. The production expansion carries no run-time
/// branch and no call.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! gate_blocking_at {
    ($fp:expr, $key:expr) => {
        $crate::failpoint::gate_blocking_at($fp, $key)
    };
}

/// The disabled expansion: still names the variant, so a renamed point fails
/// to compile instead of quietly never parking. The key is type-checked and
/// never evaluated: a site on a request path may build it with `format!`.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! gate_blocking_at {
    ($fp:expr, $key:expr) => {{
        let _: $crate::failpoint::PlacementFailpoint = $fp;
        if false {
            let _ = &$key;
        }
    }};
}

/// Park at the search gate `$fp` for `$key` if it is armed. The production
/// expansion below carries no run-time branch and no await, like [`gate_at!`].
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! search_gate_at {
    ($fp:expr, $key:expr) => {
        $crate::failpoint::search_gate_at($fp, $key).await
    };
}

/// The disabled expansion: still names the variant, so a renamed point fails
/// to compile instead of quietly never parking. The key is type-checked and
/// never evaluated: a site on a request path may build it with `format!`.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! search_gate_at {
    ($fp:expr, $key:expr) => {{
        let _: $crate::failpoint::SearchFailpoint = $fp;
        if false {
            let _ = &$key;
        }
    }};
}

/// Park the calling THREAD at the search gate `$fp` for `$key` if it is
/// armed: for a site that is not async (the walk on the pool thread). The
/// production expansion carries no run-time branch and no call.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! search_gate_blocking_at {
    ($fp:expr, $key:expr) => {
        $crate::failpoint::search_gate_blocking_at($fp, $key)
    };
}

/// The disabled expansion: still names the variant, so a renamed point fails
/// to compile instead of quietly never parking. The key is type-checked and
/// never evaluated: a site on a request path may build it with `format!`.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! search_gate_blocking_at {
    ($fp:expr, $key:expr) => {{
        let _: $crate::failpoint::SearchFailpoint = $fp;
        if false {
            let _ = &$key;
        }
    }};
}

/// Is `$fp` armed for `$key`, as a boolean?
///
/// The admission family's form, shaped like [`fp_ingress!`](crate::fp_ingress) rather than
/// [`fp_at!`](crate::fp_at): an admission site turns the hit into the SAME typed refusal
/// the real condition produces, so the value - not a `return` - is what the
/// caller needs.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! fp_admission {
    ($fp:expr, $key:expr) => {
        $crate::failpoint::armed_admission_at($fp, $key)
    };
}

/// The disabled expansion: still names the variant, so a renamed point fails
/// to compile instead of quietly never firing.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! fp_admission {
    ($fp:expr, $key:expr) => {{
        let _: $crate::failpoint::AdmissionFailpoint = $fp;
        if false {
            let _ = &$key;
        }
        false
    }};
}

/// Is `$fp` armed for `$key`, as a boolean?
///
/// The ingress family's form. Unlike [`fp_at!`](crate::fp_at) it does not `return`: an
/// ingress site has to turn the hit into its own typed refusal, which is the
/// value the caller then handles.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! fp_ingress {
    ($fp:expr, $key:expr) => {
        $crate::failpoint::armed_ingress_at($fp, $key)
    };
}

/// The disabled expansion: still names the variant, so a renamed point fails
/// to compile instead of quietly never firing.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! fp_ingress {
    ($fp:expr, $key:expr) => {{
        let _: $crate::failpoint::IngressFailpoint = $fp;
        if false {
            let _ = &$key;
        }
        false
    }};
}

/// Fail at `$fp` with `$err` when the point is armed.
///
/// Expands to nothing but a type annotation in a build without the failpoints,
/// so the write path is byte-identical to one that never heard of them.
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

/// Fail at `$fp` with `$err` when the point is armed FOR `$key`.
///
/// The keyed form, for a site that does not run on the thread that armed it -
/// anything inside a shard worker. `$key` is the vindex name.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! fp_at {
    ($fp:expr, $key:expr, $err:expr) => {
        if $crate::failpoint::armed_at($fp, $key) {
            return $err;
        }
    };
}

/// The disabled expansion: still names the variant and evaluates nothing.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! fp_at {
    ($fp:expr, $key:expr, $err:expr) => {{
        let _: $crate::failpoint::WriteFailpoint = $fp;
        if false {
            let _ = &$key;
        }
    }};
}

/// [`fp_at!`](crate::fp_at) as a VALUE rather than a `return`, for a post-commit site that
/// has to carry on rather than leave.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! fp_check_at {
    ($fp:expr, $key:expr, $err:expr) => {
        if $crate::failpoint::armed_at($fp, $key) {
            $err
        } else {
            Ok(())
        }
    };
}

/// The disabled expansion: still names the variant.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! fp_check_at {
    ($fp:expr, $key:expr, $err:expr) => {{
        let _: $crate::failpoint::WriteFailpoint = $fp;
        if false {
            let _ = &$key;
        }
        Ok(())
    }};
}

/// Like [`fp!`], but yields the failure as a VALUE rather than returning it.
///
/// For a site that cannot simply leave: the write it guards has already
/// happened, and something has to be undone before the error goes back to the
/// caller. `fp!` expands to a `return`, which is exactly the shape that leaves
/// the mess behind.
#[macro_export]
#[cfg(any(test, feature = "failpoints"))]
macro_rules! fp_check {
    ($fp:expr, $err:expr) => {
        if $crate::failpoint::armed($fp) {
            $err
        } else {
            Ok(())
        }
    };
}

/// The disabled expansion: still names the variant.
#[macro_export]
#[cfg(not(any(test, feature = "failpoints")))]
macro_rules! fp_check {
    ($fp:expr, $err:expr) => {{
        let _: $crate::failpoint::WriteFailpoint = $fp;
        Ok(())
    }};
}

/// The thread each index's placement training last ran on, for a test to
/// tell it from the runtime's.
#[cfg(any(test, feature = "failpoints"))]
static TRAINING_THREADS: std::sync::Mutex<Vec<(String, std::thread::ThreadId)>> =
    std::sync::Mutex::new(Vec::new());

/// Record that `key`'s training runs on this thread.
#[cfg(any(test, feature = "failpoints"))]
pub fn record_training_thread(key: &str) {
    let mut seen = TRAINING_THREADS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    seen.retain(|(k, _)| k != key);
    seen.push((key.to_owned(), std::thread::current().id()));
}

/// The thread `key`'s training last ran on.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn training_thread(key: &str) -> Option<std::thread::ThreadId> {
    TRAINING_THREADS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, t)| *t)
}

/// A converted KV record's write is held under the empty key (it names no
/// index): a test that arms it takes this first, so two never arm it at once.
#[cfg(test)]
pub(crate) static CONVERTED_KV_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// How many times a removal has found admitted work still running, by the
/// backend it removes from (its address while it lives): what a test reads,
/// against a count taken before, to know the removal reached its wait.
#[cfg(any(test, feature = "failpoints"))]
static REMOVAL_WAITS: std::sync::Mutex<std::collections::BTreeMap<usize, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(any(test, feature = "failpoints"))]
pub(crate) fn note_removal_waiting(backend: usize) {
    *REMOVAL_WAITS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(backend)
        .or_default() += 1;
}

/// The count `note_removal_waiting` keeps for `backend`.
#[cfg(any(test, feature = "failpoints"))]
#[must_use]
pub fn removal_waits(backend: usize) -> u64 {
    REMOVAL_WAITS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&backend)
        .copied()
        .unwrap_or(0)
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::{WriteFailpoint, arm, armed, disarm, disarm_all};

    fn guarded(fp: WriteFailpoint) -> Result<&'static str, &'static str> {
        crate::fp!(fp, Err("failed at the failpoint"));
        Ok("wrote")
    }

    /// One test, not two: the mask is per thread, so two tests that arm
    /// points would be checking different masks and neither would say
    /// anything about the other.
    #[test]
    fn points_fire_only_while_armed_and_only_the_one_armed() {
        disarm_all();
        assert_eq!(
            guarded(WriteFailpoint::ReshardDestinationWrite),
            Ok("wrote")
        );

        arm(WriteFailpoint::ReshardDestinationWrite);
        assert_eq!(
            guarded(WriteFailpoint::ReshardDestinationWrite),
            Err("failed at the failpoint")
        );
        // One bit each. A shared flag would pass every test that arms a single
        // point and break the first one that arms two.
        assert!(!armed(WriteFailpoint::ReshardSourceDelete));
        assert!(!armed(WriteFailpoint::OverlapReplicaWrite));
        assert!(!armed(WriteFailpoint::OverwriteOldCopyDelete));

        disarm(WriteFailpoint::ReshardDestinationWrite);
        assert_eq!(
            guarded(WriteFailpoint::ReshardDestinationWrite),
            Ok("wrote")
        );

        arm(WriteFailpoint::OverlapReplicaWrite);
        arm(WriteFailpoint::OverwriteOldCopyDelete);
        assert!(armed(WriteFailpoint::OverlapReplicaWrite));
        assert!(armed(WriteFailpoint::OverwriteOldCopyDelete));
        disarm_all();
        assert!(!armed(WriteFailpoint::OverlapReplicaWrite));
        assert!(!armed(WriteFailpoint::OverwriteOldCopyDelete));
    }

    /// The keyed mask is process-wide, so what keeps two tests apart is the
    /// key. This checks exactly that, plus the fired flag the assertions in
    /// every failpoint test lean on.
    #[test]
    fn a_keyed_point_fires_only_for_the_index_it_was_armed_for() {
        use super::{arm_at, armed_at, disarm_at, fired_at};
        let mine = "failpoint-unit-mine";
        let yours = "failpoint-unit-yours";
        assert!(!armed_at(WriteFailpoint::PayloadPrepare, mine));
        arm_at(WriteFailpoint::PayloadPrepare, mine);
        assert!(!fired_at(WriteFailpoint::PayloadPrepare, mine), "not yet");
        assert!(armed_at(WriteFailpoint::PayloadPrepare, mine));
        assert!(
            fired_at(WriteFailpoint::PayloadPrepare, mine),
            "and now it has: an armed point that never fires proves nothing"
        );
        assert!(
            !armed_at(WriteFailpoint::PayloadPrepare, yours),
            "another index must not be caught by this arming"
        );
        assert!(
            !armed_at(WriteFailpoint::VectorCommit, mine),
            "one bit each"
        );
        disarm_at(WriteFailpoint::PayloadPrepare, mine);
        assert!(!armed_at(WriteFailpoint::PayloadPrepare, mine));
        assert!(
            fired_at(WriteFailpoint::PayloadPrepare, mine),
            "disarming leaves the record of the hit for the assertion that follows"
        );
        // And arming it again, after the disarm, is the ordinary loop.
        arm_at(WriteFailpoint::PayloadPrepare, mine);
        disarm_at(WriteFailpoint::PayloadPrepare, mine);
    }

    /// The isolation rule is "two tests, two names", and nothing but
    /// convention keeps it. This is what makes breaking it loud instead of
    /// making one of the two tests fail for the other one's reason.
    #[test]
    #[should_panic(expected = "sharing a failpoint key")]
    fn arming_a_key_that_is_already_armed_is_refused() {
        use super::arm_at;
        let shared = "failpoint-unit-shared";
        arm_at(WriteFailpoint::VdelBlobDelete, shared);
        arm_at(WriteFailpoint::VdelBlobDelete, shared);
    }

    /// A gate is not a failure: the site must STOP there and go on only when
    /// the test says so. Both halves matter - a gate that never parks makes
    /// the concurrency test it exists for prove nothing, and a gate that
    /// never releases hangs the suite.
    #[tokio::test]
    async fn a_gate_parks_and_releases() {
        use super::{
            PlacementFailpoint, arm_gate_at, fired_gate_at, release_gate_at, wait_reached,
        };
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        const FP: PlacementFailpoint = PlacementFailpoint::OwnerMapPublish;
        let mine = "failpoint-unit-gate-mine";
        let yours = "failpoint-unit-gate-yours";

        // A DISARMED gate is a no-op, and says so.
        assert!(!fired_gate_at(FP, mine));
        crate::gate_at!(FP, mine);
        assert!(!fired_gate_at(FP, mine), "a disarmed gate is not entered");

        arm_gate_at(FP, mine);
        let through = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&through);
        let parked = tokio::spawn(async move {
            crate::gate_at!(FP, mine);
            flag.store(true, Ordering::SeqCst);
        });
        wait_reached(FP, mine).await;
        assert!(
            fired_gate_at(FP, mine),
            "the site was reached, so the gate must record the hit"
        );
        // The whole point: it is still in there.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            !through.load(Ordering::SeqCst),
            "an armed gate must PARK the site, not merely count it"
        );
        // And another index is not caught by this arming.
        crate::gate_at!(FP, yours);
        assert!(!fired_gate_at(FP, yours), "one key each");

        release_gate_at(FP, mine);
        parked.await.unwrap();
        assert!(through.load(Ordering::SeqCst), "released means released");
        assert!(
            fired_gate_at(FP, mine),
            "releasing leaves the record of the hit for the assertion that follows"
        );
        // Released is also disarmed: a second pass does not park again.
        crate::gate_at!(FP, mine);
    }

    /// The entry count is a synchronization fact for tests which must prove
    /// two futures overlapped at one guarded site.  A single `fired` bit
    /// cannot distinguish that from leaving the first future parked while
    /// never polling the second one.
    #[tokio::test]
    async fn a_gate_counts_each_parked_task_before_release() {
        use super::gate_state::KeyedGate;
        use std::sync::Arc;

        let gate = Arc::new(KeyedGate::new());
        let bit = 1;
        let key = "failpoint-unit-two-entries";
        gate.arm(bit, key, &"two entries");

        let first_gate = Arc::clone(&gate);
        let first = tokio::spawn(async move {
            first_gate.enter(bit, key, &"two entries").await;
        });
        gate.wait_reached(bit, key, &"two entries").await;

        let second_gate = Arc::clone(&gate);
        let second = tokio::spawn(async move {
            second_gate.enter(bit, key, &"two entries").await;
        });
        gate.wait_entries(bit, key, 2, &"two entries").await;

        gate.release(bit, key);
        first.await.unwrap();
        second.await.unwrap();
    }

    /// Two families, two registries. Bit 0 of the ingress enum and bit 0 of
    /// the write enum are the same number, so a shared table would make
    /// arming an ingress point fail a shard worker - under the same key, with
    /// no test naming the site that broke.
    #[test]
    fn the_two_failpoint_families_do_not_share_a_table() {
        use super::{
            IngressFailpoint, arm_ingress_at, armed_at, armed_ingress_at, disarm_ingress_at,
            fired_ingress_at,
        };
        let key = "failpoint-unit-families";
        arm_ingress_at(IngressFailpoint::GrowRefusedMidFrame, key);
        assert!(
            !armed_at(WriteFailpoint::ReshardDestinationWrite, key),
            "an ingress arming reached the write family"
        );
        assert!(armed_ingress_at(IngressFailpoint::GrowRefusedMidFrame, key));
        assert!(
            !armed_ingress_at(IngressFailpoint::ReleaseDeferredOnClose, key),
            "one bit each"
        );
        disarm_ingress_at(IngressFailpoint::GrowRefusedMidFrame, key);
        assert!(fired_ingress_at(IngressFailpoint::GrowRefusedMidFrame, key));
    }
}

/// Holds the engine's refusal of the WAL-rename directory sync armed on this
/// thread while it lives, when [`WriteFailpoint::WalRenameDirSync`] is armed
/// for `key`. The engine's points are per thread, and a shard worker runs on
/// its own: this carries the keyed arming of a test across to it. Nothing in
/// a build without the failpoints.
pub struct EngineWalSync {
    armed: bool,
}

impl EngineWalSync {
    #[must_use]
    pub fn enter(key: &str) -> Self {
        #[cfg(any(test, feature = "failpoints"))]
        if armed_at(WriteFailpoint::WalRenameDirSync, key) {
            skeg_vector::failpoint::arm(skeg_vector::failpoint::WriteFailpoint::WalReplaceDirSync);
            return Self { armed: true };
        }
        let _ = key;
        Self { armed: false }
    }
}

impl Drop for EngineWalSync {
    fn drop(&mut self) {
        #[cfg(any(test, feature = "failpoints"))]
        if self.armed {
            skeg_vector::failpoint::disarm(
                skeg_vector::failpoint::WriteFailpoint::WalReplaceDirSync,
            );
        }
        let _ = self.armed;
    }
}
