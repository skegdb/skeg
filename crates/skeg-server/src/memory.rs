// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A memory budget the process enforces, instead of one the kernel enforces
//! for it.
//!
//! Today skeg learns its limit by being killed. The delta grows unbounded
//! with the server's inline auto-flush off, payload caches and routers and
//! quantised tiers are all charged to the same process, and a fold allocates
//! proportionally to the live set on top of everything already resident. The
//! first symptom of crossing the line is SIGKILL: no error to the client, no
//! entry in the log, no clean shutdown, and a WAL to replay on the way back
//! up.
//!
//! What replaces it is ordinary admission control. Before an allocation that
//! is worth counting - a write, a fold, a run merge - the caller reserves the
//! bytes it is about to need. If the reservation would carry the process past
//! its usable limit, the caller is told NO and the client sees an error. A
//! refused write is a bad afternoon; a killed process mid-fold is a bad week.
//!
//! Three deliberate shapes here:
//!
//! The question is HEADROOM, not a limit. Admission asks what is left, and
//! `limit - current` on one cgroup does not answer it: every cgroup from the
//! process's own up to the root applies at once, so the one that runs out
//! first is the one with the least headroom - which is not the one with the
//! smallest limit. A leaf capped at 256 MiB holding 10 MiB looks like 246 MiB
//! of room, but inside a parent capped at 512 MiB that siblings have already
//! filled to 500 MiB, twelve more megabytes end the process.
//!
//! That figure comes from the CGROUP, not from RSS, because the cgroup number
//! is the one the kernel kills on. RSS is what this process thinks it is
//! using; the cgroup also charges page cache for files it mapped. Off Linux
//! there is nothing to read, so the governor runs unlimited and says so,
//! which is honest, and is one more reason the Linux gate is a release
//! blocker rather than a nicety.
//!
//! And it arrives through an injectable [`MemorySource`] rather than being
//! read directly. A budget test that works by really allocating gigabytes is
//! a test nobody runs, which is a guard that guards nothing - the same lesson
//! the `#[ignore]` tests taught. Behind a trait the rejection path runs
//! deterministically, in milliseconds, at any limit.

pub use skeg_platform::Headroom;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// 64 MiB: the floor for headroom, and the smallest reserve worth having.
const MIN_RESERVE: u64 = 64 * 1024 * 1024;
/// A tenth of the limit, when that is larger than the floor.
const RESERVE_DIVISOR: u64 = 10;

/// Where the governor learns what is being used, and what the ceiling is.
///
/// Behind a trait so the rejection path can be driven deterministically.
pub trait MemorySource: std::fmt::Debug + Send + Sync + 'static {
    /// How much room is left, and when there is no number, why.
    ///
    /// Headroom, not a limit. Admission asks what is LEFT, and
    /// `limit - current` on one cgroup does not answer it: every cgroup from
    /// the process's own to the root applies at once, and the one that runs
    /// out first is the one with the least room - not the one with the
    /// smallest limit. A leaf at 256 MiB holding 10 MiB looks like 246 MiB of
    /// room, but inside a parent at 512 MiB that siblings have filled to
    /// 500 MiB, twelve more megabytes end the process.
    ///
    /// Three states, not two. `Unlimited` and `Unknown` are opposites, and an
    /// `Option` that collapses them lets an unreadable `memory.current`
    /// silently switch the governor off - the placebo it exists to prevent,
    /// coming back through a different door.
    fn headroom(&self) -> Headroom;

    /// Whether [`Self::headroom`] falls as this process's heap grows, so that
    /// heap already in use is out of it. `false` for a fixed figure.
    fn sees_usage(&self) -> bool {
        false
    }

    /// The most file cache that fits beside what is in use, read now; `None`
    /// when nothing limits it.
    fn file_room(&self) -> Option<u64> {
        None
    }

    /// Read again now, dropping any answer kept from before.
    fn refresh(&self) {}
}

/// The real one: whatever the platform can actually observe.
#[derive(Debug)]
pub struct PlatformMemory;

impl MemorySource for PlatformMemory {
    fn headroom(&self) -> Headroom {
        skeg_platform::memory_status().available
    }

    fn file_room(&self) -> Option<u64> {
        skeg_platform::memory_status().file_room
    }

    fn sees_usage(&self) -> bool {
        true
    }
}

/// A source read at most once per `ttl`, serving the last answer in between.
///
/// The real source walks the cgroup chain, reading `/proc/self/cgroup` and two
/// files per level, on EVERY call. Admission happens per write, so consulting
/// it directly would put several file reads on the hot path - which the plan
/// forbids in the same breath as it asks for admission control, and rightly:
/// a governor that costs more than the work it admits is not a governor.
///
/// The staleness this buys is bounded and paid for. Within one window the
/// budget can be over-admitted by whatever arrives in it, which is why the
/// governor holds a reserve back: the window is small, the reserve is not.
/// Outstanding reservations are NOT stale - they are atomic - so a burst
/// inside one window is still counted against itself.
#[derive(Debug)]
pub struct CachedMemory {
    inner: Arc<dyn MemorySource>,
    ttl: Duration,
    /// `Mutex` and not a lock-free cell: the value is two words and the
    /// contention window is a clock read. A racing pair may both refresh,
    /// which costs a duplicate read and never a wrong answer.
    last: Mutex<(Instant, Headroom)>,
}

impl CachedMemory {
    #[must_use]
    pub fn new(inner: Arc<dyn MemorySource>, ttl: Duration) -> Self {
        let now = inner.headroom();
        Self {
            inner,
            ttl,
            last: Mutex::new((Instant::now(), now)),
        }
    }
}

impl MemorySource for CachedMemory {
    fn headroom(&self) -> Headroom {
        let mut guard = self.last.lock();
        if guard.0.elapsed() >= self.ttl {
            *guard = (Instant::now(), self.inner.headroom());
        }
        guard.1
    }

    fn sees_usage(&self) -> bool {
        self.inner.sees_usage()
    }

    fn file_room(&self) -> Option<u64> {
        self.inner.file_room()
    }

    fn refresh(&self) {
        let mut guard = self.last.lock();
        *guard = (Instant::now(), self.inner.headroom());
    }
}

/// Why a reservation was refused. Both variants are reported to the client
/// with their numbers, because "out of memory" without them is untriageable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryRejected {
    /// The reservation would consume more than the headroom left.
    NoHeadroom {
        /// Already promised to other callers and not yet allocated.
        reserved: u64,
        requested: u64,
        /// Headroom on the tightest cgroup, less the reserve held back.
        usable: u64,
    },
    /// The budget cannot be established: a cgroup limit applies but the room
    /// left could not be computed, and no operator override was configured.
    ///
    /// Fail-CLOSED, and deliberately. The alternative is to admit everything
    /// whenever accounting is momentarily unreadable, which turns the governor
    /// off exactly when it cannot see - and an operator who prefers to run
    /// without one can say so with `SKEG_MEMORY_LIMIT_BYTES`.
    Unknown,
    /// The request is so large that adding it overflows. A caller computing a
    /// size from wire input can produce this, so it is refused rather than
    /// wrapped - a wrapped total is a reservation that always succeeds.
    ArithmeticOverflow { requested: u64 },
}

impl std::fmt::Display for MemoryRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoHeadroom {
                reserved,
                requested,
                usable,
            } => write!(
                f,
                "memory budget: reserved={reserved} requested={requested} \
                 usable={usable}"
            ),
            Self::Unknown => write!(
                f,
                "memory budget: this process is under a cgroup limit whose \
                 headroom cannot be read; set SKEG_MEMORY_LIMIT_BYTES to run \
                 without one"
            ),
            Self::ArithmeticOverflow { requested } => {
                write!(f, "memory budget: requested={requested} overflows")
            }
        }
    }
}

impl std::error::Error for MemoryRejected {}

/// The operator's own ceiling on headroom, when they set one.
///
/// Named for what it IS. It was `explicit_limit` and was compared against
/// headroom, which is not the same quantity: a process already holding
/// 800 MiB under a configured "limit" of 1 GiB would be granted almost
/// another gigabyte. A total is not a remainder.
///
/// The cgroup stays a ceiling regardless. Configuration can only ever make
/// the budget SMALLER: the kernel does not consult it.
fn effective_headroom(explicit: Option<u64>, cgroup: Headroom) -> Result<Option<u64>, ()> {
    match (explicit, cgroup) {
        // Configured and measured: the tighter of the two.
        (Some(e), Headroom::Known(k)) => Ok(Some(e.min(k))),
        // Configured, and nothing measured to be tightened against. This is
        // also how an operator deliberately runs without cgroup accounting.
        (Some(e), _) => Ok(Some(e)),
        (None, Headroom::Known(k)) => Ok(Some(k)),
        // Nothing caps this process anywhere: no budget to enforce.
        (None, Headroom::Unlimited) => Ok(None),
        // A limit applies but its headroom is unreadable, and nobody said what
        // to do about it. Refusing is the only answer that does not quietly
        // disable the governor at the moment it stops being able to see.
        (None, Headroom::Unknown) => Err(()),
    }
}

/// Headroom held back from the budget: the allocations too small or too hot
/// to be worth reserving individually, plus what the allocator has not
/// returned to the OS yet.
fn default_reserve(limit: u64) -> u64 {
    MIN_RESERVE.max(limit / RESERVE_DIVISOR)
}

/// The reserve held back from `known`, the headroom known now: the one named,
/// or the default. One rule for the governor and for the checks made before it
/// exists, so `config check` and the start cannot disagree.
#[must_use]
pub fn effective_reserve(explicit: Option<u64>, known: Option<u64>) -> u64 {
    match (explicit, known) {
        (Some(r), _) => r,
        (None, Some(l)) => default_reserve(l),
        (None, None) => MIN_RESERVE,
    }
}

/// How long a cgroup reading is reused.
///
/// Sized against the reserve it can overshoot, not picked round. At the
/// fastest ingest measured - about 8,500 rows/s - a hundred milliseconds
/// admits some 850 rows, which at 1024 dimensions is 3.4 MiB. The smallest
/// reserve is 64 MiB, so the worst stale window spends about five per cent of
/// the margin held back for exactly this.
pub const MEMORY_CACHE_TTL: Duration = Duration::from_millis(100);

/// The smallest rise in heap in use worth reading the headroom again for.
const LAND_STEP: u64 = 1 << 20;

/// What the governor has to offer, in the same three states the platform
/// reports and for the same reason: `Unlimited` and `Unreadable` are opposites,
/// and an `Option` that collapses them lets an unreadable ceiling look like no
/// ceiling. `Result<Option<u64>, ()>` said it too, in a shape nobody reads
/// twice the same way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Budget {
    /// A ceiling applies and this much is on offer, the reserve already taken
    /// out.
    Room(u64),
    /// No ceiling applies: nothing to be killed for.
    Unlimited,
    /// A ceiling applies and the room left could not be read. A refusal, not a
    /// licence.
    Unreadable,
}

/// Admission control over a single process-wide budget.
#[derive(Debug)]
pub struct MemoryGovernor {
    source: Arc<dyn MemorySource>,
    /// An operator's ceiling on headroom, if any. NOT a cached cgroup reading:
    /// headroom moves with every allocation this process and its cgroup
    /// siblings make, and a governor holding the number it saw at startup
    /// keeps admitting against memory a sibling has since taken.
    explicit: Option<u64>,
    reserve: u64,
    /// Bytes promised to callers but not yet charged to the cgroup, so not yet
    /// reflected in the headroom the source reports. Without this, N
    /// concurrent reservations all read the same figure and all succeed - the
    /// classic overbooking race.
    outstanding: AtomicU64,
    /// The part of `outstanding` that is heap in use and already out of the
    /// source's headroom. Raised after `outstanding` and lowered before it, so
    /// it never exceeds what it is part of.
    landed: AtomicU64,
    /// The most `outstanding` ever reached: what a bounded job is judged by.
    peak: AtomicU64,
    /// What a subsystem keeps on this governor for the governor's life; see
    /// [`MemoryGovernor::scope`].
    scope: parking_lot::Mutex<Scope>,
}

/// A governor's scope: the runtime its standing work runs on, bound once,
/// and that work's state, made once. Neither is ever replaced.
#[derive(Default)]
pub(crate) struct Scope {
    pub(crate) owner: Option<tokio::runtime::Handle>,
    pub(crate) state: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// The owner runtime was found gone before the state was made: no state
    /// is ever made.
    pub(crate) gone: bool,
}

impl std::fmt::Debug for Scope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scope")
            .field("owner", &self.owner.is_some())
            .field("state", &self.state.is_some())
            .field("gone", &self.gone)
            .finish()
    }
}

impl MemoryGovernor {
    #[cfg(test)]
    pub(crate) fn unlimited_for_tests() -> Arc<Self> {
        #[derive(Debug)]
        struct Unlimited;
        impl MemorySource for Unlimited {
            fn headroom(&self) -> Headroom {
                Headroom::Unlimited
            }
        }
        Arc::new(Self::new(Arc::new(Unlimited), None, Some(0)).expect("unlimited governor"))
    }

    /// Build from an operator's headroom ceiling and a source.
    ///
    /// # Errors
    /// Refuses when the reserve is not smaller than the budget: one whose
    /// headroom exceeds it has no usable space at all and would reject every
    /// request while looking configured.
    pub fn new(
        source: Arc<dyn MemorySource>,
        explicit_headroom: Option<u64>,
        explicit_reserve: Option<u64>,
    ) -> Result<Self, String> {
        let explicit = explicit_headroom.filter(|v| *v > 0);
        // Sized once, from whatever is known now: the reserve is a
        // configuration choice, not a live measurement.
        let known_now = effective_headroom(explicit, source.headroom()).unwrap_or(None);
        let reserve = effective_reserve(explicit_reserve, known_now);
        if let Some(l) = known_now
            && reserve >= l
        {
            return Err(format!(
                "memory reserve {reserve} is not smaller than the budget {l}: \
                 it would reject every request"
            ));
        }
        Ok(Self {
            source,
            explicit,
            reserve,
            outstanding: AtomicU64::new(0),
            landed: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            scope: parking_lot::Mutex::new(Scope::default()),
        })
    }

    /// The one an operator gets: the platform, cached, under the ceiling and
    /// reserve the configuration resolved (`memory.limit_bytes`,
    /// `memory.reserve_bytes`). `None` is no opinion; the values are already
    /// checked, so nothing here reads or parses the environment.
    ///
    /// # Errors
    /// Propagates [`MemoryGovernor::new`].
    pub fn platform(limit: Option<u64>, reserve: Option<u64>) -> Result<Self, String> {
        Self::new(
            Arc::new(CachedMemory::new(
                Arc::new(PlatformMemory),
                MEMORY_CACHE_TTL,
            )),
            limit,
            reserve,
        )
    }

    /// Headroom the governor will hand out: what is left, less the reserve.
    ///
    /// `Ok(None)` means no budget applies. `Err(())` means one does and its
    /// size is unreadable, which is a refusal, not a licence.
    fn usable(&self) -> Result<Option<u64>, ()> {
        Ok(effective_headroom(self.explicit, self.source.headroom())?
            .map(|l| l.saturating_sub(self.reserve)))
    }

    /// The margin held back, so an operator can see how much of the ceiling is
    /// deliberately not for sale.
    pub fn reserve_bytes(&self) -> u64 {
        self.reserve
    }

    /// What the governor believes right now.
    ///
    /// Reported, not just enforced. A budget nobody can read is the same
    /// problem as a governor nobody asks: the operator finds out from the
    /// refusals, or from the OOM.
    pub fn budget(&self) -> Budget {
        match self.usable() {
            Ok(Some(room)) => Budget::Room(room),
            Ok(None) => Budget::Unlimited,
            Err(()) => Budget::Unreadable,
        }
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.outstanding.load(Ordering::Acquire)
    }

    /// The most promised at once since this governor was made, or since
    /// [`Self::reset_peak`].
    pub fn peak_reserved_bytes(&self) -> u64 {
        self.peak.load(Ordering::Acquire)
    }

    /// Raise the peak to at least `bytes`: an enclosing window's, given back
    /// when an inner one ends.
    pub fn raise_peak(&self, bytes: u64) {
        self.peak.fetch_max(bytes, Ordering::AcqRel);
    }

    /// Read the headroom again now, not when the kept reading expires.
    pub(crate) fn refresh(&self) {
        self.source.refresh();
    }

    /// Start a window: the peak follows what is promised from now.
    pub fn reset_peak(&self) {
        self.peak
            .store(self.outstanding.load(Ordering::Acquire), Ordering::Release);
    }

    /// What reserving `bytes` would answer, promising nothing.
    pub(crate) fn has_room(&self, bytes: u64) -> Result<(), MemoryRejected> {
        let usable = match self.usable() {
            Ok(Some(usable)) => usable,
            Ok(None) => return Ok(()),
            Err(()) => return Err(MemoryRejected::Unknown),
        };
        let held = self.outstanding.load(Ordering::Acquire);
        let (excess, counted, usable) = self.past(held.saturating_add(bytes), usable, self.reserve);
        if excess == 0 {
            return Ok(());
        }
        Err(MemoryRejected::NoHeadroom {
            reserved: counted.saturating_sub(bytes),
            requested: bytes,
            usable,
        })
    }

    /// Whether a job that takes `heap` can keep `files` bytes of file cache
    /// beside it, or all but an eighth: a graph build over 90,000 rows ended
    /// with that much missing, and with a quarter missing it did not. The
    /// reserve is not held back: cache gives way to heap.
    pub(crate) fn keeps_cached(&self, heap: u64, files: u64) -> bool {
        self.source
            .file_room()
            .is_none_or(|room| room >= heap.saturating_add(files - files / 8))
    }

    /// How far `bytes` more would be past the budget.
    pub(crate) fn excess(&self, bytes: u64) -> Result<u64, MemoryRejected> {
        match self.has_room(bytes) {
            Ok(()) => Ok(0),
            Err(MemoryRejected::NoHeadroom {
                reserved,
                requested,
                usable,
            }) => Ok(reserved.saturating_add(requested).saturating_sub(usable)),
            Err(e) => Err(e),
        }
    }

    /// Reserve `bytes`, or say why not.
    ///
    /// The compare-exchange loop is the whole point: two callers that both
    /// read the headroom before either allocates would both be admitted, and
    /// the SUM of their allocations is what kills the process. Only one wins
    /// the exchange; the other retries against the new total.
    pub fn try_reserve(self: &Arc<Self>, bytes: u64) -> Result<MemoryReservation, MemoryRejected> {
        self.reserve_past(bytes, self.reserve)
    }

    /// [`Self::try_reserve`] for a small job that ends with less memory in use
    /// than it found: it may take up to half of the reserve kept from a measured
    /// headroom. Writes stop at the room such a job needs, but there memory
    /// nobody promised can still grow past that point, and then only the job
    /// could bring it back. An operator's ceiling counts promises alone.
    pub(crate) fn try_reserve_to_free(
        self: &Arc<Self>,
        bytes: u64,
    ) -> Result<MemoryReservation, MemoryRejected> {
        self.reserve_past(bytes, self.reserve.div_ceil(2))
    }

    /// [`Self::try_reserve`] for a long job that can be done in parts. Its
    /// promise stays whole while it takes the memory, so under a measured
    /// headroom the job counts twice at its peak: it starts only where that
    /// still leaves room for requests. An operator's ceiling counts it once.
    pub(crate) fn try_reserve_long(
        self: &Arc<Self>,
        bytes: u64,
    ) -> Result<MemoryReservation, MemoryRejected> {
        if self.source.sees_usage()
            && let (Headroom::Known(k), landed) = self.measured()
        {
            let usable = k.saturating_sub(self.reserve);
            let held = self.outstanding.load(Ordering::Acquire);
            let promised = held.saturating_sub(landed);
            if promised.saturating_add(bytes.saturating_mul(2)) > usable {
                return Err(MemoryRejected::NoHeadroom {
                    reserved: promised,
                    requested: bytes,
                    usable,
                });
            }
        }
        self.try_reserve(bytes)
    }

    fn reserve_past(
        self: &Arc<Self>,
        bytes: u64,
        margin: u64,
    ) -> Result<MemoryReservation, MemoryRejected> {
        self.try_claim(bytes, margin)?;
        Ok(MemoryReservation {
            governor: Arc::clone(self),
            bytes,
            landed: 0,
        })
    }

    /// Charge `bytes` for the governor's whole life: admitted as a
    /// reservation is, given back only if what it pays for is not kept, and
    /// owned by no [`MemoryReservation`] - so what it pays for holds no
    /// reference to the governor.
    pub(crate) fn charge_standing(&self, bytes: u64) -> Result<(), MemoryRejected> {
        self.try_claim(bytes, self.reserve)
    }

    /// Give back a standing charge whose memory is already freed.
    pub(crate) fn release_standing(&self, bytes: u64) {
        self.outstanding.fetch_sub(bytes, Ordering::AcqRel);
        self.watched(bytes, -1);
    }

    /// This governor's scope, locked: bind its owner runtime, or make its
    /// state, once.
    pub(crate) fn scope(&self) -> parking_lot::MutexGuard<'_, Scope> {
        self.scope.lock()
    }

    /// A promise for heap already resident: see
    /// [`MemoryReservation::reconcile_resident`].
    pub(crate) fn charge_resident(self: &Arc<Self>, bytes: u64) -> MemoryReservation {
        let mut held = MemoryReservation {
            governor: Arc::clone(self),
            bytes: 0,
            landed: 0,
        };
        held.reconcile_resident(bytes);
        held
    }

    /// Add a promise to the governor without creating a second RAII owner.
    /// [`MemoryReservation::resize`] uses this to grow an existing promise:
    /// creating a temporary reservation and dropping it again would either
    /// double-account the promise or leave a gap between release and retry.
    /// A test's process watch follows this governor's credit; nothing in
    /// any other build.
    #[inline]
    fn watched(&self, bytes: u64, sign: i64) {
        #[cfg(test)]
        crate::counting_allocator::credit_moved(
            self,
            sign * i64::try_from(bytes).unwrap_or(i64::MAX),
        );
        #[cfg(not(test))]
        let _ = (bytes, sign);
    }

    /// How far `held` in all is past the budget, and the figures that say so:
    /// `(excess, held, usable)`.
    ///
    /// `margin` is what is held back of a measured headroom; an operator's
    /// ceiling always keeps the whole reserve.
    ///
    /// Headroom that falls with usage is compared with what is promised and
    /// not in use yet; an operator's ceiling, which does not fall, with all
    /// that is held.
    fn past(&self, held: u64, usable: u64, margin: u64) -> (u64, u64, u64) {
        if !self.source.sees_usage() {
            return (held.saturating_sub(usable), held, usable);
        }
        let (headroom, landed) = self.measured();
        let measured = match headroom {
            Headroom::Known(k) => k.saturating_sub(margin),
            Headroom::Unlimited | Headroom::Unknown => u64::MAX,
        };
        let ceiling = self
            .explicit
            .map_or(u64::MAX, |e| e.saturating_sub(self.reserve));
        let promised = held.saturating_sub(landed);
        let by_measure = (promised.saturating_sub(measured), promised, measured);
        by_measure.max((held.saturating_sub(ceiling), held, ceiling))
    }

    /// The headroom, and the heap in use the promises may leave out against it:
    /// the less of what had landed before the reading and after. Heap that
    /// lands or leaves meanwhile may be on either side of the reading.
    fn measured(&self) -> (Headroom, u64) {
        let before = self.landed.load(Ordering::Acquire);
        let headroom = self.source.headroom();
        (headroom, before.min(self.landed.load(Ordering::Acquire)))
    }

    fn try_claim(&self, bytes: u64, margin: u64) -> Result<(), MemoryRejected> {
        let usable = match self.usable() {
            Ok(Some(u)) => u,
            // No budget applies: still tracked, so the counters report
            // something true and a limit can be applied later.
            Ok(None) => {
                let mut held = self.outstanding.load(Ordering::Acquire);
                loop {
                    let wanted = held
                        .checked_add(bytes)
                        .ok_or(MemoryRejected::ArithmeticOverflow { requested: bytes })?;
                    match self.outstanding.compare_exchange_weak(
                        held,
                        wanted,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            self.peak.fetch_max(wanted, Ordering::AcqRel);
                            self.watched(bytes, 1);
                            return Ok(());
                        }
                        Err(actual) => held = actual,
                    }
                }
            }
            Err(()) => return Err(MemoryRejected::Unknown),
        };
        let mut held = self.outstanding.load(Ordering::Acquire);
        loop {
            let wanted = held
                .checked_add(bytes)
                .ok_or(MemoryRejected::ArithmeticOverflow { requested: bytes })?;
            let (excess, counted, usable) = self.past(wanted, usable, margin);
            if excess > 0 {
                return Err(MemoryRejected::NoHeadroom {
                    reserved: counted.saturating_sub(bytes),
                    requested: bytes,
                    usable,
                });
            }
            match self.outstanding.compare_exchange_weak(
                held,
                wanted,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak.fetch_max(wanted, Ordering::AcqRel);
                    self.watched(bytes, 1);
                    return Ok(());
                }
                Err(actual) => held = actual,
            }
        }
    }
}

/// A reservation, released when dropped.
///
/// Dropping releases only the PROMISE. Whether the memory itself came back is
/// a separate question, answered by the cgroup's own headroom on the next
/// reservation - which is why a fold that really did grow the heap does not
/// get its budget back just because its job object went away.
/// The governor reports its own gauges, pulled at dump time.
///
/// The alternative is to read the governor by hand in one handler and format
/// the lines there, which leaves `/metrics` - the surface an operator
/// actually scrapes - unable to see the budget at all. Nothing on the reserve
/// path is involved; this is a reader.
impl skeg_telemetry::GaugeSource for MemoryGovernor {
    fn sample(&self, out: &mut Vec<skeg_telemetry::GaugeSample>) {
        use skeg_telemetry::GaugeSample as S;
        // A STATE SET: all three series, every time, exactly one at 1.
        //
        // Emitting only the state that is true goes wrong in two ways in
        // production: an alert on "the budget went unreadable" can only be
        // written with `absent()`, and after a transition the series that WAS
        // true keeps its last value until it goes stale, so a dashboard shows
        // two states at once.
        let budget = self.budget();
        for (labels, matches) in [
            ("state=\"known\"", matches!(budget, Budget::Room(_))),
            ("state=\"unlimited\"", matches!(budget, Budget::Unlimited)),
            ("state=\"unknown\"", matches!(budget, Budget::Unreadable)),
        ] {
            out.push(S::labelled(
                "skeg_memory_budget_state",
                labels,
                u64::from(matches),
            ));
        }
        // ABSENT when nobody could read it. Publishing 0 for a headroom that
        // could not be read says "no room left", which is a different fact
        // and the one an operator would page on.
        if let Budget::Room(usable) = budget {
            out.push(S::new("skeg_memory_headroom_bytes", usable));
        }
        out.push(S::new("skeg_memory_reserved_bytes", self.reserved_bytes()));
        out.push(S::new("skeg_memory_reserve_bytes", self.reserve_bytes()));
    }
}

impl MemoryGovernor {
    /// Publish this governor's gauges on both telemetry surfaces.
    ///
    /// Called once where the `Arc` is made. Keyed, so a process that opens
    /// several shard sets - every integration test does - ends with one
    /// governor reporting rather than one series per shard set ever opened.
    pub fn register_metrics(self: &Arc<Self>) {
        skeg_telemetry::register_gauge_source(
            "skeg-server::memory",
            Arc::downgrade(self) as std::sync::Weak<dyn skeg_telemetry::GaugeSource>,
        );
    }
}

#[derive(Debug)]
pub struct MemoryReservation {
    governor: Arc<MemoryGovernor>,
    bytes: u64,
    /// How much of `bytes` this promise put in the governor's `landed`.
    landed: u64,
}

impl MemoryReservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Whether this promise was made by `governor`, not by another one
    /// with the same limits.
    #[must_use]
    pub fn is_of(&self, governor: &Arc<MemoryGovernor>) -> bool {
        Arc::ptr_eq(&self.governor, governor)
    }

    /// The governor this promise was made on, for a test that reads what it
    /// holds at a given moment.
    #[cfg(test)]
    pub(crate) fn governor(&self) -> &Arc<MemoryGovernor> {
        &self.governor
    }

    /// Change this reservation without a release/reacquire window.
    ///
    /// Shrinking cannot be refused: it atomically returns the difference.
    /// Growing first claims just the difference and changes this owner's
    /// accounting only after that claim succeeds.
    pub fn resize(&mut self, bytes: u64) -> Result<(), MemoryRejected> {
        if bytes <= self.bytes {
            self.unland_past(bytes);
            self.governor
                .outstanding
                .fetch_sub(self.bytes - bytes, Ordering::AcqRel);
            self.governor.watched(self.bytes - bytes, -1);
            self.bytes = bytes;
            return Ok(());
        }
        self.governor
            .try_claim(bytes - self.bytes, self.governor.reserve)?;
        self.bytes = bytes;
        Ok(())
    }
}

impl MemoryReservation {
    /// Charge heap that is ALREADY resident, whether or not the budget has
    /// room for it: this is accounting, not admission. An index loaded or a
    /// maintenance result installed is memory the process holds; a promise
    /// that left it out would hand those bytes to the next admission as room.
    /// Past the budget the excess is counted, and every [`try_reserve`] and
    /// growing [`resize`] after it is refused until the promises fall back
    /// under. Never the way to admit an allocation that has not happened.
    ///
    /// [`try_reserve`]: MemoryGovernor::try_reserve
    /// [`resize`]: Self::resize
    pub(crate) fn reconcile_resident(&mut self, bytes: u64) {
        if bytes <= self.bytes {
            let _shrink_cannot_refuse = self.resize(bytes);
            self.land(bytes);
            return;
        }
        let grow = bytes - self.bytes;
        let held = self.governor.outstanding.fetch_add(grow, Ordering::AcqRel) + grow;
        self.governor.peak.fetch_max(held, Ordering::AcqRel);
        self.governor.watched(grow, 1);
        self.bytes = bytes;
        self.land(bytes);
        if let Ok(Some(usable)) = self.governor.usable()
            && let (excess @ 1.., held, usable) =
                self.governor.past(held, usable, self.governor.reserve)
        {
            let excess = excess.min(grow);
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::MemoryResidentOverBudget);
            skeg_telemetry::add_counter(
                skeg_telemetry::Counter::MemoryResidentOverBudgetBytes,
                excess,
            );
            tracing::warn!(
                reserved = held,
                usable,
                excess,
                "resident heap charged past the memory budget: admissions are \
                 refused until it falls back under"
            );
        }
    }

    /// Say that `in_use` bytes of this promise are heap already in use.
    ///
    /// The headroom is read again first, so memory leaves the promises only
    /// once a reading has it: how late the kernel's figure is cannot admit
    /// the same bytes twice. A rise below [`LAND_STEP`] waits for the next
    /// one, since each costs that reading; a fall is applied at once.
    pub(crate) fn land(&mut self, in_use: u64) {
        let in_use = in_use.min(self.bytes);
        self.unland_past(in_use);
        if in_use - self.landed < LAND_STEP {
            return;
        }
        self.governor.source.refresh();
        self.governor
            .landed
            .fetch_add(in_use - self.landed, Ordering::AcqRel);
        self.landed = in_use;
    }

    /// Lower what this promise has landed to at most `bytes`.
    fn unland_past(&mut self, bytes: u64) {
        let over = self.landed.saturating_sub(bytes);
        self.governor.landed.fetch_sub(over, Ordering::AcqRel);
        self.landed -= over;
    }

    /// Take `other`'s promise into this one, without a release/reacquire
    /// window: the total promised does not change. `Err` hands `other` back
    /// when it is another governor's.
    pub fn merge(&mut self, mut other: Self) -> Result<(), Self> {
        if !Arc::ptr_eq(&self.governor, &other.governor) {
            return Err(other);
        }
        self.bytes += std::mem::take(&mut other.bytes);
        self.landed += std::mem::take(&mut other.landed);
        Ok(())
    }

    /// Hand `bytes` of this promise to a new owner, or `None` if this one
    /// holds less. The total promised does not change.
    #[must_use]
    pub fn split(&mut self, bytes: u64) -> Option<Self> {
        let left = self.bytes.checked_sub(bytes)?;
        self.unland_past(left);
        self.bytes = left;
        Some(Self {
            governor: Arc::clone(&self.governor),
            bytes,
            landed: 0,
        })
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.unland_past(0);
        self.governor
            .outstanding
            .fetch_sub(self.bytes, Ordering::AcqRel);
        self.governor.watched(self.bytes, -1);
    }
}

#[cfg(test)]
mod tests {
    // A note paid for twice: a `MemoryReservation` released at the end of the
    // statement that produced it holds nothing. `assert!(g.try_reserve(n)
    // .is_ok())` therefore leaves the budget empty, and any assertion after it
    // about the budget being full passes while testing nothing. Bind it.
    use super::*;

    #[derive(Debug)]
    struct Fake(Headroom);

    impl MemorySource for Fake {
        fn headroom(&self) -> Headroom {
            self.0
        }
    }

    /// Counts how often the source underneath was actually asked.
    #[derive(Debug)]
    struct Counting(AtomicU64, Headroom);

    impl MemorySource for Counting {
        fn headroom(&self) -> Headroom {
            self.0.fetch_add(1, Ordering::AcqRel);
            self.1
        }
    }

    #[test]
    fn the_cache_asks_the_source_once_per_window() {
        // The real source reads several files per call and admission runs per
        // write. Without this the governor would cost more than the work.
        let src = Arc::new(Counting(AtomicU64::new(0), Headroom::Known(1_000)));
        let cache = CachedMemory::new(src.clone(), Duration::from_secs(3600));
        // One read at construction, so the first answer is never a guess.
        assert_eq!(src.0.load(Ordering::Acquire), 1);
        for _ in 0..1_000 {
            assert_eq!(cache.headroom(), Headroom::Known(1_000));
        }
        assert_eq!(
            src.0.load(Ordering::Acquire),
            1,
            "a thousand admissions asked the cgroup more than once"
        );
    }

    #[test]
    fn the_cache_refreshes_after_its_window() {
        let src = Arc::new(Counting(AtomicU64::new(0), Headroom::Known(1_000)));
        let cache = CachedMemory::new(src.clone(), Duration::ZERO);
        cache.headroom();
        cache.headroom();
        assert!(
            src.0.load(Ordering::Acquire) >= 3,
            "a zero window must not freeze the answer forever"
        );
    }

    #[test]
    fn the_cache_does_not_turn_unknown_into_a_number() {
        // Unknown is a refusal. A cache that smoothed it into the last known
        // value would switch the governor off exactly when it cannot see.
        let src = Arc::new(Counting(AtomicU64::new(0), Headroom::Unknown));
        let cache = CachedMemory::new(src, Duration::from_secs(3600));
        assert_eq!(cache.headroom(), Headroom::Unknown);
    }

    fn gov(h: Headroom, reserve: u64) -> Arc<MemoryGovernor> {
        Arc::new(MemoryGovernor::new(Arc::new(Fake(h)), None, Some(reserve)).unwrap())
    }

    // ---- what the three states mean ----

    #[test]
    fn unknown_headroom_refuses_rather_than_admitting_everything() {
        // The fail-open this exists to close: a cgroup limit applies, its
        // usage is momentarily unreadable, and admitting everything would
        // switch the governor off precisely when it cannot see. `Unlimited`
        // and `Unknown` are opposites, and collapsing them into one `None`
        // let the second behave like the first.
        let g = gov(Headroom::Unknown, 0);
        assert_eq!(g.try_reserve(1).unwrap_err(), MemoryRejected::Unknown);
    }

    #[test]
    fn unlimited_admits_everything_and_still_counts_it() {
        // No cgroup caps this process, so there is no budget to enforce - a
        // different situation from not being able to read one.
        let g = gov(Headroom::Unlimited, 0);
        let _r = g.try_reserve(u64::MAX / 2).unwrap();
        assert_eq!(g.reserved_bytes(), u64::MAX / 2);
    }

    #[test]
    fn unlimited_tracking_refuses_an_arithmetic_wrap() {
        let g = gov(Headroom::Unlimited, 0);
        let _held = g.try_reserve(u64::MAX).unwrap();
        assert!(matches!(
            g.try_reserve(1),
            Err(MemoryRejected::ArithmeticOverflow { requested: 1 })
        ));
        assert_eq!(g.reserved_bytes(), u64::MAX);
    }

    #[test]
    fn resizing_a_reservation_is_exact_and_a_failed_growth_keeps_the_old_size() {
        let g = gov(Headroom::Known(10), 0);
        let mut held = g.try_reserve(4).unwrap();
        held.resize(7).unwrap();
        assert_eq!(held.bytes(), 7);
        assert_eq!(g.reserved_bytes(), 7, "growth charged only its delta");

        let refused = held.resize(11);
        assert!(matches!(refused, Err(MemoryRejected::NoHeadroom { .. })));
        assert_eq!(held.bytes(), 7, "a refused resize changed its owner");
        assert_eq!(
            g.reserved_bytes(),
            7,
            "a refused resize changed the governor"
        );

        held.resize(3).unwrap();
        assert_eq!(held.bytes(), 3);
        assert_eq!(
            g.reserved_bytes(),
            3,
            "shrink returned its exact difference"
        );
    }

    #[test]
    fn an_operator_override_makes_unknown_workable_again() {
        // Fail-closed must not mean unusable: someone who wants to run without
        // cgroup accounting says so, and gets a budget rather than a wall.
        let src = Arc::new(Fake(Headroom::Unknown));
        let g = Arc::new(MemoryGovernor::new(src, Some(1000), Some(100)).unwrap());
        // BOUND. `assert!(g.try_reserve(900).is_ok())` drops the reservation
        // at the end of the statement, so nothing stays outstanding and the
        // next line admits happily - the assertion passes while testing
        // nothing. Caught twice writing this module.
        let _held = g.try_reserve(900).unwrap();
        assert!(g.try_reserve(1).is_err());
    }

    // ---- what the override means ----

    #[test]
    fn the_override_is_a_ceiling_on_headroom_never_a_licence_above_the_cgroup() {
        // Configuration can only ever make the budget SMALLER: the kernel does
        // not consult it. An override of 10 GiB inside a cgroup with 100 bytes
        // left does not create 10 GiB.
        assert_eq!(
            effective_headroom(Some(10 << 30), Headroom::Known(100)),
            Ok(Some(100))
        );
        // And the other way round, the tighter one still wins.
        assert_eq!(
            effective_headroom(Some(100), Headroom::Known(10 << 30)),
            Ok(Some(100))
        );
    }

    #[test]
    fn without_an_override_the_cgroup_decides() {
        assert_eq!(
            effective_headroom(None, Headroom::Known(999)),
            Ok(Some(999))
        );
        assert_eq!(effective_headroom(None, Headroom::Unlimited), Ok(None));
        assert_eq!(effective_headroom(None, Headroom::Unknown), Err(()));
    }

    #[test]
    fn a_zero_override_is_not_an_override() {
        // An empty environment variable parses to nothing, not to "no memory".
        let g = gov(Headroom::Known(500), 0);
        assert!(g.try_reserve(500).is_ok());
        let src = Arc::new(Fake(Headroom::Known(500)));
        let g2 = Arc::new(MemoryGovernor::new(src, Some(0), Some(0)).unwrap());
        assert!(g2.try_reserve(500).is_ok(), "zero must not cap it at zero");
    }

    // ---- admission ----

    #[test]
    fn the_reserve_floor_applies_to_small_budgets() {
        assert_eq!(default_reserve(1024), MIN_RESERVE);
        assert_eq!(default_reserve(10 * 1024 * 1024 * 1024), 1024 * 1024 * 1024);
    }

    #[test]
    fn a_reserve_that_swallows_the_budget_refuses_to_start() {
        let src = Arc::new(Fake(Headroom::Known(1000)));
        let err = MemoryGovernor::new(src, None, Some(1000)).unwrap_err();
        assert!(err.contains("1000"), "the refusal must show the numbers");
    }

    #[test]
    fn a_reservation_within_the_headroom_is_admitted() {
        let g = gov(Headroom::Known(1000), 100);
        let held = g.try_reserve(500).unwrap();
        assert_eq!(held.bytes(), 500);
        assert_eq!(g.reserved_bytes(), 500);
    }

    #[test]
    fn a_reservation_past_the_headroom_is_refused() {
        let g = gov(Headroom::Known(1000), 100); // usable 900
        match g.try_reserve(901).unwrap_err() {
            MemoryRejected::NoHeadroom {
                requested, usable, ..
            } => assert_eq!((requested, usable), (901, 900)),
            other => panic!("wrong rejection: {other:?}"),
        }
    }

    #[test]
    fn shrinking_headroom_tightens_admission_without_a_restart() {
        // The figure moves with every allocation this process AND its cgroup
        // siblings make, so it is re-read on each attempt. A governor that
        // latched it at startup, for instance by caching the cgroup reading
        // in the same field as the override, would keep admitting against
        // memory a sibling has since taken.
        #[derive(Debug)]
        struct Shrinking(AtomicU64);
        impl MemorySource for Shrinking {
            fn headroom(&self) -> Headroom {
                Headroom::Known(self.0.load(Ordering::Acquire))
            }
        }
        let src = Arc::new(Shrinking(AtomicU64::new(1000)));
        let g = Arc::new(MemoryGovernor::new(src.clone(), None, Some(0)).unwrap());
        // HELD, not dropped: an earlier version let this fall out of scope, so
        // nothing was outstanding and admitting one more byte was correct.
        let _held = g.try_reserve(800).unwrap();
        src.0.store(100, Ordering::Release);
        assert!(
            g.try_reserve(1).is_err(),
            "800 promised against 100 of headroom must refuse"
        );
    }

    /// A cgroup: headroom is the limit less what is in use.
    #[derive(Debug)]
    struct Cgroup {
        limit: u64,
        used: AtomicU64,
    }

    impl MemorySource for Cgroup {
        fn headroom(&self) -> Headroom {
            let used = self.used.load(Ordering::Acquire);
            Headroom::Known(self.limit.saturating_sub(used))
        }

        fn sees_usage(&self) -> bool {
            true
        }
    }

    const MIB: u64 = 1 << 20;

    fn cgroup(limit: u64, explicit: Option<u64>) -> (Arc<Cgroup>, Arc<MemoryGovernor>) {
        let src = Arc::new(Cgroup {
            limit,
            used: AtomicU64::new(0),
        });
        // Never refreshed by time alone.
        let cached = CachedMemory::new(src.clone(), Duration::from_secs(3600));
        let g = MemoryGovernor::new(Arc::new(cached), explicit, Some(0)).unwrap();
        (src, Arc::new(g))
    }

    #[test]
    fn heap_in_use_is_not_taken_from_the_headroom_twice() {
        let (src, g) = cgroup(100 * MIB, None);
        src.used.store(60 * MIB, Ordering::Release);
        let mut index = g.charge_resident(60 * MIB);
        assert!(g.try_reserve(40 * MIB + 1).is_err(), "past the limit");
        let job = g
            .try_reserve(40 * MIB)
            .expect("the room the cgroup has left was refused");
        assert!(g.try_reserve(1).is_err(), "a promise not in use yet counts");
        drop(job);

        // The index gives heap back: until the kernel's figure is read again,
        // nothing it freed is on offer, and the rest is still counted once.
        src.used.store(20 * MIB, Ordering::Release);
        index.reconcile_resident(20 * MIB);
        assert!(g.try_reserve(40 * MIB + 1).is_err());
        assert!(g.try_reserve(40 * MIB).is_ok());
        drop(index);
        assert_eq!(
            (g.reserved_bytes(), g.landed.load(Ordering::Acquire)),
            (0, 0)
        );
    }

    #[test]
    fn a_job_that_frees_memory_may_take_half_of_the_measured_reserve() {
        let (src, _) = cgroup(100 * MIB, None);
        let source = Arc::clone(&src) as Arc<dyn MemorySource>;
        let g = Arc::new(MemoryGovernor::new(source, None, Some(20 * MIB)).unwrap());
        src.used.store(85 * MIB, Ordering::Release);
        let _index = g.charge_resident(85 * MIB);
        assert!(g.try_reserve(1).is_err());
        assert!(g.try_reserve_to_free(5 * MIB + 1).is_err());
        let job = g.try_reserve_to_free(5 * MIB).expect("half of the reserve");
        assert!(g.try_reserve_to_free(1).is_err(), "taken twice");
        drop(job);
        assert!(g.try_reserve(1).is_err(), "the reserve was lowered");
    }

    #[test]
    fn an_operators_ceiling_keeps_the_whole_reserve_from_every_job() {
        let (src, _) = cgroup(1000 * MIB, None);
        let source = Arc::clone(&src) as Arc<dyn MemorySource>;
        let g = Arc::new(MemoryGovernor::new(source, Some(100 * MIB), Some(20 * MIB)).unwrap());
        src.used.store(70 * MIB, Ordering::Release);
        let _index = g.charge_resident(70 * MIB);
        assert!(g.try_reserve_to_free(10 * MIB + 1).is_err());
        assert!(g.try_reserve_to_free(10 * MIB).is_ok());
    }

    #[test]
    fn a_long_job_needs_its_room_twice_only_of_a_measured_headroom() {
        let (_, g) = cgroup(100 * MIB, None);
        let other = g.try_reserve(20 * MIB).unwrap();
        assert!(g.try_reserve_long(40 * MIB + 1).is_err());
        let job = g.try_reserve_long(40 * MIB).unwrap();
        assert_eq!(g.reserved_bytes(), 60 * MIB, "only its bytes are promised");
        drop((job, other));

        let (_, g) = cgroup(1000 * MIB, Some(100 * MIB));
        assert!(g.try_reserve_long(100 * MIB + 1).is_err());
        assert!(g.try_reserve_long(100 * MIB).is_ok());
    }

    #[test]
    fn heap_in_use_leaves_the_promises_only_once_a_reading_has_it() {
        let (src, g) = cgroup(100 * MIB, None);
        let mut delta = g.try_reserve(60 * MIB).unwrap();
        src.used.store(60 * MIB, Ordering::Release);
        assert!(
            g.try_reserve(41 * MIB).is_err(),
            "the reading is from before the memory was used"
        );
        delta.land(60 * MIB);
        assert!(
            g.try_reserve(41 * MIB).is_err(),
            "landed on a stale reading"
        );
        assert!(g.try_reserve(40 * MIB).is_ok());
    }

    #[test]
    fn heap_that_moves_during_a_reading_is_not_admitted_twice() {
        /// Another thread's promise lands, or leaves, on either side of the
        /// kernel's figure being read.
        #[derive(Debug, Default)]
        struct Moving {
            governor: std::sync::OnceLock<std::sync::Weak<MemoryGovernor>>,
            rises: std::sync::atomic::AtomicBool,
            armed: std::sync::atomic::AtomicBool,
        }
        impl MemorySource for Moving {
            fn headroom(&self) -> Headroom {
                let g = self.governor.get().and_then(std::sync::Weak::upgrade);
                if let Some(g) = g.filter(|_| self.armed.load(Ordering::Acquire)) {
                    if self.rises.load(Ordering::Acquire) {
                        g.landed.store(60 * MIB, Ordering::Release);
                        return Headroom::Known(100 * MIB);
                    }
                    g.landed.store(0, Ordering::Release);
                }
                Headroom::Known(100 * MIB)
            }
            fn sees_usage(&self) -> bool {
                true
            }
        }
        for rises in [true, false] {
            let src = Arc::new(Moving::default());
            let source = Arc::clone(&src) as Arc<dyn MemorySource>;
            let g = Arc::new(MemoryGovernor::new(source, None, Some(0)).unwrap());
            src.governor.set(Arc::downgrade(&g)).unwrap();
            src.rises.store(rises, Ordering::Release);
            let _delta = g.try_reserve(60 * MIB).unwrap();
            for (bytes, long) in [(41 * MIB, false), (21 * MIB, true)] {
                let before = if rises { 0 } else { 60 * MIB };
                g.landed.store(before, Ordering::Release);
                src.armed.store(true, Ordering::Release);
                let refused = if long {
                    g.try_reserve_long(bytes).is_err()
                } else {
                    g.past(60 * MIB + bytes, 0, 0).0 > 0
                };
                src.armed.store(false, Ordering::Release);
                assert!(refused, "rises: {rises}, long: {long}");
            }
            g.landed.store(0, Ordering::Release);
        }
    }

    #[test]
    fn an_operators_ceiling_counts_heap_in_use() {
        // It does not fall as the heap grows, so what is held counts in full.
        let (src, g) = cgroup(1000 * MIB, Some(100 * MIB));
        src.used.store(60 * MIB, Ordering::Release);
        let _index = g.charge_resident(60 * MIB);
        assert!(g.try_reserve(40 * MIB + 1).is_err());
        assert!(g.try_reserve(40 * MIB).is_ok());
    }

    #[test]
    fn the_reserve_is_held_back_from_both_limits() {
        for explicit in [None, Some(100 * MIB)] {
            let limit = explicit.map_or(100 * MIB, |_| 1000 * MIB);
            let src = Arc::new(Cgroup {
                limit,
                used: AtomicU64::new(60 * MIB),
            });
            let g = Arc::new(MemoryGovernor::new(src, explicit, Some(10 * MIB)).unwrap());
            let _index = g.charge_resident(60 * MIB);
            assert!(g.try_reserve(30 * MIB + 1).is_err(), "{explicit:?}");
            assert!(g.try_reserve(30 * MIB).is_ok(), "{explicit:?}");
        }
    }

    #[test]
    fn moving_a_promise_keeps_what_has_landed_within_it() {
        let (src, g) = cgroup(100 * MIB, None);
        src.used.store(50 * MIB, Ordering::Release);
        let mut a = g.charge_resident(50 * MIB);
        let landed = || g.landed.load(Ordering::Acquire);
        let b = a.split(30 * MIB).unwrap();
        assert_eq!(landed(), 20 * MIB, "landed more than the promise holds");
        a.merge(b).unwrap();
        a.land(50 * MIB);
        assert_eq!((landed(), g.reserved_bytes()), (50 * MIB, 50 * MIB));
        a.merge(g.charge_resident(5 * MIB)).unwrap();
        assert_eq!((landed(), g.reserved_bytes()), (55 * MIB, 55 * MIB));
        a.resize(10 * MIB).unwrap();
        assert_eq!((landed(), g.reserved_bytes()), (10 * MIB, 10 * MIB));
        drop(a);
        assert_eq!((landed(), g.reserved_bytes()), (0, 0));
    }

    #[test]
    fn dropping_a_reservation_restores_headroom() {
        let g = gov(Headroom::Known(1000), 100);
        {
            let _r = g.try_reserve(900).unwrap();
            assert!(g.try_reserve(1).is_err(), "budget full while held");
        }
        assert_eq!(g.reserved_bytes(), 0);
        assert!(g.try_reserve(900).is_ok(), "headroom returns on drop");
    }

    #[test]
    fn outstanding_reservations_count_even_before_they_allocate() {
        // The race this exists to stop: the cgroup has not been charged yet,
        // but the bytes are already promised.
        let g = gov(Headroom::Known(1000), 0);
        let _a = g.try_reserve(600).unwrap();
        assert!(
            g.try_reserve(600).is_err(),
            "a second 600 must not be admitted against unchanged headroom"
        );
    }

    #[test]
    fn concurrent_reservations_never_overbook() {
        // Ten threads racing for headroom that fits six. Exactly six may win;
        // a lost compare-exchange must retry against the NEW total.
        //
        // Repeated on purpose: a read-check-write governor overbooks most
        // rounds but not every round, so a single-round version passes about
        // one time in five against code that is plainly wrong. Measured: naive
        // store fails 4 of 5 single rounds, 25 of 25 here.
        for round in 0..25 {
            let g = gov(Headroom::Known(700), 100); // usable 600
            let admitted = Arc::new(AtomicU64::new(0));
            std::thread::scope(|s| {
                for _ in 0..10 {
                    let g = Arc::clone(&g);
                    let admitted = Arc::clone(&admitted);
                    s.spawn(move || {
                        if let Ok(r) = g.try_reserve(100) {
                            admitted.fetch_add(1, Ordering::AcqRel);
                            std::thread::yield_now();
                            std::mem::forget(r); // held for the whole round
                        }
                    });
                }
            });
            assert_eq!(admitted.load(Ordering::Acquire), 6, "round {round}");
            assert_eq!(g.reserved_bytes(), 600, "round {round}");
        }
    }

    #[test]
    fn the_peak_is_the_most_ever_promised_at_once() {
        // What a bounded job is judged by: not what it holds now, but the
        // most it ever held together - a reservation released before the
        // next is taken must not count twice, and a growth by resize counts.
        let g = gov(Headroom::Known(1_100), 100); // usable 1000
        assert_eq!(g.peak_reserved_bytes(), 0);
        let a = g.try_reserve(300).unwrap();
        let mut b = g.try_reserve(200).unwrap();
        assert_eq!(g.peak_reserved_bytes(), 500);
        b.resize(600).unwrap();
        assert_eq!(g.peak_reserved_bytes(), 900);
        drop(a);
        drop(b);
        assert_eq!(g.reserved_bytes(), 0);
        assert_eq!(g.peak_reserved_bytes(), 900, "a release lowered the peak");
        let c = g.try_reserve(400).unwrap();
        assert_eq!(
            g.peak_reserved_bytes(),
            900,
            "a smaller later total raised or replaced it"
        );
        assert!(g.try_reserve(700).is_err());
        assert_eq!(g.peak_reserved_bytes(), 900, "a refused request counted");
        drop(c);
    }

    #[test]
    fn the_peak_is_kept_without_a_budget_too() {
        // No ceiling applies, the promises are still counted: so is their peak.
        let g = MemoryGovernor::unlimited_for_tests();
        let a = g.try_reserve(300).unwrap();
        let b = g.try_reserve(200).unwrap();
        drop((a, b));
        assert_eq!(g.peak_reserved_bytes(), 500);
    }

    #[test]
    fn the_peak_of_racing_reservations_is_the_true_maximum() {
        // Ten threads, each holding 100 for the whole round: the peak is the
        // total they reached together, never more, never a torn read.
        for round in 0..25 {
            let g = gov(Headroom::Known(10_100), 100);
            std::thread::scope(|s| {
                for _ in 0..10 {
                    let g = Arc::clone(&g);
                    s.spawn(move || std::mem::forget(g.try_reserve(100).unwrap()));
                }
            });
            assert_eq!(g.peak_reserved_bytes(), 1_000, "round {round}");
        }
    }

    #[test]
    fn a_split_moves_credit_without_a_window() {
        // A buffer handed to another owner takes its credit along. Released
        // and re-reserved, the gap would let a third caller take the room;
        // split never changes what is promised in total.
        let g = gov(Headroom::Known(1_100), 100); // usable 1000
        let mut whole = g.try_reserve(1_000).unwrap();
        let part = whole.split(300).unwrap();
        assert_eq!((whole.bytes(), part.bytes()), (700, 300));
        assert_eq!(g.reserved_bytes(), 1_000, "a split changed the total");
        assert!(g.try_reserve(1).is_err(), "a split freed room");
        assert!(whole.split(701).is_none(), "split past what is held");
        assert_eq!(whole.bytes(), 700, "a refused split changed the owner");
        drop(part);
        assert_eq!(g.reserved_bytes(), 700);
        drop(whole);
        assert_eq!(g.reserved_bytes(), 0);
        assert_eq!(g.peak_reserved_bytes(), 1_000);
    }

    #[test]
    fn an_overflowing_request_is_refused_not_wrapped() {
        // A wrapped total is a reservation that always succeeds, which is
        // worse than no governor at all.
        let g = gov(Headroom::Known(u64::MAX), 1);
        let _held = g.try_reserve(1).unwrap();
        assert_eq!(
            g.try_reserve(u64::MAX).unwrap_err(),
            MemoryRejected::ArithmeticOverflow {
                requested: u64::MAX
            }
        );
    }

    // ── the governor reports its own gauges ─────────────────────────────────

    /// The samples one governor reports, isolated from every other source in
    /// the process by filtering on the names this object owns.
    fn gauges_of(g: &Arc<MemoryGovernor>) -> Vec<skeg_telemetry::GaugeSample> {
        let mut out = Vec::new();
        skeg_telemetry::GaugeSource::sample(g.as_ref(), &mut out);
        out
    }

    fn value_of(samples: &[skeg_telemetry::GaugeSample], name: &str, labels: &str) -> Option<u64> {
        samples
            .iter()
            .find(|s| s.name == name && s.labels == labels)
            .map(|s| s.value)
    }

    #[test]
    fn the_budget_state_is_a_set_of_three_series_with_exactly_one_at_one() {
        for (headroom, live) in [
            (Headroom::Known(1000), "known"),
            (Headroom::Unlimited, "unlimited"),
            (Headroom::Unknown, "unknown"),
        ] {
            let g = gov(headroom, 0);
            let samples = gauges_of(&g);
            let states: Vec<(&str, u64)> = ["known", "unlimited", "unknown"]
                .iter()
                .map(|s| {
                    (
                        *s,
                        value_of(
                            &samples,
                            "skeg_memory_budget_state",
                            match *s {
                                "known" => "state=\"known\"",
                                "unlimited" => "state=\"unlimited\"",
                                _ => "state=\"unknown\"",
                            },
                        )
                        .unwrap_or_else(|| panic!("{s} is absent for {headroom:?}")),
                    )
                })
                .collect();
            assert_eq!(
                states.iter().filter(|(_, v)| *v == 1).count(),
                1,
                "{headroom:?}: exactly one state is true, got {states:?}"
            );
            assert_eq!(
                states.iter().find(|(_, v)| *v == 1).map(|(s, _)| *s),
                Some(live),
                "{headroom:?} is state {live}"
            );
        }
    }

    #[test]
    fn headroom_is_absent_when_nobody_could_read_it() {
        let known = gauges_of(&gov(Headroom::Known(1000), 0));
        assert_eq!(
            value_of(&known, "skeg_memory_headroom_bytes", ""),
            Some(1000),
            "a readable headroom is a number"
        );
        for headroom in [Headroom::Unlimited, Headroom::Unknown] {
            let samples = gauges_of(&gov(headroom, 0));
            assert!(
                value_of(&samples, "skeg_memory_headroom_bytes", "").is_none(),
                "{headroom:?}: publishing 0 for a headroom nobody could read \
                 reads as 'no room left', which is a different fact"
            );
        }
    }
}
