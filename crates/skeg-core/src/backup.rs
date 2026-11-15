// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A hot copy's hold on a `VLog`'s segments.
//!
//! [`VLog::begin_backup`](crate::vlog::VLog::begin_backup) takes a cut: the
//! segments in the store's inventory, each named by its physical identity,
//! pinned for as long as the lease lives. A compaction does not unlink a
//! pinned segment; one a compaction has decided to retire is never pinned.
//! Both decisions are taken on the `VLog`'s own executor with no await between
//! the registry's check and its change, so a Begin and a retirement are always
//! one before the other.
//!
//! The recipe is the segments alone ([`RECIPE`]): the `NNNNNNNNNN.seg` files
//! of the cut, each named from its segment id, never from a listing of the
//! directory. Left out: `index.snapshot`, a mutable file a snapshot replaces
//! by rename and a compaction removes, so a copy is opened from its log by
//! the native recovery instead; `index.snapshot.tmp`, that rename's
//! half-written source; and `.skeg.lock`, which is not data.
//!
//! Each segment's `prefix_len` is its logical length when the cut is taken,
//! under the publication lock: every byte below it belongs to a published
//! record. The lease is given only once a durable barrier has made all of
//! them durable. A barrier that fails ends the store's lineage for hot
//! copies: no later cut is taken in this open, a retry that succeeds
//! included.
//!
//! A lease has a deadline, and limits it is given within. Its own retention
//! limit covers its whole inventory, each segment at the cap its file is
//! preallocated to, since that is what the pin keeps from being reclaimed.
//! The store's owner sets [`BackupLimits`]: the leases at once, the retention
//! of every file any lease or live chunk holds, each file counted once by
//! its identity, and the memory of live chunks. A lease past its deadline or
//! closed admits nothing and pins nothing; what it admitted keeps its own
//! pins until dropped. Every pin is judged against the clock where it is
//! decided, so nothing has to wake to expire a lease.
//!
//! A digest is SHA-256 of an object's prefix, read from the pinned file in
//! blocks under the same admission as a read. Seal takes every object's
//! digest and no work in flight, and binds the attestations in a receipt;
//! after it the lease admits nothing. The receipt's binding is the
//! [`manifest`]'s: it names this process's producer incarnation, the opening,
//! the session and the class the barrier actually gave, then every
//! attestation, checked against the cut's own inventory.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

pub mod manifest;

/// Openings of a `VLog` in this process, numbered.
static OPENINGS: AtomicU64 = AtomicU64::new(1);

/// The files a copy is made of: every `NNNNNNNNNN.seg` of the cut, nothing
/// else.
pub const RECIPE: &str = "segments";

/// Why a cut was not taken, or a request on it not served.
#[derive(Debug, thiserror::Error)]
pub enum BackupError {
    #[error("a sync of this store failed: no cut is taken in its history")]
    LineageFailed,
    #[error("making the cut durable failed: {0}")]
    DurabilityFault(String),
    #[error("the lease is closed")]
    LeaseClosed,
    #[error("the lease is past its deadline")]
    LeaseExpired,
    #[error("the lease is sealed")]
    Sealed,
    #[error("the Begin's deadline passed before the lease was given")]
    Deadline,
    #[error("{needed} bytes of retention past a limit of {limit}")]
    RetentionExceeded { needed: u64, limit: u64 },
    #[error("busy: {0}")]
    Busy(String),
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// What a consumer asks of its lease.
#[derive(Debug, Clone, Copy)]
pub struct BackupOptions {
    /// From the Begin, then from each renewal.
    pub ttl: Duration,
    /// The lease's own retention: its whole inventory at the segments' cap.
    pub retention_limit: u64,
    /// The most one read asks for.
    pub max_chunk_bytes: usize,
    /// By when the lease must be given, or none is: past it, Begin keeps
    /// nothing it took. `None` waits as long as the cut takes.
    pub begin_deadline: Option<Instant>,
}

impl Default for BackupOptions {
    fn default() -> Self {
        Self {
            ttl: Duration::from_secs(600),
            retention_limit: u64::MAX,
            max_chunk_bytes: 1 << 20,
            begin_deadline: None,
        }
    }
}

/// What the store's owner allows every lease together. No lease's options
/// raise them.
#[derive(Debug, Clone, Copy)]
pub struct BackupLimits {
    /// Leases neither closed nor past their deadline.
    pub max_leases: usize,
    /// Every file a lease or a live chunk holds, once each.
    pub retention_bytes: u64,
    /// Bytes of live chunks, an empty chunk counted as one.
    pub chunk_bytes: u64,
}

impl Default for BackupLimits {
    // Fixed defaults; the server's configuration sets them once it exposes
    // hot copies.
    fn default() -> Self {
        Self {
            max_leases: 4,
            retention_bytes: 256 << 30,
            chunk_bytes: 64 << 20,
        }
    }
}

/// A lease as its producer sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaseStatus {
    pub deadline: Instant,
    /// The lease's inventory at the segments' cap.
    pub retained_bytes: u64,
    pub retention_limit: u64,
    /// Every file held now, once each.
    pub aggregate_bytes: u64,
    pub aggregate_limit: u64,
}

/// One lease's record in the registry.
#[derive(Debug)]
struct Session {
    /// Segment id and file identity of each object of the cut.
    files: Vec<(u16, (u64, u64))>,
    deadline: Instant,
    retention_limit: u64,
    /// Not closed, not sealed, and the lease still held.
    live: bool,
    sealed: bool,
    /// Reads and digests whose work is still running.
    in_flight: usize,
    /// The lease still held: its record stays for it.
    held: bool,
    /// Its live chunks and the reads admitted for them.
    chunks: usize,
}

impl Session {
    fn admits(&self, now: Instant) -> bool {
        self.live && now < self.deadline
    }

    fn pins(&self, now: Instant) -> bool {
        self.admits(now) || self.chunks > 0
    }
}

/// Every lease of one opening of a store, and the segments a compaction has
/// retired.
#[derive(Debug)]
pub(crate) struct Pins {
    /// This opening of the store, unique in the process: a session number is
    /// only unique within it.
    opening: u64,
    next_session: u64,
    /// A cut's barrier failed: no cut is taken again.
    lineage_failed: bool,
    /// What a segment's file is preallocated to.
    segment_bytes: u64,
    limits: BackupLimits,
    sessions: BTreeMap<u64, Session>,
    chunk_bytes: u64,
    /// Decided for retirement: its records are relocated, its file is going.
    retiring: BTreeSet<u16>,
}

impl Pins {
    pub(crate) fn new(segment_bytes: u64) -> Self {
        Self {
            opening: OPENINGS.fetch_add(1, Ordering::Relaxed),
            next_session: 0,
            lineage_failed: false,
            segment_bytes,
            limits: BackupLimits::default(),
            sessions: BTreeMap::new(),
            chunk_bytes: 0,
            retiring: BTreeSet::new(),
        }
    }

    pub(crate) fn opening(&self) -> u64 {
        self.opening
    }

    pub(crate) fn set_limits(&mut self, limits: BackupLimits) {
        self.limits = limits;
    }

    fn pinned(&self, segment: u16, now: Instant) -> bool {
        self.sessions
            .values()
            .any(|s| s.pins(now) && s.files.iter().any(|f| f.0 == segment))
    }

    /// A compaction's decision on `segment`: true if it is retired, false if a
    /// lease holds it and it stays.
    /// A segment whose file met a failed sync ends the lineage as it goes:
    /// the history it leaves still held that write.
    pub(crate) fn retire(&mut self, segment: u16, sync_failed: bool) -> bool {
        if sync_failed {
            self.lineage_failed = true;
        }
        if self.pinned(segment, Instant::now()) {
            return false;
        }
        self.retiring.insert(segment);
        true
    }

    /// `segment` has left the inventory.
    pub(crate) fn retired(&mut self, segment: u16) {
        self.retiring.remove(&segment);
    }

    pub(crate) fn lineage_failed(&self) -> bool {
        self.lineage_failed
    }

    pub(crate) fn fail_lineage(&mut self) {
        self.lineage_failed = true;
    }

    #[cfg(test)]
    pub(crate) fn is_pinned(&self, segment: u16) -> bool {
        self.pinned(segment, Instant::now())
    }

    pub(crate) fn is_retiring(&self, segment: u16) -> bool {
        self.retiring.contains(&segment)
    }

    /// The bytes of every file held at `now`, with `extra` as if held too.
    fn aggregate(&self, now: Instant, extra: &[(u16, (u64, u64))]) -> u64 {
        let held: BTreeSet<(u64, u64)> = self
            .sessions
            .values()
            .filter(|s| s.pins(now))
            .flat_map(|s| s.files.iter().map(|f| f.1))
            .chain(extra.iter().map(|f| f.1))
            .collect();
        (held.len() as u64).saturating_mul(self.segment_bytes)
    }

    /// Admit a lease of `files`, or refuse it and register nothing.
    pub(crate) fn begin(
        &mut self,
        files: Vec<(u16, (u64, u64))>,
        options: &BackupOptions,
        now: Instant,
    ) -> Result<u64, BackupError> {
        let deadline = deadline(now, options.ttl)?;
        if self.sessions.values().filter(|s| s.admits(now)).count() >= self.limits.max_leases {
            return Err(BackupError::Busy(format!(
                "{} leases at once",
                self.limits.max_leases
            )));
        }
        let own = (files.len() as u64).saturating_mul(self.segment_bytes);
        if own > options.retention_limit {
            return Err(BackupError::RetentionExceeded {
                needed: own,
                limit: options.retention_limit,
            });
        }
        let aggregate = self.aggregate(now, &files);
        if aggregate > self.limits.retention_bytes {
            return Err(BackupError::RetentionExceeded {
                needed: aggregate,
                limit: self.limits.retention_bytes,
            });
        }
        self.next_session += 1;
        self.sessions.insert(
            self.next_session,
            Session {
                files,
                deadline,
                retention_limit: options.retention_limit,
                live: true,
                sealed: false,
                held: true,
                in_flight: 0,
                chunks: 0,
            },
        );
        Ok(self.next_session)
    }

    fn session(&self, session: u64) -> &Session {
        &self.sessions[&session]
    }

    /// Whether the lease still admits work at `now`, and why not.
    fn live(&self, session: u64, now: Instant) -> Result<&Session, BackupError> {
        let s = self.session(session);
        if s.sealed {
            return Err(BackupError::Sealed);
        }
        if !s.live {
            return Err(BackupError::LeaseClosed);
        }
        if now >= s.deadline {
            return Err(BackupError::LeaseExpired);
        }
        Ok(s)
    }

    /// Admit one read or digest: charged `bytes` of the owner's memory and
    /// counted in flight until its [`Work`] goes.
    fn admit(&mut self, session: u64, bytes: u64, now: Instant) -> Result<(), BackupError> {
        self.live(session, now)?;
        let charged = self.chunk_bytes.saturating_add(bytes);
        if charged > self.limits.chunk_bytes {
            return Err(BackupError::Busy(format!(
                "{charged} bytes of live chunks past {}",
                self.limits.chunk_bytes
            )));
        }
        self.chunk_bytes = charged;
        let s = self.sessions.get_mut(&session).expect("admitted above");
        s.chunks += 1;
        s.in_flight += 1;
        Ok(())
    }

    fn chunk_dropped(&mut self, session: u64, bytes: u64) {
        self.chunk_bytes -= bytes;
        let s = self
            .sessions
            .get_mut(&session)
            .expect("a chunk outlives no record");
        s.chunks -= 1;
        self.forget(session);
    }

    fn work_done(&mut self, session: u64) {
        self.sessions
            .get_mut(&session)
            .expect("work outlives no record")
            .in_flight -= 1;
    }

    /// Sealed if live, with nothing in flight: from here it admits nothing
    /// and pins nothing of its own.
    fn seal(&mut self, session: u64, now: Instant) -> Result<(), BackupError> {
        let s = self.live(session, now)?;
        if s.in_flight > 0 {
            return Err(BackupError::Busy(format!(
                "{} reads or digests in flight",
                s.in_flight
            )));
        }
        let s = self.sessions.get_mut(&session).expect("checked above");
        (s.sealed, s.live) = (true, false);
        Ok(())
    }

    fn renew(&mut self, session: u64, ttl: Duration, now: Instant) -> Result<Instant, BackupError> {
        self.live(session, now)?;
        let deadline = deadline(now, ttl)?;
        self.sessions
            .get_mut(&session)
            .expect("checked above")
            .deadline = deadline;
        Ok(deadline)
    }

    /// The lease admits nothing more and pins nothing of its own.
    fn close(&mut self, session: u64) {
        self.sessions
            .get_mut(&session)
            .expect("a lease outlives no record")
            .live = false;
    }

    /// The lease is gone: its record goes with its last chunk.
    fn dropped(&mut self, session: u64) {
        let s = self
            .sessions
            .get_mut(&session)
            .expect("a lease outlives no record");
        (s.live, s.held) = (false, false);
        self.forget(session);
    }

    fn forget(&mut self, session: u64) {
        if self
            .sessions
            .get(&session)
            .is_some_and(|s| !s.held && s.chunks == 0)
        {
            self.sessions.remove(&session);
        }
    }

    fn status(&self, session: u64, now: Instant) -> LeaseStatus {
        let s = self.session(session);
        LeaseStatus {
            deadline: s.deadline,
            retained_bytes: (s.files.len() as u64).saturating_mul(self.segment_bytes),
            retention_limit: s.retention_limit,
            aggregate_bytes: self.aggregate(now, &[]),
            aggregate_limit: self.limits.retention_bytes,
        }
    }
}

fn deadline(now: Instant, ttl: Duration) -> Result<Instant, BackupError> {
    if ttl.is_zero() {
        return Err(BackupError::InvalidRequest("a TTL of zero".into()));
    }
    now.checked_add(ttl)
        .ok_or_else(|| BackupError::InvalidRequest(format!("a TTL of {ttl:?} overflows the clock")))
}

/// A segment of one cut: the store's opening, the session, the segment's id,
/// and the file's identity on its device. The id alone is not an identity:
/// an empty file can be adopted under a number again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId {
    pub opening: u64,
    pub session: u64,
    pub segment: u16,
    pub dev: u64,
    pub ino: u64,
}

/// One object of the cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InventoryEntry {
    pub object: ObjectId,
    /// Relative to the store's directory.
    pub path: PathBuf,
    /// The segment's logical length when the cut was taken. Not a durable
    /// frontier.
    pub prefix_len: u64,
}

impl InventoryEntry {
    /// The entry as a manifest's trusted inventory names it.
    #[must_use]
    pub fn spec(&self) -> manifest::ObjectSpec {
        manifest::ObjectSpec {
            object: self.object,
            prefix_len: self.prefix_len,
        }
    }
}

/// The most entries one inventory page holds.
pub const MAX_PAGE_ENTRIES: usize = 1024;

/// Where the next page of one lease's inventory starts. Opaque: good only
/// for the lease that gave it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InventoryCursor {
    opening: u64,
    session: u64,
    /// The last segment the previous page held.
    after: u16,
}

/// Entries of the cut, in segment order, and where the next page starts:
/// `None` once this page is the last. Charged to the owner's memory for
/// live chunks until dropped.
#[derive(Debug)]
pub struct InventoryPage {
    pub entries: Vec<InventoryEntry>,
    pub next: Option<InventoryCursor>,
    _charge: Arc<Charge>,
}

/// What a page of `entries` is charged: the entries and their paths.
#[must_use]
pub fn page_bytes(entries: &[InventoryEntry]) -> u64 {
    entries
        .iter()
        .map(|e| (std::mem::size_of::<InventoryEntry>() + e.path.as_os_str().len()) as u64)
        .sum()
}

/// A cut of a `VLog` and the pins that keep its segments on disk while it is
/// live. Dropping it is a Close.
pub struct BackupLease {
    session: u64,
    context: manifest::Context,
    inventory: Vec<InventoryEntry>,
    files: Vec<Arc<skeg_platform::PlatformFile>>,
    max_chunk_bytes: usize,
    pins: Arc<Mutex<Pins>>,
    /// Each object's digest once taken, by inventory position.
    attested: std::cell::RefCell<Vec<Option<[u8; 32]>>>,
}

/// One admitted read: charged from admission, by the read's job and then
/// by its chunk, and the pins of its session with it.
#[derive(Debug)]
struct Charge {
    pins: Arc<Mutex<Pins>>,
    session: u64,
    bytes: u64,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.pins.lock().chunk_dropped(self.session, self.bytes);
    }
}

/// One admitted read or digest still running: held by its future and by
/// each blocking job it queued, so a Seal waits for the last of them.
#[derive(Debug)]
struct Work {
    pins: Arc<Mutex<Pins>>,
    session: u64,
}

impl Drop for Work {
    fn drop(&mut self) {
        self.pins.lock().work_done(self.session);
    }
}

/// What an attestation is of: SHA-256 of an object's whole prefix.
pub const ATTESTATION_VERSION: u32 = 1;

/// The most a digest reads at a time, and what it is charged.
pub(crate) const DIGEST_BLOCK: usize = 64 << 10;

/// The producer's word on one object of the cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectAttestation {
    pub version: u32,
    pub object: ObjectId,
    pub prefix_len: u64,
    pub sha256: [u8; 32],
}

/// Seal's receipt: the cut's context, every object's attestation in
/// inventory order, and their [`manifest`] binding. A producer's
/// confirmation, not a consumer's durability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportReceipt {
    pub context: manifest::Context,
    pub attestations: Vec<ObjectAttestation>,
    pub binding: [u8; 32],
}

/// This process's producer incarnation: 16 random bytes, drawn once. A
/// restart draws again, so an opening and session that recur after one are
/// still another producer's.
pub(crate) fn incarnation() -> std::io::Result<[u8; 16]> {
    static ID: std::sync::OnceLock<[u8; 16]> = std::sync::OnceLock::new();
    // Drawn at every call, kept at the first: Begin is rare.
    let mut id = [0u8; 16];
    let mut random = std::fs::File::open("/dev/urandom")?;
    while id == [0; 16] {
        std::io::Read::read_exact(&mut random, &mut id)?;
    }
    Ok(*ID.get_or_init(|| id))
}

/// The class this platform's completed barrier gives. Apple's `F_FULLFSYNC`
/// flushes the drive's cache; elsewhere the barrier is not promoted past the
/// kernel's.
pub(crate) fn effective_class() -> manifest::Durability {
    if cfg!(target_os = "macos") {
        manifest::Durability::Power
    } else {
        manifest::Durability::Kernel
    }
}

/// Bytes of one object read under a lease. It keeps the cut's segments
/// pinned until it is dropped, whatever became of the lease.
#[derive(Debug)]
pub struct BackupChunk {
    bytes: Vec<u8>,
    _charge: Arc<Charge>,
}

impl AsRef<[u8]> for BackupChunk {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl std::fmt::Debug for BackupLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackupLease")
            .field("session", &self.session)
            .field("inventory", &self.inventory)
            .finish_non_exhaustive()
    }
}

impl Drop for BackupLease {
    fn drop(&mut self) {
        self.pins.lock().dropped(self.session);
    }
}

impl BackupLease {
    pub(crate) fn new(
        context: manifest::Context,
        inventory: Vec<InventoryEntry>,
        files: Vec<Arc<skeg_platform::PlatformFile>>,
        max_chunk_bytes: usize,
        pins: Arc<Mutex<Pins>>,
    ) -> Self {
        let attested = std::cell::RefCell::new(vec![None; inventory.len()]);
        Self {
            session: context.session,
            context,
            inventory,
            files,
            max_chunk_bytes,
            pins,
            attested,
        }
    }

    /// Who cut this, and how durably: the descriptor a consumer checks the
    /// receipt against.
    #[must_use]
    pub fn context(&self) -> manifest::Context {
        self.context
    }

    #[must_use]
    pub fn session(&self) -> u64 {
        self.session
    }

    /// The cut's segments, in id order.
    #[must_use]
    pub fn inventory(&self) -> &[InventoryEntry] {
        &self.inventory
    }

    #[must_use]
    pub fn status(&self) -> LeaseStatus {
        self.pins.lock().status(self.session, Instant::now())
    }

    /// At most `limit` entries of the cut from `cursor`, or from its start:
    /// the same cut whatever the store has done since, each entry once, in
    /// segment order. A page that ends the inventory has no `next`.
    ///
    /// # Errors
    /// [`BackupError::InvalidRequest`] for a limit of zero or past
    /// [`MAX_PAGE_ENTRIES`], or another lease's cursor; `Busy` past the
    /// owner's memory; `LeaseClosed`, `LeaseExpired`, `Sealed`.
    pub fn inventory_page(
        &self,
        cursor: Option<InventoryCursor>,
        limit: usize,
    ) -> Result<InventoryPage, BackupError> {
        if limit == 0 || limit > MAX_PAGE_ENTRIES {
            return Err(BackupError::InvalidRequest(format!(
                "a page of {limit} entries, of 1..={MAX_PAGE_ENTRIES}"
            )));
        }
        let start = match cursor {
            None => 0,
            Some(c) if (c.opening, c.session) == (self.context.opening, self.session) => self
                .inventory
                .partition_point(|e| e.object.segment <= c.after),
            Some(c) => {
                return Err(BackupError::InvalidRequest(format!(
                    "a cursor of session {} under session {}",
                    c.session, self.session
                )));
            }
        };
        let end = (start + limit).min(self.inventory.len());
        let slice = &self.inventory[start..end];
        let (charge, _work) = self.admit(page_bytes(slice))?;
        let next = (end < self.inventory.len()).then(|| InventoryCursor {
            opening: self.context.opening,
            session: self.session,
            after: slice[slice.len() - 1].object.segment,
        });
        Ok(InventoryPage {
            entries: slice.to_vec(),
            next,
            _charge: charge,
        })
    }

    /// At most `max_bytes` of `object` from `offset`, from the file the cut
    /// pinned, never reopened by its name: empty at the end of its prefix.
    ///
    /// # Errors
    /// [`BackupError::LeaseClosed`] after [`close`](Self::close);
    /// [`BackupError::LeaseExpired`] past the deadline;
    /// [`BackupError::Busy`] past the owner's memory for live chunks;
    /// [`BackupError::InvalidRequest`] for an object not of this cut, a
    /// `max_bytes` of zero or past the lease's chunk size, or an offset past
    /// the prefix; I/O reading.
    pub async fn read(
        &self,
        object: ObjectId,
        offset: u64,
        max_bytes: usize,
    ) -> Result<BackupChunk, BackupError> {
        let at = self.position(object)?;
        let prefix = self.inventory[at].prefix_len;
        if max_bytes == 0 || max_bytes > self.max_chunk_bytes || offset > prefix {
            return Err(BackupError::InvalidRequest(format!(
                "{max_bytes} bytes (of at most {}) at {offset} of a prefix of {prefix}",
                self.max_chunk_bytes
            )));
        }
        let n = usize::try_from(prefix - offset)
            .unwrap_or(usize::MAX)
            .min(max_bytes);
        let bytes = (n as u64).max(1);
        // Admitted against the deadline and the owner's memory with no await
        // since the check, so a Close or an expiry is wholly before or after.
        // Owned from here, by the read's job as well: a Close, a drop of the
        // lease or of this future while the job runs leaves the segment
        // pinned until the job is over, and then the chunk holds it.
        let (charge, work) = self.admit(bytes)?;
        let file = self.files[at].clone();
        let data = if n == 0 {
            Vec::new()
        } else {
            file.pread_holding(offset, n, Some(Box::new((charge.clone(), work))))
                .await?
        };
        Ok(BackupChunk {
            bytes: data,
            _charge: charge,
        })
    }

    fn admit(&self, bytes: u64) -> Result<(Arc<Charge>, Arc<Work>), BackupError> {
        self.pins
            .lock()
            .admit(self.session, bytes, Instant::now())?;
        Ok((
            Arc::new(Charge {
                pins: self.pins.clone(),
                session: self.session,
                bytes,
            }),
            Arc::new(Work {
                pins: self.pins.clone(),
                session: self.session,
            }),
        ))
    }

    fn position(&self, object: ObjectId) -> Result<usize, BackupError> {
        self.inventory
            .iter()
            .position(|e| e.object == object)
            .ok_or_else(|| {
                BackupError::InvalidRequest(format!(
                    "{object:?} is not an object of session {}",
                    self.session
                ))
            })
    }

    /// The producer's attestation of `object`: SHA-256 of its prefix, read
    /// from the pinned file in blocks, never reopened by name. Admitted as a
    /// read is; a dropped future leaves its queued block protected. Taken
    /// once, then given again for the same object.
    ///
    /// # Errors
    /// As [`read`](Self::read), and [`BackupError::Sealed`] after a Seal.
    pub async fn object_digest(&self, object: ObjectId) -> Result<ObjectAttestation, BackupError> {
        use sha2::Digest;
        let at = self.position(object)?;
        let prefix_len = self.inventory[at].prefix_len;
        let attest = |sha256| ObjectAttestation {
            version: ATTESTATION_VERSION,
            object,
            prefix_len,
            sha256,
        };
        if let Some(sha) = self.attested.borrow()[at] {
            self.pins.lock().live(self.session, Instant::now())?;
            return Ok(attest(sha));
        }
        let (charge, work) = self.admit(DIGEST_BLOCK as u64)?;
        let file = self.files[at].clone();
        let mut h = sha2::Sha256::new();
        let mut offset = 0u64;
        while offset < prefix_len {
            let n = usize::try_from(prefix_len - offset)
                .unwrap_or(usize::MAX)
                .min(DIGEST_BLOCK);
            let block = file
                .pread_holding(offset, n, Some(Box::new((charge.clone(), work.clone()))))
                .await?;
            if block.len() != n {
                return Err(BackupError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("{} of {n} bytes at {offset} of {object:?}", block.len()),
                )));
            }
            h.update(&block);
            offset += n as u64;
        }
        let sha: [u8; 32] = h.finalize().into();
        self.attested.borrow_mut()[at] = Some(sha);
        drop((work, charge));
        Ok(attest(sha))
    }

    /// The receipt of a cut fully attested, with no read or digest in
    /// flight. From here the lease admits nothing; chunks handed out stay
    /// valid and keep their pins until dropped.
    ///
    /// # Errors
    /// [`BackupError::InvalidRequest`] while an object is unattested;
    /// [`BackupError::Busy`] with work in flight; `Sealed`, `LeaseClosed`,
    /// `LeaseExpired`.
    pub fn seal(&self) -> Result<ExportReceipt, BackupError> {
        let attested = self.attested.borrow();
        let mut pins = self.pins.lock();
        pins.live(self.session, Instant::now())?;
        let missing = attested.iter().filter(|a| a.is_none()).count();
        if missing > 0 {
            return Err(BackupError::InvalidRequest(format!(
                "{missing} objects not attested"
            )));
        }
        let attestations: Vec<_> = self
            .inventory
            .iter()
            .zip(attested.iter())
            .map(|(e, sha)| ObjectAttestation {
                version: ATTESTATION_VERSION,
                object: e.object,
                prefix_len: e.prefix_len,
                sha256: sha.expect("all attested"),
            })
            .collect();
        let specs: Vec<_> = self.inventory.iter().map(InventoryEntry::spec).collect();
        // Checked against the cut's own inventory before the lease is sealed:
        // a refusal leaves it live.
        let binding = manifest::Manifest::new(self.context, &specs, &attestations)
            .map_err(|e| BackupError::InvalidRequest(format!("the cut's manifest: {e:?}")))?
            .binding();
        pins.seal(self.session, Instant::now())?;
        drop(pins);
        Ok(ExportReceipt {
            context: self.context,
            attestations,
            binding,
        })
    }

    /// A new deadline `ttl` from now, for a lease neither closed nor
    /// expired. The cut is unchanged.
    ///
    /// # Errors
    /// [`BackupError::LeaseClosed`], [`BackupError::LeaseExpired`]; a zero
    /// or overflowing `ttl` is [`BackupError::InvalidRequest`].
    pub fn renew(&self, ttl: Duration) -> Result<LeaseStatus, BackupError> {
        let now = Instant::now();
        let mut pins = self.pins.lock();
        pins.renew(self.session, ttl, now)?;
        Ok(pins.status(self.session, now))
    }

    /// No new read is admitted, and the lease gives up its pins though it is
    /// still held. What was admitted keeps them; the store and its committers
    /// are not touched.
    pub fn close(&self) {
        self.pins.lock().close(self.session);
    }
}
