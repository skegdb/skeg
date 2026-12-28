// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]

//! Value-log: append-only durable KV log with an in-RAM index.
//!
//! Writes go through a [`GroupCommitter`] per active segment; the durability
//! tier (see [`Durability`]) chosen per write decides how hard the batch is
//! flushed. Reads use seekless `pread` fronted by an S3-FIFO cache.
//!
//! A `VLog` is single-shard, single-thread: it is `Rc`-backed and accessed only
//! from its owning shard's runtime. Interior mutability via `RefCell` is sound
//! because no borrow is ever held across an `.await`. The one exception is the
//! per-tenant disk counter, an `Arc<Mutex>` shared across shards so the disk
//! quota is global per tenant; it is locked only for a single map op.
//!
//! ## Recovery ordering
//!
//! On open, every segment is scanned and the record with the highest timestamp
//! wins per key. Timestamp order (not segment-scan order) is authoritative
//! because compaction relocates old records into newer segments while
//! preserving their original timestamp.
//!
//! ## In this file
//!
//! The tenant disk, batch gate, recovery and key-cursor types come first, then
//! `impl VLog` (open, reads and writes, rotation, reclaim, backup), the tenant
//! view, and the tests, whose larger groups live in `vlog_*_tests.rs`.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use ahash::{AHashMap, AHashSet};
use bytes::Bytes;
use parking_lot::Mutex;
use skeg_platform::PlatformFile;

use crate::cache::S3Fifo;
use crate::compaction_budget::COMPACTION_WINDOW_BYTES;
use crate::group_commit::{Durability, GroupCommitter};
use crate::index::{Index, IndexEntry, fingerprint};
use crate::partition::{BucketCounts, KEY_BUCKETS, KeyPartition};
use crate::record::{Record, RecordKind, decode_record_ref, encode_record, padded_record_size};
use futures_util::stream::{self, StreamExt};

use crate::segment::{MAX_SEGMENT_SIZE, list_segments, scan_file, scan_file_to_end, segment_path};
use crate::segment_lookup::position_by_id;
use crate::snapshot;
use crate::{Error, Result};

/// What a read that carries a size ceiling came back with.
///
/// A plain `Result<Option<Bytes>>` cannot say the third thing, and the third
/// thing is the point: "the key is there, the record is this big, and nothing
/// was read" is an ADMISSION answer, not an error and not an absence. The
/// caller reserved memory for a size it measured; if the record has since
/// grown past that size, it needs to be told so it can refuse the request by
/// name rather than allocate past what it was granted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundedGet {
    /// No such key.
    Missing,
    /// The value, read within the bound.
    Found(Bytes),
    /// The record is `record_bytes` on disk, past the ceiling the caller
    /// asked for. Nothing was read.
    Oversize { record_bytes: u32 },
}

/// Per-shard hot-key cache byte budget. `F_NOCACHE` disables the OS page
/// cache, so this RAM cache is what keeps repeated reads off the SSD. A byte
/// budget (not an entry count) keeps RAM bounded regardless of value size;
/// 32 MiB/shard is a frugal default that holds ~8K typical embeddings.
pub const CACHE_BUDGET_BYTES: usize = 32 * 1024 * 1024;

/// A segment whose live-bytes ratio falls below this gets compacted.
const COMPACTION_LIVE_RATIO: f64 = 0.5;

/// Survivor relocations kept in flight while compacting one segment, so they
/// share group-commit flushes instead of paying one each. Matches the shard's
/// erase-sweep bound; segment rotation stays inside the concurrency ordinary
/// writes already drive.
const RELOCATE_CONCURRENCY: usize = 256;

/// One relocation's contribution: `(dest_segment, dest_file, padded_bytes,
/// is_data)`. `dest_file` is captured right after the write that produced
/// it, in the same tick - not re-looked-up later by id, which could race a
/// *different*, concurrent `compact_segment` call deleting that very
/// destination out of `read_segments` in the meantime. `None` when the
/// record was skipped (a re-SET tombstone or a stale data record the index
/// no longer points at).
type RelocOutcome = Result<Option<(u16, Arc<PlatformFile>, u32, bool)>>;

/// Recovery-time gate for atomic batches ([`VLog::set_many`]). A `BatchBegin(N)`
/// header opens a run of `N` records; the gate withholds them until all `N`
/// have been scanned, then releases them for application. A run torn by a crash
/// (fewer than `N` durable before the scan hits the corrupt tail) is never
/// released, which is what makes `set_many` all-or-nothing on reopen. A batch
/// never spans segments (its blob is written to one segment), so a fresh gate
/// per segment is enough; anything still pending when a segment ends is dropped.
#[derive(Default)]
pub(crate) struct BatchGate {
    expect: Option<usize>,
    pending: Vec<(u64, Record)>,
    /// Where the batch still in flight began: the offset of its `BatchBegin`.
    ///
    /// Everything from there on belongs to a batch that never completed, so
    /// that offset - and not the end of the last valid RECORD - is where the
    /// log is safe to resume from. Resuming after the abandoned members left
    /// them on disk in front of the next append, and the next append then
    /// completed the batch: a second recovery published members the first one
    /// had refused.
    pending_start: Option<u64>,
}

impl BatchGate {
    /// Feed one scanned record, invoking `apply` on each record that is ready.
    /// A record outside a batch is applied straight through (zero allocation -
    /// the hot path for every normal recovery); a batch's members are held in
    /// `pending` and applied together once the batch completes.
    pub(crate) fn feed(&mut self, offset: u64, rec: Record, mut apply: impl FnMut(u64, Record)) {
        if rec.kind == RecordKind::BatchBegin {
            let n = rec
                .value
                .get(..4)
                .and_then(|b| b.try_into().ok())
                .map_or(0, u32::from_le_bytes) as usize;
            self.pending.clear();
            self.expect = (n > 0).then_some(n);
            // A header promising nothing starts no batch, so it does not move
            // the boundary either.
            self.pending_start = (n > 0).then_some(offset);
            return;
        }
        match self.expect {
            Some(n) => {
                self.pending.push((offset, rec));
                if self.pending.len() == n {
                    self.expect = None;
                    self.pending_start = None;
                    for (o, r) in self.pending.drain(..) {
                        apply(o, r);
                    }
                }
            }
            None => apply(offset, rec),
        }
    }

    /// Where the log may resume, given where its last valid record ended.
    ///
    /// The end of the last COMPLETE batch: with members of an unfinished one
    /// on disk, that is the header they follow, because none of those bytes
    /// mean anything and the next append must not land behind them.
    /// A batch has begun and not all its members have been seen.
    pub(crate) fn in_batch(&self) -> bool {
        self.expect.is_some()
    }

    pub(crate) fn safe_end(&self, last_valid: u64) -> u64 {
        match (self.expect, self.pending_start) {
            (Some(_), Some(start)) => start,
            _ => last_valid,
        }
    }
}

/// A read handle on a segment file, plus what is known about its contents
/// without reading it.
struct ReadSegment {
    id: u16,
    file: Arc<PlatformFile>,
    /// Bytes of records the index currently points into this segment.
    live: Cell<u64>,
    /// Padded bytes of every record ever appended to this segment: its
    /// logical length, and the only place it is known. The FILE's length is
    /// not that number: a segment is preallocated to the rotation cap and
    /// never truncated back, so its length reports the cap whatever it holds.
    /// Every decision about what a segment is worth divides by this, never by
    /// the file length.
    used: Cell<u64>,
    /// Padded bytes of the tombstones among them. A tombstone is not live,
    /// and a reclaim cannot give its bytes back either while the key stays
    /// deleted: it has to carry it forward. Counting it here is what keeps
    /// such a segment from being chosen again and again.
    tombs: Cell<u64>,
    /// Has this process read this segment in full?
    ///
    /// `used` and `tombs` are only as good as the reading that produced them.
    /// A segment the recovery scan read, or one this process filled itself,
    /// has numbers that mean something. A segment a snapshot let recovery skip
    /// has zeros that mean nothing, and treating those zeros as "holds
    /// nothing" would hide its dead bytes for the life of the store - so
    /// until it has been read, it is always worth reading.
    verified: Cell<bool>,
    /// What a rotation asked for this segment's place in the store, held as
    /// long as the segment is: after its file, which drops first.
    _credit: Option<Box<dyn Send>>,
}

/// A reading of segment `seg_id` that stopped at `offset` reached the end of
/// what the segment holds only if nothing but zeros (its preallocation)
/// follows. An unreadable record with bytes after it leaves the rest unknown,
/// and nothing may be counted, decided or deleted on the part before it.
async fn confirm_read_to_end(file: &Arc<PlatformFile>, seg_id: u16, offset: u64) -> Result<()> {
    let f = Arc::clone(file);
    let clean = tokio::task::spawn_blocking(move || -> std::io::Result<bool> {
        let len = f.size()?;
        crate::verify::zeros(&f, offset.min(len), len)
    })
    .await
    .map_err(|why| Error::Io(std::io::Error::other(why)))??;
    if clean {
        Ok(())
    } else {
        Err(Error::SegmentUnreadable {
            segment: seg_id,
            offset,
        })
    }
}

/// `segs` is kept sorted ascending by id at every call site, so a lookup by
/// id does not need to be linear.
///
/// The proof is in three places, not one, because any of them breaking the
/// order would be silent until this assumed it: `list_segments` sorts the
/// directory scan that seeds it at open; a new segment's id is the current
/// active one's plus one, and the active segment is always `segs.last()`, so
/// every `push` extends the order rather than just preserving it; and the one
/// removal site uses `retain`, which drops entries without reordering what is
/// kept. `segment_order_survives_push_and_retain` in this module's tests
/// re-derives the invariant from those three operations rather than trusting
/// the argument.
fn segment_at(segs: &[ReadSegment], id: u16) -> Option<&ReadSegment> {
    position_by_id(segs, id, |s| s.id).map(|at| &segs[at])
}

/// The currently-appended segment and its committer.
struct ActiveState {
    id: u16,
    /// Bytes promised to appends the committer has not finished with, ON TOP
    /// of what it has reached.
    ///
    /// Two numbers and not one: the committer's frontier is where the file
    /// ends, and this is what is still owed to callers already holding room
    /// for it. Collapsing them into a single "size" made one caller's error
    /// erase another's reservation - the segment then looked shorter than the
    /// record that followed, and a snapshot marked a high-water point inside
    /// it.
    reserved: Arc<AtomicU64>,
    committer: GroupCommitter,
}

fn occupied_bytes(reserved: &AtomicU64, read_frontier: impl FnOnce() -> u64) -> u64 {
    // The committer publishes its frontier before releasing reservations.
    // Acquiring the reservation count first means observing a release also
    // orders the following frontier read after that publication. Reading in
    // reverse order could combine an old frontier with an already released
    // reservation, undercounting bytes. A transition may overcount, never
    // admit a write into occupied room. Reservations are added by the single
    // VLog owner, which cannot interleave another addition inside this call.
    let pending = reserved.load(std::sync::atomic::Ordering::Acquire);
    read_frontier().saturating_add(pending)
}

/// A reservation of `bytes` on the active segment, released when it drops.
///
/// RAII because the release must happen whatever becomes of the caller: an
/// error, a success, or a future nobody polls again. It settles only its own
/// bytes, never the total.
struct Reservation {
    counter: Arc<AtomicU64>,
    bytes: u64,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.counter
            .fetch_sub(self.bytes, std::sync::atomic::Ordering::Release);
    }
}

/// What a write added to `tenant_disk` before its append, refunded when it
/// drops unless [`publish`](Self::publish) ran first.
///
/// The counter follows the index: a write that errors, or whose future is
/// dropped while its record is queued, never reaches the index, so its charge
/// goes back even when the committer still lands the bytes. A reopen counts
/// such a record again if recovery indexes it. The refund takes only this
/// write's own bytes from the counter as it is now, never a saved total, so
/// concurrent charges stay. The segment's [`Reservation`] is separate and
/// travels with the write job.
struct DiskHold<'a> {
    disk: &'a Mutex<TenantDisk>,
    added: AHashMap<u128, u64>,
}

impl<'a> DiskHold<'a> {
    /// Add `added` to `disk`'s counters; the caller holds `disk`'s lock. A
    /// table that cannot grow for them adds none of them.
    fn take(
        disk: &'a Mutex<TenantDisk>,
        held: &mut TenantDisk,
        added: AHashMap<u128, u64>,
    ) -> std::io::Result<Self> {
        held.room_for_tenants(added.keys())?;
        for (t, bytes) in &added {
            held.add(*t, *bytes)?;
        }
        Ok(Self { disk, added })
    }

    /// The write is in the index: its charge stays.
    fn publish(mut self) {
        self.added.clear();
    }
}

impl Drop for DiskHold<'_> {
    fn drop(&mut self) {
        if self.added.is_empty() {
            return;
        }
        let mut disk = self.disk.lock();
        for (t, bytes) in &self.added {
            disk.sub(*t, *bytes);
        }
    }
}

/// Sealed committers a store keeps waiting for a barrier before a rotation
/// flushes the oldest itself.
const MAX_SEALING: usize = 8;

/// What a rotation makes for the store besides the segment list's growth,
/// at most: the new segment's shared file, the sealing list's share, and
/// the preparation's path and result while it runs. Past what types bound,
/// so an allocator check holds every write's peak to it.
pub const SEGMENT_STORE: u64 = 1024;

/// What a rotation makes for the new segment's committer outside its task
/// cell and its table room, at most: under the per-file committer its
/// channel's first block of messages, under the shared one its entry and
/// its messages. Held by the committer's state itself, so it lasts as long
/// as that state does.
pub const SEGMENT_COMMITTER: u64 = 4096;

/// A spawned task's own header and trailer, beside its future and output.
pub const TASK_HEADER: u64 = 256;

/// The cell a task running `job` takes, bounded by its types: the header,
/// and the job and its output, which the cell holds one at a time.
fn task_cell<F: FnOnce() -> R, R>(_: &F) -> u64 {
    TASK_HEADER + (std::mem::size_of::<F>() + std::mem::size_of::<R>()) as u64
}

/// Who keeps a credit a store's hold hands out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keeper {
    /// The store: the credit comes back, and goes with what it covers.
    Store,
    /// The runtime the store's tasks run on, for task cells: the scheduler
    /// frees a cell at a point no public API shows, so the hold keeps the
    /// credit until that runtime has ended and hands back a token.
    Runtime,
}

/// A store's hold: asked for bytes and who keeps their credit.
type Hold = Box<dyn FnMut(u64, Keeper) -> std::io::Result<Box<dyn Send>>>;

struct VLogInner {
    dir: PathBuf,
    max_seg_size: u64,
    /// A read-only open: shared dir lock, recovery leaves the tail untouched,
    /// and every append is refused. For N reader replicas over one directory.
    read_only: bool,
    read_segments: RefCell<Vec<ReadSegment>>,
    index: RefCell<Index>,
    cache: RefCell<S3Fifo<Bytes>>,
    /// Live on-disk bytes (padded record size) per tenant, for the disk quota.
    /// The tenant is the key's 16-byte prefix; entries drop to absent at zero.
    ///
    /// Shared across a shard set via `Arc<Mutex>` so the disk quota is GLOBAL per
    /// tenant (a tenant's keys spread over shards by hash); the lock is held only
    /// for a single map op, negligible against the append I/O around it. A
    /// standalone `VLog` gets its own counter (single shard = already global).
    tenant_disk: SharedTenantDisk,
    active: RefCell<ActiveState>,
    /// The committers of segments a rotation sealed, while they can still owe
    /// a sync for bytes a `Relaxed` batch left behind. A barrier over the
    /// store is a barrier over these too, and each leaves the list only once
    /// a flush of it has succeeded. At most [`MAX_SEALING`].
    sealing: RefCell<std::collections::VecDeque<GroupCommitter>>,
    /// Asked for a rotation's bytes before the new segment's structures are
    /// made, each answer a credit held as long as what it covers; its
    /// refusal refuses the rotation. None: nothing is asked.
    growth: RefCell<Option<Hold>>,
    /// The segment list's capacity when a hold was set, and the credit for
    /// what it has grown past that since: the list keeps its capacity, so
    /// the credit stays with it, whatever became of the rotation that grew it.
    list_growth: RefCell<(usize, Option<Box<dyn Send>>)>,
    /// Serialises segment rotation. Appends run concurrently (the shard spawns a
    /// task per request, plus the compaction/reclaim drivers), so two of them
    /// can both observe the active segment full and both try to create the same
    /// `old_id + 1` file, colliding with `EEXIST`. Rotation is rare (once per
    /// full segment), so the fast path skips the lock entirely and only a
    /// rotation pays for it; the body re-checks the fill under the lock.
    rotate_lock: Arc<tokio::sync::Mutex<()>>,
    /// Changes to the segments themselves: one retired by a compaction, one
    /// created by a rotation. The index does not see these, and a snapshot
    /// that named a segment which has since gone is no better than one whose
    /// index has moved.
    layout_revision: Cell<u64>,
    /// Signalled once a compaction has retired a segment and removed the
    /// snapshot that named it; see [`VLog::segment_retired`].
    retired_signal: tokio::sync::Notify,
    /// Segments retired by a compaction, counted: a snapshot whose capture
    /// predates one may name it.
    retired: Cell<u64>,
    /// Held by a snapshot's file write and by a compaction's removal of the
    /// old snapshot, so the two never interleave.
    snapshot_io: tokio::sync::Mutex<()>,
    /// The segments hot copies hold, and those a compaction has retired.
    pins: Arc<Mutex<crate::backup::Pins>>,
    /// Held for reading by every write from the moment it takes a timestamp
    /// to the moment its index entry is published, and for writing by
    /// `write_snapshot` while it captures.
    ///
    /// A write reserves its bytes in the active segment before it waits on the
    /// IO, and publishes its index entry after. A snapshot taken in that window
    /// would record a high-water mark covering a record its entries do not
    /// mention: recovery would resume past that record and the write, already
    /// acknowledged, would be gone. Reads are shared, so writes stay concurrent
    /// with each other and only the snapshot - which is rare - waits.
    ///
    /// Take it in the function that publishes, never around another guard of
    /// it: tokio's `RwLock` prefers writers, so a second read acquired in a
    /// task that already holds one waits for ever behind a pending snapshot.
    publication: tokio::sync::RwLock<()>,
    /// The authority over a key's value: every writer of a key holds its
    /// key's stripe from before it reads or reserves until it has published.
    /// A writer that reads the key first - APPEND, a counter update, DEL -
    /// holds it alone; a blind writer - SET, each member of a batch - shares
    /// it with other blind writers, so concurrent writes of one key still
    /// commit together. Requests run concurrently on the shard: without it a
    /// read-modify-write reads a value another writer then replaces, and
    /// writes over that write. Taken before `publication`, a batch's distinct
    /// stripes in ascending order ([`batch_stripes`]); never twice by one task.
    key_stripes: Box<[tokio::sync::RwLock<()>]>,
    /// How many times a writer found its key's stripe held and waited: what
    /// tells a test a request is waiting on the authority, not on IO.
    #[cfg(test)]
    stripe_waits: Cell<u64>,
    clock: Cell<u64>,
    /// The `(hwm, hwm_offset)` of the snapshot this store recovered from, and
    /// the keys the replay of the log tail touched after it. Together they say
    /// exactly which keys a caller's own cache, stamped with the same pair,
    /// must not trust. `None` means recovery did not use a snapshot (or the
    /// tail was too long to track), so no such cache is usable.
    recovered: Option<RecoveredFrom>,
    /// What the open that produced this state cost, for a gate to report.
    recovery_cost: RecoveryCost,
    /// The revision the last snapshot to succeed describes, and the position
    /// it covers. `None` until one has. Advanced only after the file is on
    /// disk: a snapshot that failed covers nothing, and changes that arrived
    /// while it was being written belong to the next one.
    ///
    /// The position is kept because a caller that skips writing still has
    /// derived state to stamp with it - a snapshot already saved is still the
    /// snapshot their work belongs to.
    snapshotted: Cell<Option<Saved>>,
    /// Exclusive advisory lock on the store directory, held for the lifetime of
    /// the open store so a second process cannot open it concurrently and race
    /// appends into the same segments. Released when the last holder drops it
    /// (or the process exits). Declared last so it is dropped after the rest of
    /// the store state.
    ///
    /// Shared, because a rotation's blocking preparation is one of those
    /// holders: it can outlive the store that started it - a cancelled caller
    /// and a dropped store leave it running - and while it is still creating
    /// and preallocating a segment, no second process may open this directory
    /// and start writing into the same one.
    _lock: Arc<skeg_platform::DirLock>,
}

/// Where recovery started and what it had to replay on top.
///
/// A caller that keeps its own derived state on disk (the vindex payload
/// index) can stamp it with `stamp` and, at open, reuse every entry whose key
/// is absent from `tail_keys`. Anything the tail touched changed after the
/// stamp and has to be read again.
pub struct RecoveredFrom {
    /// `(hwm segment id, hwm_offset)` of the snapshot recovery seeded from.
    pub stamp: (u64, u64),
    /// Keys written or deleted after that point.
    pub tail_keys: AHashSet<Vec<u8>>,
}

/// One bit of `IndexEntry`'s padding, borrowed by recovery's builder to mark a
/// winner that is a tombstone.
///
/// The builder keeps tombstones in the table until the scan ends - dropping one
/// early would let an older record met afterwards resurrect its key - and has to
/// tell them apart at the end. Re-reading every winner to learn its kind would
/// be one read per key; this costs nothing and is gone before the table is
/// handed over. `_pad` is zero everywhere else and is not persisted.
const RECOVERY_TOMBSTONE_FLAG: u16 = 1;

/// Set on a winner whose timestamp the builder could not carry; its record is
/// read when it has to be compared.
const RECOVERY_TS_UNCARRIED_FLAG: u16 = 2;

/// Timestamps below this are carried in the table itself.
///
/// While the builder holds a winner, its entry's `fingerprint` and `_pad` are
/// free - the fingerprint is the key's hash and `finish` computes it again -
/// and they hold the winner's timestamp: the low 32 bits in `fingerprint`, the
/// next 14 in `_pad` above the two flag bits. A comparison then costs no read
/// and the table no byte. The timestamp is a write counter, so 2^46 is out of
/// reach; a store past it is compared by reading, as before.
const RECOVERY_CARRIED_TS_LIMIT: u64 = 1 << 46;

/// How many record positions the builder remembers at most, to avoid
/// re-reading the same winner over and over. Direct-mapped, 24 bytes a slot:
/// a megabyte and a half at most, a slot per key below that
/// ([`recovery_cache_slots`]).
const RECOVERY_META_SLOTS: usize = 1 << 16;

/// The fewest slots a cache holds once it holds any.
const RECOVERY_META_MIN_SLOTS: usize = 64;

/// The winners' cache for `records` records under `ceiling` slots: none for
/// none, else a slot per record rounded up to a power of two.
fn recovery_cache_slots(records: u64, ceiling: usize) -> usize {
    if records == 0 || ceiling == 0 {
        return 0;
    }
    let wanted = usize::try_from(records)
        .unwrap_or(usize::MAX)
        .max(RECOVERY_META_MIN_SLOTS);
    wanted
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
        .min(ceiling)
}

/// Where a record lives, as one number: the key of the metadata cache.
const fn record_position(segment: u16, offset: u32) -> u64 {
    ((segment as u64) << 32) | offset as u64
}

/// A fixed-size memory of `position -> (timestamp, kind)`.
///
/// An accelerator and never a source: a miss is a read, a collision is a miss,
/// and there is no branch that assumes a timestamp it did not see. Direct
/// mapped, so it holds no key twice and cannot grow.
struct RecordMetaCache {
    /// `(position, ts, kind)`, with [`RecordMetaCache::EMPTY`] for a free slot.
    slots: Vec<(u64, u64, RecordKind)>,
    /// The most slots it grows to.
    ceiling: usize,
}

impl RecordMetaCache {
    fn bytes(&self) -> u64 {
        (self.slots.capacity() * std::mem::size_of::<(u64, u64, RecordKind)>()) as u64
    }

    /// No record can live here: a position's low 32 bits are an offset into a
    /// segment, and its high bits a segment id.
    const EMPTY: u64 = u64::MAX;

    /// Empty, growing with the records read up to `ceiling` slots.
    fn with_ceiling(ceiling: usize) -> Self {
        Self {
            slots: Vec::new(),
            ceiling,
        }
    }

    /// Room for `records` keys. A growth starts empty - what the
    /// smaller table remembered is forgotten, a miss is only a read - and the
    /// old table goes before the new one is taken.
    fn grow_for(&mut self, records: u64) {
        let slots = recovery_cache_slots(records, self.ceiling);
        if slots > self.slots.len() {
            self.slots = Vec::new();
            self.slots = vec![(Self::EMPTY, 0, RecordKind::Scalar); slots];
        }
    }

    /// Which cell a position lands in.
    ///
    /// Mixed in full, then its high bits scaled to the table: a record's
    /// offset is a multiple of 128 and its segment id lives in the high bits,
    /// so any few bits of the position alone - its low ones, or a multiply's
    /// middle ones - reach a fraction of the cells, of a small table most of
    /// all. The stored position is still compared in full, so a collision
    /// stays a miss and never an identity.
    fn slot_of(&self, position: u64) -> usize {
        // splitmix64's finaliser: every bit of the position moves every bit.
        let mut mixed = position ^ (position >> 30);
        mixed = mixed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed ^= mixed >> 27;
        mixed = mixed.wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed >> 31;
        (((mixed >> 32) * self.slots.len() as u64) >> 32) as usize
    }

    fn get(&self, position: u64) -> Option<(u64, RecordKind)> {
        if self.slots.is_empty() {
            return None;
        }
        let slot = &self.slots[self.slot_of(position)];
        (slot.0 == position).then_some((slot.1, slot.2))
    }

    fn remember(&mut self, position: u64, ts: u64, kind: RecordKind) {
        if self.slots.is_empty() {
            return;
        }
        let index = self.slot_of(position);
        self.slots[index] = (position, ts, kind);
    }
}

/// The winners of a full scan, in the table the index will own.
///
/// One table, not two. A winner's timestamp and kind live in the entry itself,
/// in the fields the builder borrows (see [`RECOVERY_CARRIED_TS_LIMIT`]), so a
/// key seen again is compared without reading the log. Only a timestamp past
/// what the entry carries is compared through the record, read or remembered.
/// Transferring the result is a move, not a copy into a second table of the
/// same size.
struct RecoveryWinners<'a> {
    winners: AHashMap<Vec<u8>, IndexEntry>,
    meta: RecordMetaCache,
    /// The most bytes the table, its keys and the cache may hold, with the
    /// transient the table's own growth costs: past it a key is not taken
    /// and `overflowed` says so. `u64::MAX` is no limit.
    limit: u64,
    /// Heap bytes of the keys held, as the allocator rounds them.
    key_bytes: u64,
    peak: u64,
    overflow: bool,
    /// Asked, with the bytes the table would then need, before a key is
    /// refused for want of room: the new limit when it can be had.
    extend: Option<Box<dyn FnMut(u64) -> Option<u64> + 'a>>,
    /// What the comparisons cost, for the caller to report: records re-read,
    /// the bytes those reads moved, and the lookups the cache answered instead.
    reads: u64,
    read_bytes: u64,
    hits: u64,
}

/// Bytes of a hash table of `capacity` usable slots holding
/// `(Vec<u8>, IndexEntry)`: eight buckets for every seven items it takes, a
/// control byte beside each.
fn table_bytes_for(capacity: usize) -> u64 {
    let buckets = (capacity as u64).saturating_mul(8) / 7 + 1;
    buckets.saturating_mul((std::mem::size_of::<(Vec<u8>, IndexEntry)>() + 1) as u64)
}

/// What the allocator hands out for a key of `len` bytes: the length and a
/// header, to the next sixteen.
fn key_block_bytes(len: usize) -> u64 {
    ((len as u64) + 8).next_multiple_of(16)
}

/// What a recovery cost beyond the state it produced.
///
/// A gain in memory paid for with reads is not a gain until both are on the
/// table, so the numbers leave recovery together: the comparisons that had to
/// re-read a record, the bytes they moved, the comparisons the cache answered
/// instead, and how long the open took.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecoveryCost {
    /// Records re-read to compare two versions of one key.
    pub rereads: u64,
    /// Bytes those re-reads moved.
    pub reread_bytes: u64,
    /// Comparisons the metadata cache answered without a read.
    pub cache_hits: u64,
    /// Wall time of the open that produced this.
    pub elapsed: std::time::Duration,
    /// True when the snapshot was abandoned and the whole log was read.
    pub full_scan: bool,
    /// Times the log was read from its first byte: one unless the table that
    /// holds the winners would not fit the scan's limit.
    pub passes: u32,
    /// The most bytes the scan held at once for its winners, the live entries
    /// it had already set aside and the index it was about to build.
    pub peak_bytes: u64,
    /// Bytes of the log's records read, over all passes.
    pub scanned_bytes: u64,
}

impl<'a> RecoveryWinners<'a> {
    fn new(meta_slots: usize) -> Self {
        Self {
            winners: AHashMap::new(),
            meta: RecordMetaCache::with_ceiling(meta_slots),
            limit: u64::MAX,
            key_bytes: 0,
            peak: 0,
            overflow: false,
            extend: None,
            reads: 0,
            read_bytes: 0,
            hits: 0,
        }
    }

    fn set_limit(&mut self, bytes: u64) {
        self.limit = bytes;
    }

    /// Let the table's limit grow, by what `ask` is lent, rather than start
    /// at a limit that is only a ceiling.
    fn set_extend(&mut self, ask: impl FnMut(u64) -> Option<u64> + 'a) {
        self.extend = Some(Box::new(ask));
    }

    /// Whether a key was refused for want of room: what this table holds is
    /// then not the winners of its share of the log.
    fn overflowed(&self) -> bool {
        self.overflow
    }

    /// The most bytes this table has held, growth included.
    fn peak_bytes(&self) -> u64 {
        self.peak
    }

    fn len(&self) -> usize {
        self.winners.len()
    }

    /// Bytes of the table's slots at its present capacity.
    fn table_bytes(&self) -> u64 {
        table_bytes_for(self.winners.capacity())
    }

    /// What holding one more key of `key_len` bytes asks of the process: the
    /// table, the key blocks and the cache as they would stand, and, when the
    /// insert grows the table, the old slots and the new ones at once.
    fn projected(&self, key_len: usize) -> u64 {
        let table = self.table_bytes();
        let transient = if self.winners.len() == self.winners.capacity() {
            table.saturating_add(table_bytes_for(self.winners.capacity().max(3) * 2 + 1))
        } else {
            table
        };
        transient
            .saturating_add(self.key_bytes)
            .saturating_add(key_block_bytes(key_len))
            .saturating_add(self.meta.bytes())
    }

    /// The timestamp of the record `entry` points at, from the cache or from
    /// the log.
    ///
    /// # Errors
    ///
    /// Returns an error if the segment is missing, the read fails, or the
    /// record does not decode. None of those is "no record": recovery cannot
    /// decide a winner it could not read, and says so instead of guessing.
    fn timestamp_of(
        &mut self,
        entry: IndexEntry,
        segments: &[ReadSegment],
    ) -> Result<(u64, RecordKind)> {
        let position = record_position(entry.segment_id, entry.offset);
        if let Some(found) = self.meta.get(position) {
            self.hits += 1;
            return Ok(found);
        }
        let file = segment_at(segments, entry.segment_id)
            .map(|s| &s.file)
            .ok_or(Error::InvalidRecord {
                msg: "recovery lost the segment a winner lives in",
            })?;
        let mut buf = vec![0u8; entry.size as usize];
        let read = file.pread_sync(u64::from(entry.offset), &mut buf)?;
        if read != buf.len() {
            return Err(Error::InvalidRecord {
                msg: "short read of a record recovery had already accepted",
            });
        }
        let record = crate::record::decode_record_ref(&buf)?;
        self.reads += 1;
        self.read_bytes += buf.len() as u64;
        self.meta.remember(position, record.ts, record.kind);
        Ok((record.ts, record.kind))
    }

    /// Offer one record. The higher timestamp wins; on equal timestamps the
    /// one already held stays, which is the rule the two-table version had.
    ///
    /// # Errors
    ///
    /// Propagates a failure to re-read the record currently winning the key.
    fn offer(
        &mut self,
        key: &[u8],
        entry: IndexEntry,
        ts: u64,
        kind: RecordKind,
        segments: &[ReadSegment],
    ) -> Result<()> {
        let marked = Self::carry(entry, ts, kind);
        match self.winners.get(key) {
            None => {
                if self.overflow {
                    return Ok(());
                }
                let projected = self.projected(key.len());
                if projected > self.limit {
                    match self.extend.as_mut().and_then(|ask| ask(projected)) {
                        Some(limit) if projected <= limit => self.limit = limit,
                        _ => {
                            self.overflow = true;
                            return Ok(());
                        }
                    }
                }
                self.peak = self.peak.max(projected);
                self.key_bytes += key_block_bytes(key.len());
                if ts >= RECOVERY_CARRIED_TS_LIMIT {
                    // A slot per key: what it remembers is each key's winner.
                    self.meta.grow_for(self.winners.len() as u64 + 1);
                    self.meta
                        .remember(record_position(entry.segment_id, entry.offset), ts, kind);
                }
                self.winners.insert(key.to_vec(), marked);
            }
            Some(&held) => {
                let held_ts = match Self::carried_ts(held) {
                    Some(held_ts) => held_ts,
                    None => self.timestamp_of(held, segments)?.0,
                };
                if ts > held_ts {
                    if ts >= RECOVERY_CARRIED_TS_LIMIT {
                        self.meta.remember(
                            record_position(entry.segment_id, entry.offset),
                            ts,
                            kind,
                        );
                    }
                    // The key is already there: overwrite the entry and keep
                    // the key bytes that are already in the table.
                    if let Some(slot) = self.winners.get_mut(key) {
                        *slot = marked;
                    }
                }
            }
        }
        Ok(())
    }

    /// `entry` as the table holds it: the record's timestamp in the two fields
    /// the builder borrows, and whether it is a tombstone.
    fn carry(entry: IndexEntry, ts: u64, kind: RecordKind) -> IndexEntry {
        let tombstone = if kind == RecordKind::Tombstone {
            RECOVERY_TOMBSTONE_FLAG
        } else {
            0
        };
        if ts < RECOVERY_CARRIED_TS_LIMIT {
            IndexEntry {
                fingerprint: ts as u32,
                _pad: tombstone | (((ts >> 32) as u16) << 2),
                ..entry
            }
        } else {
            IndexEntry {
                fingerprint: 0,
                _pad: tombstone | RECOVERY_TS_UNCARRIED_FLAG,
                ..entry
            }
        }
    }

    /// The timestamp a held entry carries, if it carries one.
    fn carried_ts(entry: IndexEntry) -> Option<u64> {
        (entry._pad & RECOVERY_TS_UNCARRIED_FLAG == 0)
            .then(|| u64::from(entry.fingerprint) | (u64::from(entry._pad >> 2) << 32))
    }

    /// The index these winners make: tombstones dropped, the borrowed bit
    /// cleared, the table moved rather than copied. The table is then cut to
    /// the live entries when the room for the smaller table beside the larger
    /// one is within `room`: the copy happens after the peak, never in it.
    fn finish(mut self, room: u64) -> Index {
        self.winners
            .retain(|_, entry| entry._pad & RECOVERY_TOMBSTONE_FLAG == 0);
        for (key, entry) in &mut self.winners {
            entry.fingerprint = fingerprint(key);
            entry._pad = 0;
        }
        let slack = self.winners.capacity() > self.winners.len() + self.winners.len() / 4;
        let both = self
            .table_bytes()
            .saturating_add(table_bytes_for(self.winners.len()));
        if slack && both <= room {
            self.winners.shrink_to_fit();
        }
        Index::from_map(self.winners)
    }

    /// This table's live entries moved into `out`, the keys with them, and
    /// their bytes added to `bytes`; the table, with its tombstones, is
    /// dropped by the caller.
    fn finish_into(mut self, out: &mut Vec<(Vec<u8>, IndexEntry)>, bytes: &mut u64) {
        self.winners
            .retain(|_, entry| entry._pad & RECOVERY_TOMBSTONE_FLAG == 0);
        out.reserve(self.winners.len());
        for (key, mut entry) in self.winners.drain() {
            entry.fingerprint = fingerprint(&key);
            entry._pad = 0;
            *bytes +=
                key_block_bytes(key.len()) + std::mem::size_of::<(Vec<u8>, IndexEntry)>() as u64;
            out.push((key, entry));
        }
    }
}

/// A share of the keys by the top bits of their hash: `bits` of them equal to
/// `prefix`. Every version of a key, tombstones included, hashes the same, so
/// a share holds a key whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HashSlice {
    bits: u8,
    prefix: u64,
}

impl HashSlice {
    const WHOLE: Self = Self { bits: 0, prefix: 0 };
    /// Finer than this and a share is one hash prefix of that many bits: a
    /// table that does not fit it is a limit nothing can meet.
    const MAX_BITS: u8 = 32;

    fn holds(self, key: &[u8]) -> bool {
        self.bits == 0
            || xxhash_rust::xxh3::xxh3_64(key) >> (64 - u32::from(self.bits)) == self.prefix
    }

    fn halves(self) -> Option<(Self, Self)> {
        (self.bits < Self::MAX_BITS).then(|| {
            let bits = self.bits + 1;
            (
                Self {
                    bits,
                    prefix: self.prefix << 1,
                },
                Self {
                    bits,
                    prefix: (self.prefix << 1) | 1,
                },
            )
        })
    }
}

/// A recovery that cannot be done within its limits: an `OutOfMemory` I/O
/// error whose message says which limit and by how much.
fn scan_refused(msg: String) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::OutOfMemory,
        format!("recovery refused: {msg}"),
    ))
}

/// Ceiling on the memory one recovery will spend summarising the log after a
/// snapshot. Past it the snapshot is abandoned and the whole log is read.
///
/// A long tail means the snapshot is stale, so the full scan is the honest
/// path; holding an unbounded summary to avoid it would trade a slow open for
/// an unbounded allocation at the worst possible moment. Bounded in bytes and
/// not in keys because key length is not fixed: a million keys is a small
/// summary or a huge one depending on what is in them.
pub const MAX_TRACKED_TAIL_BYTES: usize = 64 << 20;

/// Where an open reads a store's files from.
#[derive(Clone, Copy)]
pub enum Root<'a> {
    /// By path, as every open has.
    Path(&'a Path),
    /// Beneath a directory the caller holds open: each file opened relative
    /// to it, no link on the way, a regular file or an error - never waited
    /// on, never one a path names after the caller took the directory.
    Dir(&'a skeg_platform::Dir),
}

impl Root<'_> {
    fn segments(self) -> std::io::Result<Vec<u16>> {
        match self {
            Root::Path(p) => list_segments(p),
            Root::Dir(d) => crate::segment::list_segments_beneath(d),
        }
    }

    /// Visit each segment's id, holding nothing.
    fn each_segment(self, f: &mut dyn FnMut(u16) -> std::io::Result<()>) -> std::io::Result<()> {
        match self {
            Root::Path(p) => {
                for entry in std::fs::read_dir(p)? {
                    let name = entry?.file_name();
                    if let Some(id) = crate::segment::segment_id_of(name.as_encoded_bytes()) {
                        f(id)?;
                    }
                }
                Ok(())
            }
            Root::Dir(d) => d.for_each_entry(|name, kind| {
                if let Some(id) = crate::segment::segment_id_of(name) {
                    if kind != skeg_platform::Kind::File {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            format!("segment {id} is not a regular file"),
                        ));
                    }
                    f(id)?;
                }
                Ok(())
            }),
        }
    }

    /// The segments' ids, counted first and then kept in a list of that
    /// exact capacity, `hold` asked for it - the total with `held` - before
    /// it is allocated. A directory that grew between the two passes is an
    /// error.
    pub(crate) fn segments_held(
        self,
        held: u64,
        hold: &mut dyn FnMut(u64) -> std::ops::ControlFlow<()>,
    ) -> std::io::Result<Vec<u16>> {
        let mut n = 0usize;
        self.each_segment(&mut |_| {
            n += 1;
            Ok(())
        })?;
        let total = held.saturating_add(2 * n as u64);
        if hold(total).is_break() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                format!("holding {total} bytes was refused"),
            ));
        }
        let mut ids = Vec::with_capacity(n);
        self.each_segment(&mut |id| {
            if ids.len() == n {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "segments appeared while they were listed",
                ));
            }
            ids.push(id);
            Ok(())
        })?;
        ids.sort_unstable();
        Ok(ids)
    }

    pub(crate) fn open_segment(self, id: u16) -> std::io::Result<PlatformFile> {
        match self {
            Root::Path(p) => PlatformFile::open_read_only(&segment_path(p, id)),
            Root::Dir(d) => PlatformFile::from_read_only(
                d.open_beneath(Path::new(&crate::segment::segment_file_name(id)))?,
            ),
        }
    }

    /// The snapshot file's length, whatever it holds; 0 for none.
    fn snapshot_len(self) -> std::io::Result<u64> {
        match self {
            Root::Path(p) => Ok(snapshot::snapshot_path(p).metadata().map_or(0, |m| m.len())),
            Root::Dir(d) => Ok(match snapshot::open_beneath(d)? {
                Some(f) => f.metadata()?.len(),
                None => 0,
            }),
        }
    }

    /// The snapshot file, opened; `None` when there is none.
    fn snapshot_file(self) -> std::io::Result<Option<std::fs::File>> {
        match self {
            Root::Path(p) => match std::fs::File::open(snapshot::snapshot_path(p)) {
                Ok(f) => Ok(Some(f)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e),
            },
            Root::Dir(d) => snapshot::open_beneath(d),
        }
    }

    fn read_snapshot(self) -> std::io::Result<Option<snapshot::Snapshot>> {
        match self {
            Root::Path(p) => Ok(snapshot::read(p)),
            Root::Dir(d) => snapshot::read_beneath(d),
        }
    }
}

/// A place in the walk of the live keys by their records: a segment, an
/// offset in it, and the keys the walk took before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct KeyCursor {
    pub segment: u16,
    pub offset: u64,
    pub taken: u64,
}

impl KeyCursor {
    /// The walk's start.
    pub const START: Self = Self {
        segment: 0,
        offset: 0,
        taken: 0,
    };
}

/// Where a [`VLog::key_window`] stopped in the walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyWindow {
    /// The index's revision the window was read at.
    pub revision: u64,
    /// Where the walk resumes; `None` once every segment is read.
    pub next: Option<KeyCursor>,
    /// Nothing taken short of the end: the bytes the next key, or the read
    /// of its record, needs.
    pub need: Option<usize>,
    /// Records read to find the window, those no key points to included.
    pub scanned: u64,
}

pub use crate::window::window_take;

/// What opening the store in a directory can hold, known before it is
/// opened: a caller that has to reserve memory for the open reserves this.
///
/// From the files, without holding anything that grows with them: one pass
/// over the snapshot through a small buffer ([`snapshot::stats`]), and the
/// records recovery will read counted as they are read. A record counts as
/// a key even when a later one supersedes it, so the keys are an upper
/// bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenBound {
    /// Keys the index can hold once open, at most.
    pub keys: u64,
    /// Their bytes, at most.
    pub key_bytes: u64,
    /// What recovery holds beside the index while it opens, at most: the
    /// snapshot read whole and decoded, the tail's summary.
    pub scratch: u64,
    /// What the open store holds beside its index for as long as it is
    /// open: its own structures and one open file per segment.
    pub resident: u64,
    /// Recovery will start from the snapshot. Otherwise it scans every
    /// segment, and the bound is the scan's: every record of every segment.
    pub from_snapshot: bool,
}

/// [`OpenBound::resident`]: a store's own structures, and each segment's.
// An allowance for a store's own structures, most of it one buffer the
// first read allocates; a caller's allocator check fails if they outgrow it.
const OPEN_FIXED: u64 = 256 << 10;
pub(crate) const OPEN_PER_SEGMENT: u64 = 4 << 10;

/// [`OpenBound`] of a store not there yet: what opening it makes holds no
/// key, scans nothing, and keeps its own structures.
#[must_use]
pub fn empty_open_bound() -> OpenBound {
    OpenBound {
        keys: 0,
        key_bytes: 0,
        scratch: 0,
        resident: OPEN_FIXED,
        from_snapshot: false,
    }
}

/// [`OpenBound`] of the store in `dir`.
///
/// Reads what recovery will read (the snapshot's file, then the segments
/// past it, or every segment when recovery will not start from the snapshot)
/// one window at a time, counting records and their keys without keeping
/// any. Holds [`crate::segment::SCAN_WINDOW`] while it reads; a record
/// larger than the scan's chunk widens it, which
/// [`open_bound_within`] asks its caller before.
///
/// # Errors
///
/// An I/O error listing, measuring or reading the segments or the snapshot.
pub fn open_bound(dir: &Path) -> std::io::Result<OpenBound> {
    open_bound_in(Root::Path(dir))
}

/// [`open_bound`] reading where the open will read.
///
/// # Errors
///
/// As [`open_bound`]; beneath a directory, also a file there that is not a
/// regular file.
pub fn open_bound_in(root: Root<'_>) -> std::io::Result<OpenBound> {
    open_bound_within(root, &mut |_| std::ops::ControlFlow::Continue(()))
}

/// [`open_bound_in`], asking `grow` before its scan's window grows past the
/// chunk for a larger record: the bytes the window would hold, read from the
/// record's header before any is allocated. Refused, the measure stops with
/// an [`std::io::ErrorKind::OutOfMemory`] error naming the window.
///
/// # Errors
///
/// As [`open_bound_in`]; the window refused.
pub fn open_bound_within(
    root: Root<'_>,
    hold: &mut dyn FnMut(u64) -> std::ops::ControlFlow<()>,
) -> std::io::Result<OpenBound> {
    measure(root, hold, None).map(|(bound, _, _)| bound)
}

/// [`open_bound_within`], each key counted in its [`crate::partition`]
/// bucket: what any partition of the store holds when it opens alone
/// ([`PartitionedBound::of`]). Its counts are [`PARTITIONED_BOUND_BYTES`],
/// held by the caller.
///
/// # Errors
///
/// As [`open_bound_within`].
pub fn open_bound_partitioned(
    root: Root<'_>,
    hold: &mut dyn FnMut(u64) -> std::ops::ControlFlow<()>,
) -> std::io::Result<PartitionedBound> {
    let mut counts = Box::new(([(0u64, 0u64); KEY_BUCKETS], [(0u64, 0u64); KEY_BUCKETS]));
    let (whole, windows, read_bytes) = measure(root, hold, Some((&mut counts.0, &mut counts.1)))?;
    Ok(PartitionedBound {
        whole,
        counts,
        windows,
        read_bytes,
    })
}

/// What a [`PartitionedBound`] holds.
pub const PARTITIONED_BOUND_BYTES: u64 = (2 * std::mem::size_of::<BucketCounts>()) as u64;

/// A store's [`OpenBound`] with its keys counted by bucket: the snapshot's
/// entries and the records recovery reads past it, or every record when it
/// reads every segment.
pub struct PartitionedBound {
    /// The bound of the whole store.
    pub whole: OpenBound,
    /// `(snapshot entries, records)` by bucket.
    counts: Box<(BucketCounts, BucketCounts)>,
    /// What the scan holds beside the records it keeps.
    windows: u64,
    /// The bytes a partition's recovery reads: the records it scans, and
    /// the snapshot when it starts from one.
    pub read_bytes: u64,
}

impl PartitionedBound {
    /// What opening only `part` of the store holds
    /// ([`VLog::open_read_only_part`]): the bound's keys and scratch for that
    /// partition's buckets, recovery taking the path the whole bound took. A
    /// partition read from the snapshot streams the snapshot through
    /// [`snapshot::READ_PART_WORKING`] and keeps only its entries; one read
    /// from every segment never reads the snapshot.
    #[must_use]
    pub fn of(&self, part: KeyPartition) -> OpenBound {
        let (records, record_bytes) = part.sum(&self.counts.1);
        if !self.whole.from_snapshot {
            let winners = (recovery_cache_slots(records, RECOVERY_META_SLOTS)
                * std::mem::size_of::<(u64, u64, RecordKind)>()) as u64;
            return OpenBound {
                keys: records,
                key_bytes: record_bytes,
                scratch: self.windows.saturating_add(winners),
                resident: self.whole.resident,
                from_snapshot: false,
            };
        }
        let (entries, entry_bytes) = part.sum(&self.counts.0);
        let decoded = snapshot::READ_PART_WORKING
            .saturating_add(
                entries.saturating_mul(std::mem::size_of::<(Vec<u8>, IndexEntry)>() as u64),
            )
            .saturating_add(entry_bytes);
        let summary = record_bytes
            .saturating_mul(2)
            .saturating_add(records.saturating_mul(TAIL_SUMMARY_OVERHEAD as u64));
        OpenBound {
            keys: entries.saturating_add(records),
            key_bytes: entry_bytes.saturating_add(record_bytes),
            scratch: decoded.saturating_add(summary).saturating_add(self.windows),
            resident: self.whole.resident,
            from_snapshot: true,
        }
    }

    /// The snapshot entries `part` holds, at most.
    #[must_use]
    pub fn snapshot_entries(&self, part: KeyPartition) -> u64 {
        part.sum(&self.counts.0).0
    }
}

/// The bound, and what its scan holds beside the records it keeps; with
/// `buckets`, `(snapshot entries, records)` counted by bucket.
fn measure(
    root: Root<'_>,
    hold: &mut dyn FnMut(u64) -> std::ops::ControlFlow<()>,
    buckets: Option<(&mut BucketCounts, &mut BucketCounts)>,
) -> std::io::Result<(OpenBound, u64, u64)> {
    let (snapshot_buckets, record_buckets) = match buckets {
        Some((s, r)) => (Some(s), Some(r)),
        None => (None, None),
    };
    // What the measure itself keeps while it reads: the segments' ids, then
    // the ids the snapshot names - each asked for before it is allocated.
    let ids = root.segments_held(0, hold)?;
    let mut kept = 2 * ids.capacity() as u64;
    let snap = match root {
        Root::Path(p) => snapshot::stats_held(p, kept, hold, snapshot_buckets)?,
        Root::Dir(d) => snapshot::stats_beneath_held(d, kept, hold, snapshot_buckets)?,
    };
    kept = kept.saturating_add(
        snap.as_ref()
            .map_or(0, |st| 2 * st.segments.capacity() as u64),
    );
    let resident = OPEN_FIXED.saturating_add(OPEN_PER_SEGMENT.saturating_mul(ids.len() as u64));
    // Records and key bytes from `start` of segment `id` to where its records end.
    let largest = std::cell::Cell::new(0u64);
    // The widest window the scan asked for, decoded or not: recovery's scan
    // takes the same window over the same records, before it decodes them.
    // None without a scan.
    let widest = std::cell::Cell::new(0u64);
    // The widest tail check: a segment whose records end before the file
    // does has the rest read for zeros once its window is gone.
    let zero_widest = std::cell::Cell::new(0u64);
    // The most a scan holds of the records it read beside its window: one
    // copied out, or a batch's members held until the batch completes, with
    // their slots ([`BatchGate`]).
    let batch = std::cell::Cell::new(0u64);
    let hold = std::cell::RefCell::new(hold);
    let record_buckets = std::cell::RefCell::new(record_buckets);
    // The records' bytes the last pass read.
    let scanned = std::cell::Cell::new(0u64);
    let read = |pf: &PlatformFile, start: u64| -> std::io::Result<(u64, u64)> {
        let (mut records, mut keys) = (0u64, 0u64);
        // As recovery's own gate for this segment holds them.
        let mut gate = GateHeld::default();
        let (end, stop) = crate::segment::for_each_record_within(
            pf,
            start,
            |want| {
                widest.set(widest.get().max(want as u64));
                (hold.borrow_mut())(kept.saturating_add(want as u64))
            },
            |_, rec| {
                records += 1;
                keys += rec.key.len() as u64;
                if let Some(b) = record_buckets.borrow_mut().as_deref_mut() {
                    crate::partition::count(
                        b,
                        xxhash_rust::xxh3::xxh3_64(rec.key),
                        rec.key.len() as u64,
                    );
                }
                largest.set(
                    largest
                        .get()
                        .max(padded_record_size(rec.key.len(), rec.value.len()) as u64),
                );
                scanned.set(
                    scanned
                        .get()
                        .saturating_add(padded_record_size(rec.key.len(), rec.value.len()) as u64),
                );
                batch.set(
                    batch
                        .get()
                        .max(gate.feed(rec.kind, rec.key.len(), rec.value)),
                );
                std::ops::ControlFlow::Continue(())
            },
        )?;
        if stop != crate::segment::ScanStop::EndOfFile {
            zero_widest.set(
                zero_widest
                    .get()
                    .max(crate::verify::zero_check_bytes(end, pf.size()?) as u64),
            );
        }
        if let crate::segment::ScanStop::WindowRefused { window } = stop {
            return Err(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                format!("a scan window of {window} bytes was refused"),
            ));
        }
        Ok((records, keys))
    };
    // What recovery's own scan holds while it reads, beside what it keeps of
    // the records: its window - the widest the measure's scan asked for, over
    // the same records - with `beside` alongside, or the tail check after it,
    // whichever is more.
    let windows = |beside: u64| {
        batch
            .get()
            .saturating_add(widest.get().saturating_add(beside).max(zero_widest.get()))
    };
    // Read whole and decoded, whether or not recovery then uses it. A file
    // that does not decode is refused before anything is allocated for it.
    let decoded = match &snap {
        None => root.snapshot_len()?,
        Some(st) => st
            .file_bytes
            .saturating_add(
                st.entries
                    .saturating_mul(std::mem::size_of::<(Vec<u8>, IndexEntry)>() as u64),
            )
            .saturating_add(st.key_bytes),
    };
    let scan = |scratch: u64| -> std::io::Result<(OpenBound, u64, u64)> {
        // Every record counted again, the tail's among them.
        if let Some(b) = record_buckets.borrow_mut().as_deref_mut() {
            b.fill((0, 0));
        }
        scanned.set(0);
        let (mut keys, mut key_bytes) = (0u64, 0u64);
        for &id in &ids {
            let (r, k) = read(&root.open_segment(id)?, 0)?;
            keys = keys.saturating_add(r);
            key_bytes = key_bytes.saturating_add(k);
        }
        // A full scan decides winners with a cache of a slot per key - every
        // record read counted as one, at most - and rereads a record at a time, the largest at most, inside its scan.
        let winners = (recovery_cache_slots(keys, RECOVERY_META_SLOTS)
            * std::mem::size_of::<(u64, u64, RecordKind)>()) as u64;
        let held = windows(largest.get());
        let scratch = scratch.saturating_add(held).saturating_add(winners);
        Ok((
            OpenBound {
                keys,
                key_bytes,
                scratch,
                resident,
                from_snapshot: false,
            },
            held,
            scanned.get(),
        ))
    };
    let Some(st) = snap.filter(|st| st.segments.iter().all(|id| ids.binary_search(id).is_ok()))
    else {
        return scan(decoded);
    };
    let (mut tail_keys, mut tail_key_bytes) = (0u64, 0u64);
    for &id in ids.iter().filter(|id| **id >= st.hwm) {
        let pf = root.open_segment(id)?;
        let len = pf.size()?;
        let start = if id == st.hwm && st.hwm_offset <= len {
            st.hwm_offset
        } else {
            0
        };
        let (r, k) = read(&pf, start)?;
        tail_keys = tail_keys.saturating_add(r);
        tail_key_bytes = tail_key_bytes.saturating_add(k);
    }
    // The tail's summary, as recovery charges it: past its ceiling recovery
    // abandons it for the full scan.
    let summary = tail_key_bytes
        .saturating_mul(2)
        .saturating_add(tail_keys.saturating_mul(TAIL_SUMMARY_OVERHEAD as u64));
    if summary > MAX_TRACKED_TAIL_BYTES as u64 {
        return scan(decoded.saturating_add(MAX_TRACKED_TAIL_BYTES as u64));
    }
    Ok((
        OpenBound {
            keys: st.entries.saturating_add(tail_keys),
            key_bytes: st.key_bytes.saturating_add(tail_key_bytes),
            scratch: decoded.saturating_add(summary).saturating_add(windows(0)),
            resident,
            from_snapshot: true,
        },
        windows(0),
        scanned.get().saturating_add(st.file_bytes),
    ))
}

/// What a scan holds of the records it read beside its window, kept in step
/// with a [`BatchGate`] record by record: the record copied out, and the
/// members of a batch held until it completes, with their slots.
#[derive(Default)]
struct GateHeld {
    expect: usize,
    members: usize,
    member_bytes: u64,
    most_members: usize,
}

impl GateHeld {
    /// One record of `kind`, its key `key_len` bytes and its `value`, as the
    /// scan copies it and feeds it to the gate: what is held at once.
    fn feed(&mut self, kind: RecordKind, key_len: usize, value: &[u8]) -> u64 {
        let owned = (key_len + value.len()) as u64;
        if kind == RecordKind::BatchBegin {
            // Copied while the members of a batch it cuts short are still
            // held: the gate lets them go only once it has the header.
            let held = self
                .member_bytes
                .saturating_add(pending_slot_bytes(self.most_members))
                .saturating_add(owned);
            self.expect = value
                .get(..4)
                .and_then(|b| b.try_into().ok())
                .map_or(0, u32::from_le_bytes) as usize;
            (self.members, self.member_bytes) = (0, 0);
            return held;
        }
        if self.expect > 0 {
            self.members += 1;
            self.member_bytes += owned;
            self.most_members = self.most_members.max(self.members);
            let held = self
                .member_bytes
                .saturating_add(pending_slot_bytes(self.most_members));
            if self.members == self.expect {
                (self.expect, self.members, self.member_bytes) = (0, 0, 0);
            }
            return held;
        }
        owned.saturating_add(pending_slot_bytes(self.most_members))
    }
}

/// The slots of a [`BatchGate`]'s pending list that has held `members` at
/// once: the vector's capacity, and the one it grew from while it moved.
fn pending_slot_bytes(members: usize) -> u64 {
    if members == 0 {
        return 0;
    }
    let mut cap = 4usize;
    while cap < members {
        cap *= 2;
    }
    let held = if cap > 4 { cap + cap / 2 } else { cap };
    (held * std::mem::size_of::<(u64, crate::record::Record)>()) as u64
}

/// What summarising one key of the tail costs beyond the key's own bytes: the
/// `Vec` and the winning record in the table (~56 bytes plus the table's
/// slack), and the entry in the key set handed to a caller afterwards.
const TAIL_SUMMARY_OVERHEAD: usize = 128;

/// What one key of the tail costs the summary, in memory.
///
/// The key's bytes count TWICE because both the winners table and the key set
/// built from it hold a copy, and the fixed part is charged even for an empty
/// key: the ceiling has to bound the number of entries as well as the key
/// material, or a few million short keys would sail past a limit expressed in
/// key bytes alone.
const fn tail_summary_cost(key_len: usize) -> usize {
    2 * key_len + TAIL_SUMMARY_OVERHEAD
}

/// A per-tenant live-disk-byte counter shared across a shard set, so the disk
/// quota is global per tenant. Create with [`new_shared_disk`].
pub type SharedTenantDisk = Arc<Mutex<TenantDisk>>;

/// Asked to make the credit it holds for a [`TenantDisk`]'s table this many
/// bytes in all: more before the table grows, an error refusing the growth;
/// less once the old table is gone. It keeps the credit, and goes after the
/// table does.
pub type TableHold = Box<dyn FnMut(u64) -> std::io::Result<()> + Send>;

/// Live disk bytes per tenant. Its table only grows, one way: a tenant's
/// entry goes at zero and the capacity stays.
#[derive(Default)]
pub struct TenantDisk {
    counts: AHashMap<u128, u64>,
    /// The table's slots as last grown: entries going leave tombstones that
    /// lower `capacity()`, never its allocation.
    slots: usize,
    credit: u64,
    /// After the table, so it goes after it.
    hold: Option<TableHold>,
    /// What one shard's full-scan recovery may hold, and the passes over the
    /// log it may take to stay under it; the defaults when unset.
    scan_limit: Option<u64>,
    scan_max_passes: Option<u32>,
    /// Where a full scan asks for the bytes it holds, when something else
    /// shares the process's memory with it.
    scan_credit: Option<ScanCredit>,
}

/// What a full scan holds on loan: the bytes it has asked for in all, given
/// back when the loan is dropped.
pub trait ScanLoan: Send {
    /// Hold `bytes` in all, more or fewer than before. An error refuses the
    /// growth and leaves what was held as it was.
    ///
    /// # Errors
    ///
    /// The lender has no room for `bytes`.
    fn resize(&mut self, bytes: u64) -> std::io::Result<()>;
}

/// Opens a loan for one full scan. The shards of a set open at once and the
/// source is shared by them, so what they hold together is what it lends.
pub type ScanCredit = Arc<dyn Fn() -> Box<dyn ScanLoan> + Send + Sync>;

/// The smallest step the loan grows by.
const SCAN_STEP: u64 = 64 << 10;

/// What a full-scan recovery may hold for its winners when nobody says.
pub const DEFAULT_SCAN_LIMIT: u64 = 1 << 30;

/// The most times a full-scan recovery may read the log when nobody says.
pub const DEFAULT_SCAN_MAX_PASSES: u32 = 1024;

/// What one tenant's entry costs in the table, per slot it has ALLOCATED.
const TENANT_SLOT_BYTES: usize = std::mem::size_of::<(u128, u64)>() + 1;

impl TenantDisk {
    /// Bound what each shard's full-scan recovery holds for its winners, its
    /// live entries and the index it builds, in bytes. The shards of one set
    /// open together, so the caller divides what the process can spare by
    /// their number.
    pub fn set_scan_limit(&mut self, bytes: u64) {
        self.scan_limit = Some(bytes);
    }

    /// Bound the passes a full-scan recovery may take over the log: each is a
    /// read of every segment, and the number grows as the limit shrinks.
    pub fn set_scan_max_passes(&mut self, passes: u32) {
        self.scan_max_passes = Some(passes);
    }

    /// Make full-scan recoveries ask `credit` for what they hold.
    pub fn set_scan_credit(&mut self, credit: ScanCredit) {
        self.scan_credit = Some(credit);
    }

    fn scan_limit(&self) -> u64 {
        self.scan_limit.unwrap_or(DEFAULT_SCAN_LIMIT)
    }

    fn scan_max_passes(&self) -> u32 {
        self.scan_max_passes.unwrap_or(DEFAULT_SCAN_MAX_PASSES)
    }

    /// The entries the table has room for, and the credit held for it.
    #[must_use]
    pub fn table(&self) -> (usize, u64) {
        (self.counts.capacity(), self.credit)
    }

    /// The bytes charged to `tenant`.
    #[must_use]
    pub fn get(&self, tenant: &u128) -> Option<&u64> {
        self.counts.get(tenant)
    }

    /// Make room for the entries of `tenants` not yet in the table.
    fn room_for_tenants<'a>(
        &mut self,
        tenants: impl Iterator<Item = &'a u128>,
    ) -> std::io::Result<()> {
        let new = tenants.filter(|t| !self.counts.contains_key(*t)).count();
        self.room_for(new)
    }

    /// Make room for `more` new entries.
    fn room_for(&mut self, more: usize) -> std::io::Result<()> {
        while self.counts.capacity() - self.counts.len() < more {
            self.grow()?;
        }
        Ok(())
    }

    /// Room for one entry past what is left: the table doubles, the old and
    /// the new alive together while it copies, paid for before it starts. An
    /// error leaves the table as it was. With tombstones to clear instead it
    /// rehashes in place: asked for all the same, and given back.
    fn grow(&mut self) -> std::io::Result<()> {
        let bytes = |slots| table_bytes(slots, TENANT_SLOT_BYTES) as u64;
        let next = (self.slots * 2).max(4);
        self.ask(bytes(self.slots) + bytes(next))?;
        let past_what_is_left = self.counts.capacity() - self.counts.len() + 1;
        self.counts.reserve(past_what_is_left);
        // Seven eighths of its slots are usable, all but one below eight.
        self.slots = self.slots.max(
            self.counts
                .capacity()
                .saturating_mul(8)
                .div_ceil(7)
                .next_power_of_two(),
        );
        self.ask(bytes(self.slots))
    }

    /// Ask the hold, if there is one, to hold `bytes` for the table.
    fn ask(&mut self, bytes: u64) -> std::io::Result<()> {
        if let Some(hold) = self.hold.as_mut() {
            hold(bytes)?;
            self.credit = bytes;
        }
        Ok(())
    }

    /// Add `bytes` to `tenant`'s count, its entry made if it has none.
    fn add(&mut self, tenant: u128, bytes: u64) -> std::io::Result<()> {
        if self.counts.len() == self.counts.capacity() && !self.counts.contains_key(&tenant) {
            self.grow()?;
        }
        let e = self.counts.entry(tenant).or_insert(0);
        *e = e.saturating_add(bytes);
        Ok(())
    }

    /// Take `bytes` from `tenant`'s count; at zero its entry goes.
    fn sub(&mut self, tenant: u128, bytes: u64) {
        if let Some(e) = self.counts.get_mut(&tenant) {
            *e = e.saturating_sub(bytes);
            if *e == 0 {
                self.counts.remove(&tenant);
            }
        }
    }
}

/// A fresh, empty shared disk counter for a shard set.
#[must_use]
pub fn new_shared_disk() -> SharedTenantDisk {
    Arc::new(Mutex::new(TenantDisk::default()))
}

/// [`new_shared_disk`], `hold` asked for its table's bytes from its first
/// entry on: made before any open fills it.
#[must_use]
pub fn new_shared_disk_held(hold: TableHold) -> SharedTenantDisk {
    Arc::new(Mutex::new(TenantDisk {
        hold: Some(hold),
        ..TenantDisk::default()
    }))
}

/// What one store-wide reclaim did.
///
/// Every count is logical: padded record bytes, as the records themselves
/// give them. None of it is a change in the blocks the filesystem has
/// allocated. A segment reserves its whole rotation cap when it is created,
/// so what the filesystem gets back is the cap of each segment that was
/// unlinked, less the cap of the segments the relocation had to create -
/// which is a different number from `reclaimed_bytes`, derivable from
/// `completed_segments` and the segment cap, and deliberately not restated
/// here as a second contract.
///
/// `reclaimed_bytes` is exactly `source_bytes - destination_bytes`, summed
/// over the segments that completed: what a segment held and was not written
/// out again. A tombstone carried forward is written again, so it counts as
/// destination and not as given back.
///
/// `scanned_bytes` is the whole read cost, including the segments that were
/// read and left where they were, so the ratio worth watching is
/// `scanned / reclaimed`: how much had to be read per byte given back.
/// `destination / reclaimed` is how much had to be written.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReclaimStats {
    /// Source segments read, rewritten and unlinked in full. A segment that
    /// could not be finished is not counted.
    pub completed_segments: usize,
    /// Record bytes the pass read, counted once per pass over them - so a
    /// segment walked twice is counted twice, and the padding a preallocated
    /// segment carries past its last record is counted never. Includes the
    /// segments it read and then left alone: reading a segment to find out
    /// whether its tombstones are still needed is work, and the first pass
    /// after an open does exactly that to every segment holding one; a cost
    /// report that dropped those reads would hide the restart cost it exists
    /// to show.
    pub scanned_bytes: u64,
    /// Of that, what the segments that COMPLETED held, as they were before
    /// the work.
    pub source_bytes: u64,
    /// Padded bytes actually appended while relocating, including the
    /// tombstones that had to be carried forward.
    pub destination_bytes: u64,
    /// Dead bytes given back: what the segments held, less what their live
    /// records cost to write again.
    pub reclaimed_bytes: u64,
    /// What the pass's tombstone ledger OWNED, against the declared
    /// [`MAX_TOMBSTONE_LEDGER_BYTES`]: its key buffers plus a slot for every
    /// slot its tables allocated. Allocator metadata and the transient copy a
    /// rehash makes are not in it, so it is the structures' own size and not
    /// the process's resident set.
    pub ledger_bytes: usize,
    /// True when the ledger refused a key for want of room. It matters
    /// because of what follows: every tombstone of a key the ledger could not
    /// record is carried forward, so a capped pass gives back less space than
    /// the same pass with room would have.
    pub ledger_capped: bool,
}

/// Ceiling on the key bytes one reclaim will hold to tell a needed tombstone
/// from a leftover.
///
/// Past it the pass stops dropping tombstones and keeps them all, which is
/// the safe direction: a store with more deleted keys than this gives some
/// bytes back later instead of asking for unbounded memory in the middle of
/// an erasure.
pub const MAX_TOMBSTONE_LEDGER_BYTES: usize = 16 << 20;
/// What one entry of the tombstone ledger costs in the hash table, per slot the
/// table has ALLOCATED rather than per key it holds.
///
/// The pair is `(Vec<u8>, (u64, u16, u64))` - 48 bytes on a 64-bit target -
/// and the table keeps one control byte per slot beside it. Charging per live
/// key instead of per allocated slot would undercount: a table sized for 300k
/// short keys allocates 458k slots, so a ledger "of 16 MiB" would own 26 MiB.
const LEDGER_SLOT_BYTES: usize = std::mem::size_of::<(Vec<u8>, (u64, u16, u64))>() + 1;

/// What one segment id costs in the superseded set, per allocated slot.
const LEDGER_SET_SLOT_BYTES: usize = std::mem::size_of::<u16>() + 1;

/// What a table costs beside its slots: the extra control group hashbrown keeps
/// past the last one, plus alignment slack. Measured against the allocator, the
/// model was short by exactly this much per table.
const LEDGER_TABLE_TRAILER_BYTES: usize = 16;

/// What one table of `slots` slots costs, trailer included.
fn table_bytes(slots: usize, slot_bytes: usize) -> usize {
    if slots == 0 {
        return 0;
    }
    slots * slot_bytes + LEDGER_TABLE_TRAILER_BYTES
}

/// How many slots a table has ALLOCATED to hold `capacity` elements.
fn allocated_slots(capacity: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    // Ceiling of capacity * 8 / 7, then the power of two the table rounds to.
    capacity
        .saturating_mul(8)
        .div_ceil(7)
        .next_power_of_two()
        .max(8)
}

/// Room kept aside for the superseded-segment set, whatever the keys do.
///
/// That set grows AFTER a key is admitted - a tombstone is found to be buried
/// by another, and its segment is noted - so charging its current size at
/// admission leaves it free to grow past the ceiling afterwards, which is
/// exactly what a run with duplicate tombstones did: 21 bytes over. Its worst
/// case is knowable instead of guessable: a segment id is a `u16`, so the set
/// can never hold more than 65,536 of them, and a table for that many
/// allocates 131,072 slots - the load factor's share included.
const LEDGER_SET_RESERVE_BYTES: usize =
    (1 << 17) * LEDGER_SET_SLOT_BYTES + LEDGER_TABLE_TRAILER_BYTES;

/// What one reclaim carries from segment to segment: what it has decided, what
/// it has done, and whether the `skeg_reclaim_*` counters are about it.
struct ReclaimTally {
    /// For each key whose tombstones this reclaim has seen: the one to keep,
    /// as `(timestamp, segment, offset)`.
    ///
    /// The timestamp first, not the position: recovery keeps the record with
    /// the highest timestamp for each key, while a compaction moves a record
    /// to a newer position and leaves its timestamp alone. So the tombstone
    /// that keeps a key buried is the one with the highest timestamp, wherever
    /// it now sits.
    ///
    /// Where two carry the same timestamp they are copies of one record - two
    /// compactions of the same source, each having relocated it - and keeping
    /// either is the same thing. The segment and offset then decide, so that
    /// every reader of this ledger picks the same copy and the extra ones go.
    ///
    /// It lives for one reclaim and no longer: a ledger that outlived it
    /// would, at the next compaction, discard the very copy this one kept, and
    /// the key would come back from the dead.
    newest_tombstone: AHashMap<Vec<u8>, (u64, u16, u64)>,
    /// Segments holding a tombstone that a higher-timestamped one supersedes:
    /// there are bytes in them to give back that no count of their own would
    /// reveal.
    superseded_in: AHashSet<u16>,
    /// The key buffers the ledger owns, summed. The tables' own bytes are not
    /// here: they come from the tables' real capacity, read when needed.
    ledger_key_bytes: usize,
    /// Whether a key was ever refused for want of room in that budget.
    ledger_capped: bool,
    stats: ReclaimStats,
    /// Set for the sweep that ends a reclaim, once every dead value the
    /// reclaim could see is gone: a tombstone stamped before this clock value,
    /// for a key still deleted, buries nothing and is dropped rather than
    /// carried. One stamped after it was written while the reclaim ran, and
    /// the value it buries may be in a segment the reclaim never read.
    sweep_before: Option<u64>,
    /// The four `skeg_reclaim_*` counters describe `SKEG.RECLAIM`. The
    /// periodic compactor calls the same code and has its own counters, so it
    /// records into `stats` and ticks nothing.
    counted: bool,
}

impl ReclaimTally {
    /// For a `SKEG.RECLAIM` pass: its work is what the reclaim counters
    /// report.
    fn reclaim() -> Self {
        Self {
            newest_tombstone: AHashMap::new(),
            superseded_in: AHashSet::new(),
            ledger_key_bytes: 0,
            ledger_capped: false,
            stats: ReclaimStats::default(),
            sweep_before: None,
            counted: true,
        }
    }

    /// For one compaction outside a reclaim pass.
    fn compaction() -> Self {
        Self {
            counted: false,
            ..Self::reclaim()
        }
    }

    /// Record a tombstone for `key`, timestamped `ts`, living in segment
    /// `seg`.
    ///
    /// Called for every tombstone of a still-deleted key before anything is
    /// written, so that by the time a decision is needed the highest timestamp
    /// for each key is known. A key the ledger cannot admit is not recorded at
    /// all, and [`Self::is_kept_tombstone`] then keeps every tombstone of it:
    /// forgetting that a newer one exists costs space, never a resurrection.
    fn note_tombstone(&mut self, key: &[u8], ts: u64, seg: u16, off: u64) {
        let offered = (ts, seg, off);
        match self.newest_tombstone.get_mut(key) {
            Some(kept) => {
                if offered > *kept {
                    // What was recorded is buried by this one, or is the same
                    // record copied twice and this is the copy to keep.
                    self.superseded_in.insert(kept.1);
                    *kept = offered;
                } else if offered < *kept {
                    self.superseded_in.insert(seg);
                }
            }
            None => {
                // Room is decided before the allocation, against what the
                // structures would then OWN - the incoming key plus every slot
                // the tables would have allocated, the growth this insert
                // would trigger included. A check against live keys admitted
                // one final key whose bytes crossed the ceiling; a check that
                // ignored capacity let a table of 300k short keys allocate
                // 26 MiB under a 16 MiB ceiling.
                if self.projected_bytes(key.len()) <= MAX_TOMBSTONE_LEDGER_BYTES {
                    self.newest_tombstone.insert(key.to_vec(), offered);
                    self.ledger_key_bytes += key.len();
                } else {
                    self.ledger_capped = true;
                }
            }
        }
    }

    /// Does the compaction carry this tombstone to the segment it writes?
    /// `key_live` says the index holds the key again, which makes any
    /// tombstone of it dead weight.
    fn carries_tombstone(&self, key_live: bool, key: &[u8], ts: u64, seg: u16, off: u64) -> bool {
        if key_live {
            return false;
        }
        match self.sweep_before {
            Some(before) => ts >= before,
            None => self.is_kept_tombstone(key, ts, seg, off),
        }
    }

    /// Is this the tombstone of `key` to carry forward?
    ///
    /// True for exactly the one recorded for the key, and true for a key the
    /// ledger never admitted.
    fn is_kept_tombstone(&self, key: &[u8], ts: u64, seg: u16, off: u64) -> bool {
        self.newest_tombstone
            .get(key)
            .is_none_or(|&kept| kept == (ts, seg, off))
    }

    /// What the ledger's structures own right now: the key buffers, plus a slot
    /// for every slot the two tables have allocated.
    ///
    /// Allocator metadata and the transient copy a rehash makes are outside
    /// this - it is what the structures asked for, not resident set size.
    fn ledger_bytes(&self) -> usize {
        self.ledger_key_bytes
            + table_bytes(
                allocated_slots(self.newest_tombstone.capacity()),
                LEDGER_SLOT_BYTES,
            )
            + table_bytes(
                allocated_slots(self.superseded_in.capacity()),
                LEDGER_SET_SLOT_BYTES,
            )
    }

    /// [`Self::ledger_bytes`] as it would be after admitting a key of
    /// `key_len`, including the table growth that admission may cause.
    ///
    /// A table at capacity roughly doubles when it takes one more entry, so
    /// the doubling is charged BEFORE the insert: discovering it afterwards
    /// would mean the ceiling was already crossed. The superseded set is
    /// charged at its worst case for the same reason - it grows after
    /// admission, on a path with no room left to check.
    fn projected_bytes(&self, key_len: usize) -> usize {
        let capacity = self.newest_tombstone.capacity();
        let slots = if self.newest_tombstone.len() + 1 > capacity {
            allocated_slots(capacity).saturating_mul(2).max(8)
        } else {
            allocated_slots(capacity)
        };
        self.ledger_key_bytes
            + key_len
            + table_bytes(slots, LEDGER_SLOT_BYTES)
            + LEDGER_SET_RESERVE_BYTES
    }

    /// The receipt, with what the ledger owns folded in.
    fn stats(&self) -> ReclaimStats {
        ReclaimStats {
            ledger_bytes: self.ledger_bytes(),
            ledger_capped: self.ledger_capped,
            ..self.stats
        }
    }

    /// Segments the survey found holding a superseded tombstone.
    fn superseded_segments(&self) -> &AHashSet<u16> {
        &self.superseded_in
    }

    /// A segment was read, whatever came of it.
    /// Record bytes just read. Called once per window, by the only place that
    /// reads: two callers counting the same pass in two units is how
    /// `scanned_bytes` stopped meaning one thing.
    fn read(&mut self, bytes: u64) {
        self.stats.scanned_bytes = self.stats.scanned_bytes.saturating_add(bytes);
        if self.counted {
            skeg_telemetry::add_counter(skeg_telemetry::Counter::ReclaimScannedBytes, bytes);
        }
    }

    /// A segment's survivors were written out and made durable.
    fn wrote(&mut self, bytes: u64) {
        self.stats.destination_bytes = self.stats.destination_bytes.saturating_add(bytes);
        if self.counted {
            skeg_telemetry::add_counter(skeg_telemetry::Counter::ReclaimDestinationBytes, bytes);
        }
    }

    /// A source segment is gone: only now is its work finished, and only now
    /// are its bytes given back.
    fn completed(&mut self, source: u64, destination: u64) {
        let dead = source.saturating_sub(destination);
        self.stats.completed_segments += 1;
        self.stats.source_bytes = self.stats.source_bytes.saturating_add(source);
        self.stats.reclaimed_bytes = self.stats.reclaimed_bytes.saturating_add(dead);
        if self.counted {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::ReclaimSegments);
            skeg_telemetry::add_counter(skeg_telemetry::Counter::ReclaimReclaimedBytes, dead);
        }
    }
}

/// What compacting one segment did. The bytes it read and wrote go into the
/// caller's [`ReclaimTally`] as they happen, so they survive a failure; what
/// is left here is what the two callers outside a reclaim ask about.
#[derive(Debug, Clone, Copy, Default)]
struct CompactionWork {
    /// The source was rewritten and unlinked. False when there was nothing
    /// to recover from it and it was left where it was - which is not the
    /// same as having relocated no records, since a segment whose every
    /// record is dead is unlinked without relocating anything.
    reclaimed_source: bool,
    moved_records: usize,
}

/// A window of a segment, and the credit that paid for it.
///
/// The two are one value so that they end together: the bytes are accounted
/// for until they are dropped, wherever that happens - this runtime, a
/// blocking task nobody is waiting for any more, or a future that was thrown
/// away mid-read.
struct Window {
    bytes: Vec<u8>,
    /// Record bytes this window holds, counted where it was read.
    ///
    /// Counting walks every record and validates it, CRC included - the same
    /// work the walk that follows does. Doing it on the thread that answers
    /// requests made it a third of every long stretch of a reclaim, so it
    /// happens on the blocking thread that did the read.
    held: u64,
    /// Shared, because the copies made out of this window outlive it: each one
    /// carries a clone into the committer, and the borrowed bytes come back
    /// when the last of them is dropped.
    credit: Arc<crate::compaction_budget::Credit>,
    /// True when this window IS one record, too wide to share a window with
    /// anything. Such a record moves as this very buffer: copying it again to
    /// hand it to the append path would put two of it in memory, which is the
    /// whole thing the window exists to prevent.
    one_oversized_record: bool,
}

/// Is `key`'s live copy the record at exactly this segment and offset?
///
/// One answer for the two callers that need it, so a survey and a compaction
/// can never disagree about whether the same record is still live.
fn index_points_at(index: &Index, key: &[u8], seg_id: u16, offset: u64) -> bool {
    index
        .get(key)
        .is_some_and(|e| e.segment_id == seg_id && u64::from(e.offset) == offset)
}

/// What the log written after a snapshot says, collected without changing
/// anything.
///
/// Collected first and applied second, and only if all of it fit in
/// [`MAX_TRACKED_TAIL_BYTES`]: the timestamp order of the tail is a recovery
/// invariant, so a recovery that cannot hold the summary has to read the whole
/// log instead of applying part of the tail in the order the bytes happen to
/// lie in.
struct TailSummary {
    /// The winning record for each key the tail touched, by timestamp.
    winners: AHashMap<Vec<u8>, (u64, RecordKind, IndexEntry)>,
    /// The highest timestamp seen, whether or not its record won.
    max_ts: u64,
    /// `(segment, bytes it holds, of which tombstones, read from its first
    /// byte)`, to publish once the summary is known to be usable.
    counts: Vec<(u16, u64, u64, bool)>,
    /// End of the last valid record in the store's last segment, when the scan
    /// reached it.
    active_used: Option<u64>,
}

/// Read the log after `snap` and summarise it, changing nothing.
///
/// `None` when the summary would cost more than [`MAX_TRACKED_TAIL_BYTES`]: the
/// caller then reads the whole log, which needs no summary because it decides
/// every key from every record it sees.
fn summarise_snapshot_tail(
    snap: &snapshot::Snapshot,
    read_segments: &[ReadSegment],
    last_id: Option<u16>,
    keep: KeyPartition,
) -> std::io::Result<Option<TailSummary>> {
    let mut winners: AHashMap<Vec<u8>, (u64, RecordKind, IndexEntry)> = AHashMap::new();
    let mut summary_bytes = 0usize;
    let mut over_budget = false;
    let mut max_ts = snap.max_ts;
    let mut counts = Vec::with_capacity(read_segments.len());
    let mut active_used = None;

    for seg in read_segments {
        if seg.id < snap.hwm {
            // The snapshot covers it, so recovery does not read it and nothing
            // about what it holds is known: `verified` stays false and the
            // first reclaim reads it.
            continue;
        }
        let id = seg.id;
        // Resume at the snapshot's offset, except when the file is shorter than
        // it claims: a stale or crafted snapshot would otherwise skip real
        // records. Then the whole segment is read, which also counts every byte
        // in it rather than only the tail's.
        let file_len = seg.file.size().unwrap_or(0);
        let resumable = id == snap.hwm && snap.hwm_offset <= file_len;
        let start = if resumable { snap.hwm_offset } else { 0 };
        let mut used = 0u64;
        let mut tombs = 0u64;
        let mut gate = BatchGate::default();
        let (last_valid, read_to_end) = scan_file_to_end(&seg.file, start, |offset, rec| {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogRecoveryRecords);
            max_ts = max_ts.max(rec.ts);
            let padded = padded_record_size(rec.key.len(), rec.value.len()) as u64;
            used = used.saturating_add(padded);
            if rec.kind == RecordKind::Tombstone {
                tombs = tombs.saturating_add(padded);
            }
            gate.feed(offset, rec, |off, r| {
                if over_budget || !keep.holds(&r.key) {
                    return;
                }
                // The snapshot is an instant: it holds the winning state of
                // every record stamped before `max_ts`. A record in the tail
                // older than that is the relocated copy of something already
                // accounted for, and applying it would undo the snapshot's own
                // answer - burying a value the snapshot holds, or resurrecting
                // a key the snapshot has deleted.
                if r.ts < snap.max_ts {
                    return;
                }
                // Among what came after, the highest timestamp wins, whatever
                // order the records lie in: two concurrent writes take their
                // timestamps in one order and reserve their bytes in another.
                let entry = IndexEntry {
                    fingerprint: fingerprint(&r.key),
                    segment_id: id,
                    _pad: 0,
                    offset: off as u32,
                    size: padded_record_size(r.key.len(), r.value.len()) as u32,
                };
                if let Some(won) = winners.get_mut(&r.key) {
                    if r.ts > won.0 {
                        *won = (r.ts, r.kind, entry);
                    }
                } else {
                    summary_bytes += tail_summary_cost(r.key.len());
                    if summary_bytes > MAX_TRACKED_TAIL_BYTES {
                        over_budget = true;
                        return;
                    }
                    winners.insert(r.key, (r.ts, r.kind, entry));
                }
            });
        })?;
        if over_budget {
            return Ok(None);
        }
        // Known in full only if read from its first byte to its end: a scan
        // that stopped on an unreadable record with data after it knows a
        // prefix.
        counts.push((id, used, tombs, !resumable && read_to_end));
        if Some(id) == last_id {
            // Same boundary as the full scan: a tail that ends inside an
            // unfinished batch resumes at its header, not after the members
            // that were never published.
            active_used = Some(gate.safe_end(last_valid));
        }
    }
    Ok(Some(TailSummary {
        winners,
        max_ts,
        counts,
        active_used,
    }))
}

/// Value-log handle. Cheap to clone; clones share the same storage.
#[derive(Clone)]
pub struct VLog {
    inner: Rc<VLogInner>,
}

/// The tenant a key is charged to for the disk quota: its 16-byte prefix as a
/// `u128` (little-endian). Scoped keys carry the tenant id as this prefix, so it
/// matches the id used at write time. Keys shorter than 16 bytes (and unscoped
/// tenant-0 keys) fall back to `0`; tenant 0 is unlimited, so the approximation
/// is invisible to enforcement.
/// How many stripes a store's key authority has. See `VLogInner::key_stripes`.
pub(crate) const KEY_STRIPES: usize = 64;

/// The stripe of `key`: the top bits of its hash. A shard set routes a key
/// by the same hash modulo the shard count, from its low bits: a stripe
/// from those would leave one shard's keys a fraction of the stripes.
pub(crate) fn key_stripe(key: &[u8]) -> usize {
    (xxhash_rust::xxh3::xxh3_64(key) >> (64 - KEY_STRIPES.trailing_zeros())) as usize
}

/// The stripes a batch of `keys` holds: each once, in ascending order, so
/// two batches never wait on each other's and none waits on its own.
pub(crate) fn batch_stripes<'a>(keys: impl IntoIterator<Item = &'a [u8]>) -> Vec<usize> {
    let mut stripes: Vec<usize> = keys.into_iter().map(key_stripe).collect();
    stripes.sort_unstable();
    stripes.dedup();
    stripes
}

fn tenant_from_key(key: &[u8]) -> u128 {
    if key.len() >= 16 {
        u128::from_le_bytes(key[..16].try_into().expect("checked >= 16"))
    } else {
        0
    }
}

/// Add a recovered index's live disk bytes into the (possibly shared) per-tenant
/// counter. Called once per shard at open, so a shared counter accumulates the
/// whole shard set's totals.
fn recover_tenant_disk(index: &Index, disk: &Mutex<TenantDisk>) -> std::io::Result<()> {
    let mut g = disk.lock();
    for (key, entry) in index.iter() {
        g.add(tenant_from_key(key), u64::from(entry.size))?;
    }
    Ok(())
}

impl VLog {
    /// Open (or create) a `VLog` in `dir`, using the default 512 MiB segment size.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn open(dir: &Path) -> Result<Self> {
        Self::open_with_max_segment(dir, MAX_SEGMENT_SIZE).await
    }

    /// Open with the default segment size, sharing `tenant_disk` across a shard
    /// set so the disk quota is global per tenant.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn open_with_shared_disk(dir: &Path, tenant_disk: SharedTenantDisk) -> Result<Self> {
        Self::open_shared_mode(dir, MAX_SEGMENT_SIZE, tenant_disk, false, None).await
    }

    /// [`VLog::open_with_shared_disk`] with the store's exclusive lock
    /// already held by the caller, who took it before deciding to open: the
    /// store is never unlocked between that decision and this open. Taking
    /// the lock again here would fail - `flock` belongs to the open file
    /// description, and a second one conflicts even within one process.
    ///
    /// Only an exclusive lock can be handed over, and it is checked to be
    /// `dir`'s before any data is touched:
    ///
    /// ```no_run
    /// # async fn f(dir: &std::path::Path) {
    /// let lock = skeg_platform::ExclusiveDirLock::acquire(dir).unwrap();
    /// skeg_core::VLog::open_with_shared_disk_locked(dir, skeg_core::new_shared_disk(), lock).await;
    /// # }
    /// ```
    ///
    /// ```compile_fail
    /// # async fn f(dir: &std::path::Path) {
    /// let shared = skeg_platform::DirLock::acquire_shared(dir).unwrap();
    /// skeg_core::VLog::open_with_shared_disk_locked(dir, skeg_core::new_shared_disk(), shared).await;
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// A lock that does not exclude other writers from `dir`, or IO failure.
    pub async fn open_with_shared_disk_locked(
        dir: &Path,
        tenant_disk: SharedTenantDisk,
        lock: skeg_platform::ExclusiveDirLock,
    ) -> Result<Self> {
        let lock = lock.for_dir(dir)?;
        Self::open_shared_mode(dir, MAX_SEGMENT_SIZE, tenant_disk, false, Some(lock)).await
    }

    /// Open with an explicit max segment size, using a fresh (per-`VLog`) disk
    /// counter. A standalone `VLog` is a single shard, so its counter is already
    /// the global per-tenant total.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn open_with_max_segment(dir: &Path, max_seg_size: u64) -> Result<Self> {
        Self::open_shared_mode(dir, max_seg_size, new_shared_disk(), false, None).await
    }

    /// Open the store READ-ONLY: a shared advisory lock (many readers coexist,
    /// a writer's exclusive lock excludes them all), recovery never truncates
    /// or preallocates the tail (a torn record simply ends the scan), and any
    /// append is refused. The directory must already exist.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, if a writer holds the store open, or if
    /// the directory does not exist.
    pub async fn open_read_only(dir: &Path) -> Result<Self> {
        Self::open_read_only_with_shared_disk(dir, new_shared_disk()).await
    }

    /// Open read-only under a lock the caller already holds on `dir` - an
    /// exclusive one included: a reader of a store its caller keeps every
    /// writer out of. Nothing is written, as in any read-only open.
    ///
    /// # Errors
    ///
    /// Returns an error on I/O failure or if the directory does not exist.
    pub async fn open_read_only_held(dir: &Path, lock: skeg_platform::DirLock) -> Result<Self> {
        if !dir.is_dir() {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("read-only open of a missing store: {}", dir.display()),
            )));
        }
        Self::open_shared_mode(dir, MAX_SEGMENT_SIZE, new_shared_disk(), true, Some(lock)).await
    }

    /// [`Self::open_read_only_held`] of a store held open: every file read
    /// beneath `dir`, the directory the caller holds and `lock` locks - no
    /// link on the way, a regular file or an error, never waited on. `path`
    /// names it for messages only.
    ///
    /// # Errors
    ///
    /// As [`Self::open_read_only_held`]; a file beneath `dir` that is not a
    /// regular file.
    pub async fn open_read_only_beneath(
        dir: &skeg_platform::Dir,
        path: &Path,
        lock: skeg_platform::DirLock,
    ) -> Result<Self> {
        Self::open_read_only_beneath_on(dir, path, lock, new_shared_disk()).await
    }

    /// [`Self::open_read_only_beneath`], counting its tenants in `tenant_disk`.
    ///
    /// # Errors
    ///
    /// As [`Self::open_read_only_beneath`]; a refusal of the counter's hold.
    pub async fn open_read_only_beneath_on(
        dir: &skeg_platform::Dir,
        path: &Path,
        lock: skeg_platform::DirLock,
        tenant_disk: SharedTenantDisk,
    ) -> Result<Self> {
        Self::open_rooted(
            path,
            Some(dir),
            MAX_SEGMENT_SIZE,
            tenant_disk,
            true,
            Some(lock),
            None,
        )
        .await
    }

    /// [`Self::open_read_only_beneath_on`], its index holding only the keys
    /// `part` holds, within `bound.of(part)`.
    ///
    /// Recovery reads and checks every record it would read opening the
    /// whole store, through the same scan and batch gate; a record whose key
    /// `part` does not hold is then left out of the index, of the tail's
    /// summary and of the snapshot's entries. Every version of a key is in
    /// one partition, so each key the partition holds ends as the whole open
    /// leaves it. Recovery takes the path `bound` measured: from the snapshot,
    /// streamed and only its entries kept, or every segment without reading
    /// the snapshot. A key outside `part` is not in the index: it reads as
    /// absent, and the caller asks only for the keys `part` holds. The tenant
    /// table and the segments' live bytes count the partition's keys.
    ///
    /// # Errors
    ///
    /// As [`Self::open_read_only_beneath_on`]; a snapshot holding more of the
    /// partition's entries than `bound` measured.
    pub async fn open_read_only_part(
        dir: &skeg_platform::Dir,
        path: &Path,
        lock: skeg_platform::DirLock,
        tenant_disk: SharedTenantDisk,
        bound: &PartitionedBound,
        part: KeyPartition,
    ) -> Result<Self> {
        let expected = if bound.whole.from_snapshot {
            Some(usize::try_from(bound.snapshot_entries(part)).map_err(std::io::Error::other)?)
        } else {
            None
        };
        Self::open_rooted(
            path,
            Some(dir),
            MAX_SEGMENT_SIZE,
            tenant_disk,
            true,
            Some(lock),
            Some((part, expected)),
        )
        .await
    }

    /// Open read-only while sharing recovered tenant disk accounting across a
    /// shard set. Read-only handles take shared locks, never repair a torn
    /// tail, and reject every mutation.
    ///
    /// # Errors
    ///
    /// Returns an error on I/O failure, if a writer holds the store open, or
    /// if the directory does not exist.
    pub async fn open_read_only_with_shared_disk(
        dir: &Path,
        tenant_disk: SharedTenantDisk,
    ) -> Result<Self> {
        if !dir.is_dir() {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("read-only open of a missing store: {}", dir.display()),
            )));
        }
        Self::open_shared_mode(dir, MAX_SEGMENT_SIZE, tenant_disk, true, None).await
    }

    /// Open sharing `tenant_disk` across a shard set, so the disk quota is global
    /// per tenant. Each shard adds its recovered live bytes into the shared map.
    ///
    /// `async` even though it does not await: it starts a [`GroupCommitter`],
    /// whose internal `tokio::spawn` requires an active runtime context.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::unused_async,
        clippy::too_many_lines
    )]
    async fn open_shared_mode(
        dir: &Path,
        max_seg_size: u64,
        tenant_disk: SharedTenantDisk,
        read_only: bool,
        held: Option<skeg_platform::DirLock>,
    ) -> Result<Self> {
        let max_seg_size = crate::failpoint::segment_cap(max_seg_size);
        Self::open_rooted(dir, None, max_seg_size, tenant_disk, read_only, held, None).await
    }

    /// [`Self::open_shared_mode`], its files read beneath `anchor` when one
    /// is given - a read-only open only; `dir` then names it for messages.
    /// With `part`, only that partition's keys are indexed, from the
    /// snapshot's entries it is expected to hold or, without them, from
    /// every segment ([`Self::open_read_only_part`]).
    #[allow(clippy::too_many_arguments)]
    async fn open_rooted(
        dir: &Path,
        anchor: Option<&skeg_platform::Dir>,
        max_seg_size: u64,
        tenant_disk: SharedTenantDisk,
        read_only: bool,
        held: Option<skeg_platform::DirLock>,
        part: Option<(KeyPartition, Option<usize>)>,
    ) -> Result<Self> {
        debug_assert!(
            anchor.is_none() || (read_only && held.is_some()),
            "an anchored open reads, under a lock held"
        );
        debug_assert!(
            part.is_none() || read_only,
            "a partial index is read, never written through"
        );
        let keep = part.map_or(KeyPartition::WHOLE, |(p, _)| p);
        let root = anchor.map_or(Root::Path(dir), Root::Dir);
        if !read_only {
            std::fs::create_dir_all(dir)?;
        }
        // Take the store lock before touching any segment: recovery can truncate
        // a torn tail, so even opening must be single-process. A read-only open
        // takes the shared lock instead: it never truncates, and many readers
        // coexist while any writer is excluded.
        // A rotation's blocking preparation holds this directory too, and it
        // outlives the store that started it - a cancelled caller and a closed
        // store leave it finishing. That is deliberate: no second opener may
        // rotate into a segment another thread is still creating. It also
        // means a close followed immediately by an open can meet a lock that
        // is on its way out.
        //
        // So this is a retry policy on the lock, and nothing cleverer: it
        // cannot tell a preparation that is about to finish from a store
        // genuinely open elsewhere, and it does not try. It waits until a
        // deadline and then reports the conflict it found - which is also why
        // the deadline is measured from a clock and not summed from the sleeps
        // asked for: a busy executor turns two hundred and fifty naps of two
        // milliseconds into considerably more than half a second.
        const LOCK_WAIT: std::time::Duration = std::time::Duration::from_millis(500);
        const LOCK_POLL: std::time::Duration = std::time::Duration::from_millis(2);
        let store_lock = Arc::new(match held {
            Some(lock) => lock,
            None => {
                crate::dir_lock_retry::acquire_before(
                    || {
                        if read_only {
                            skeg_platform::DirLock::acquire_shared(dir)
                        } else {
                            skeg_platform::DirLock::acquire_exclusive(dir)
                        }
                    },
                    tokio::time::sleep,
                    std::time::Instant::now,
                    LOCK_WAIT,
                    LOCK_POLL,
                )
                .await?
            }
        });
        crate::failpoint::note_data_reached(dir);
        let seg_ids = root.segments()?;
        if read_only && seg_ids.is_empty() {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("read-only open found no segments: {}", dir.display()),
            )));
        }
        let last_id = seg_ids.last().copied();

        // Open every segment file.
        let open_segment = |id: u16| {
            if read_only {
                root.open_segment(id)
            } else {
                PlatformFile::open(&segment_path(dir, id))
            }
        };
        let mut read_segments: Vec<ReadSegment> = seg_ids
            .iter()
            .map(|&id| {
                open_segment(id).map(|pf| ReadSegment {
                    id,
                    file: Arc::new(pf),
                    live: Cell::new(0),
                    used: Cell::new(0),
                    tombs: Cell::new(0),
                    // Set by whichever recovery path reads this segment; left
                    // false for the ones a snapshot lets recovery skip.
                    verified: Cell::new(false),
                    _credit: None,
                })
            })
            .collect::<std::io::Result<Vec<_>>>()?;

        let opened_at = std::time::Instant::now();
        // Fast path: a snapshot is usable only if every segment it references
        // still exists (a compaction since the snapshot would have removed one).
        let snap = match part {
            None => root.read_snapshot()?.filter(|s| {
                s.entries
                    .iter()
                    .all(|(_, e)| seg_ids.binary_search(&e.segment_id).is_ok())
            }),
            Some((_, None)) => None,
            Some((p, Some(expected))) => match root.snapshot_file()? {
                Some(f) => {
                    snapshot::read_part(&f, p, expected, &|id| seg_ids.binary_search(&id).is_ok())?
                }
                None => None,
            },
        };

        // Whether the snapshot is usable is decided BEFORE the index exists.
        // Sizing the index from a snapshot that is then abandoned leaves a
        // table for every key it held standing beside the full scan's own, and
        // the fallback is the path with the least room to spare.
        let summary = match &snap {
            Some(s) => summarise_snapshot_tail(s, &read_segments, last_id, keep)?,
            None => None,
        };
        // Sized up front from the snapshot when it is the one being applied.
        // Grown by doubling the table keeps the slack of the next power of two
        // forever, which on a real store measured 149 bytes per key against 86.
        let mut index = match (&snap, &summary) {
            (Some(s), Some(_)) => Index::with_capacity(s.entries.len()),
            _ => Index::new(),
        };
        let mut max_ts = 0u64;
        // The active/last segment's true used-byte length, captured from the
        // scan below (whichever branch runs). `None` when the scan never
        // visited it (e.g. it is entirely covered by the snapshot's hwm) -
        // in that case the fallback below reads it straight from the file,
        // matching the pre-preallocation behaviour.
        let mut active_used: Option<u64> = None;

        // What a caller's stamped cache may reuse. Populated only on the
        // snapshot path: without a snapshot there is no stamp to match.
        let mut recovered: Option<RecoveredFrom> = None;
        let mut cost = RecoveryCost::default();
        // The snapshot path, but only if the whole tail can be summarised
        // first: applying part of a tail is applying it in the order the bytes
        // lie in, and that order is not the one recovery decides by.
        let mut applied_snapshot = false;
        // The pair is the scrutinee so that a refusal releases both here: on
        // edition 2024 the temporary is dropped at the end of this statement,
        // so the snapshot's entries and the summary that refused them are gone
        // before the scan below allocates anything of its own.
        if let (Some(snap), Some(tail)) = (snap, summary) {
            max_ts = tail.max_ts;
            let stamp = (u64::from(snap.hwm), snap.hwm_offset);
            for (key, entry) in snap.entries {
                index.set(key, entry);
            }
            // The tail's winners, over the seeded index: a tombstone that
            // won removes a key the snapshot holds.
            let mut tail_keys = AHashSet::with_capacity(tail.winners.len());
            for (key, (_ts, kind, entry)) in tail.winners {
                if kind == RecordKind::Tombstone {
                    index.remove(&key);
                } else {
                    index.set(key.clone(), entry);
                }
                tail_keys.insert(key);
            }
            for (id, used, tombs, read_in_full) in tail.counts {
                if let Some(seg) = segment_at(&read_segments, id) {
                    seg.used.set(used);
                    seg.tombs.set(tombs);
                    seg.verified.set(read_in_full);
                }
            }
            if let Some(len) = tail.active_used {
                if !read_only && let Some(seg) = read_segments.last() {
                    seg.file.truncate_sync(len)?;
                    // Re-arm full capacity (and the fdatasync fast path) on
                    // the segment that resumes as active.
                    seg.file.preallocate_sync(max_seg_size)?;
                    skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogPreallocations);
                }
                active_used = Some(len);
            }
            recovered = Some(RecoveredFrom { stamp, tail_keys });
            applied_snapshot = true;
        }
        if !applied_snapshot {
            // Full scan: keep the highest-timestamp record per key.
            //
            // The winners of a share of the keys are held in one table, and
            // the table keeps every key it meets, deleted ones included, until
            // the share's whole log has been read. A log full of tombstones
            // makes that table far larger than the index it produces, so the
            // keys are taken in shares by the top bits of their hash, each
            // share read through the whole log and reduced to its live entries
            // before the next starts. A share whose table would pass the limit
            // is split in two and read again; every version of a key, its
            // tombstones and the batches it was written in, is in one share,
            // so each share decides exactly what a single table would.
            let (wanted, max_passes, credit) = {
                let disk = tenant_disk.lock();
                (
                    disk.scan_limit(),
                    disk.scan_max_passes(),
                    disk.scan_credit.clone(),
                )
            };
            // The loan grows with what the scan holds, never to its ceiling:
            // `wanted` is the most it may be lent, not what is asked for, and
            // a store that needs a few kilobytes asks for them. Held to the
            // end of the scan.
            let mut loan = credit.map(|open| open());
            let granted = std::cell::Cell::new(0u64);
            let mut todo = vec![HashSlice::WHOLE];
            let mut live: Vec<(Vec<u8>, IndexEntry)> = Vec::new();
            let mut live_bytes = 0u64;
            let mut tail_settled = false;
            let mut winners_index: Option<Index> = None;
            // A scan callback cannot return a failure, so the first one is
            // kept here and returned once the segment is done.
            let mut failure: Option<Error> = None;
            while let Some(slice) = todo.pop() {
                cost.passes += 1;
                if cost.passes > max_passes {
                    return Err(scan_refused(format!(
                        "the log needed more than {max_passes} passes under a limit of {wanted} bytes: \
                         raise the memory the recovery may use or reduce the log with a reclaim"
                    )));
                }
                // What the entries already set aside and the index they will
                // make take, before this share's table asks for anything.
                let set_aside = live_bytes.saturating_add(table_bytes_for(live.len()));
                let mut winners = RecoveryWinners::new(RECOVERY_META_SLOTS);
                match loan.as_mut() {
                    None => winners.set_limit(wanted.saturating_sub(set_aside)),
                    Some(loan) => {
                        winners.set_limit(granted.get().saturating_sub(set_aside));
                        let granted = &granted;
                        winners.set_extend(move |needed| {
                            // What is held already, what the table would need,
                            // and room to grow by doubling so that the asking
                            // is a few times, not once a key.
                            let total = set_aside.saturating_add(needed);
                            let ask = total
                                .max(granted.get().saturating_mul(2))
                                .max(SCAN_STEP)
                                .min(wanted);
                            if ask < total {
                                return None;
                            }
                            // The room to grow by when it is lent, what the
                            // table needs when only that is.
                            let got = [ask, total]
                                .into_iter()
                                .find(|&bytes| loan.resize(bytes).is_ok())?;
                            granted.set(got);
                            Some(got - set_aside)
                        });
                    }
                }
                for seg in &read_segments {
                    // Counted again by every pass: a pass that stops early
                    // leaves partial numbers that the pass after it replaces.
                    seg.used.set(0);
                    seg.tombs.set(0);
                }
                for seg in &read_segments {
                    let id = seg.id;
                    let mut gate = BatchGate::default();
                    let (last_valid, read_to_end) =
                        scan_file_to_end(&seg.file, 0, |offset, rec| {
                            if rec.ts > max_ts {
                                max_ts = rec.ts;
                            }
                            // The segment's logical length and its tombstone bytes,
                            // counted on every path that reads it: a segment whose
                            // mirror stayed at zero would never be a candidate
                            // again, and its dead bytes would never come back.
                            let padded = padded_record_size(rec.key.len(), rec.value.len()) as u64;
                            cost.scanned_bytes = cost.scanned_bytes.saturating_add(padded);
                            seg.used.set(seg.used.get().saturating_add(padded));
                            if rec.kind == RecordKind::Tombstone {
                                seg.tombs.set(seg.tombs.get().saturating_add(padded));
                            }
                            gate.feed(offset, rec, |off, r| {
                                if failure.is_some()
                                    || winners.overflowed()
                                    || !keep.holds(&r.key)
                                    || !slice.holds(&r.key)
                                {
                                    return;
                                }
                                let entry = IndexEntry {
                                    fingerprint: fingerprint(&r.key),
                                    segment_id: id,
                                    _pad: 0,
                                    offset: off as u32,
                                    size: padded_record_size(r.key.len(), r.value.len()) as u32,
                                };
                                if let Err(why) =
                                    winners.offer(&r.key, entry, r.ts, r.kind, &read_segments)
                                {
                                    failure = Some(why);
                                }
                            });
                        })?;
                    // A comparison that could not read the record it needed
                    // ends the open: recovery does not decide a winner it
                    // cannot see.
                    if let Some(why) = failure.take() {
                        return Err(why);
                    }
                    // Read from the first byte to its end, so what it holds is
                    // established and a reclaim need not read it again to find
                    // out. A scan that stopped on an unreadable record with
                    // data after it established a prefix; the last segment of
                    // a writable open is cut to what was read just below.
                    seg.verified
                        .set(read_to_end || (Some(id) == last_id && !read_only));
                    if Some(id) == last_id && !tail_settled {
                        // The end of the last COMPLETE batch, which is where
                        // the log is safe to resume: truncating to the last
                        // valid RECORD left an abandoned batch's members in
                        // front of the next append, and that append then
                        // completed the batch.
                        let safe_end = gate.safe_end(last_valid);
                        if !read_only {
                            seg.file.truncate_sync(safe_end)?;
                            seg.file.preallocate_sync(max_seg_size)?;
                            skeg_telemetry::tick_counter(
                                skeg_telemetry::Counter::VlogPreallocations,
                            );
                        }
                        active_used = Some(safe_end);
                        tail_settled = true;
                    }
                    if winners.overflowed() {
                        break;
                    }
                }
                cost.peak_bytes = cost
                    .peak_bytes
                    .max(set_aside.saturating_add(winners.peak_bytes()));
                cost.rereads += winners.reads;
                cost.reread_bytes += winners.read_bytes;
                cost.cache_hits += winners.hits;
                if winners.overflowed() {
                    // Not this share's winners: split it and read the halves.
                    // A table that took no key at all is not a share too big
                    // but a limit with no room left beside what is held.
                    if winners.len() == 0 {
                        return Err(scan_refused(format!(
                            "the live index alone needs {set_aside} bytes after {} keys, and of the limit of {wanted} \
                             {} bytes are lent: not room for the next share. Raise the memory the recovery may use",
                            live.len(),
                            granted.get(),
                        )));
                    }
                    let Some((low, high)) = slice.halves() else {
                        return Err(scan_refused(format!(
                            "{} keys of one hash prefix do not fit a limit of {wanted} bytes",
                            winners.len()
                        )));
                    };
                    todo.push(high);
                    todo.push(low);
                    continue;
                }
                if slice == HashSlice::WHOLE {
                    // One pass held everything: the table is the index, moved
                    // and then given back whatever room the tombstones made.
                    winners_index = Some(winners.finish(wanted.saturating_sub(set_aside)));
                } else {
                    winners.finish_into(&mut live, &mut live_bytes);
                }
            }
            cost.full_scan = true;
            index = match winners_index {
                Some(index) => index,
                None => {
                    // The entries of every share, in a table of exactly their
                    // number: the vector and the table stand together, and
                    // that is counted in the limit above.
                    let mut map = AHashMap::with_capacity(live.len());
                    for (key, entry) in live.drain(..) {
                        map.insert(key, entry);
                    }
                    Index::from_map(map)
                }
            };
        }

        // Seed the per-segment live-bytes counters from the final index.
        for (_key, entry) in index.iter() {
            if let Some(seg) = segment_at(&read_segments, entry.segment_id) {
                seg.live.set(seg.live.get() + u64::from(entry.size));
            }
        }

        let (active_id, active_size, active_file) = if let Some(seg) = read_segments.last() {
            // Prefer the size the recovery scan just established: after the
            // preallocate above, `seg.file.size()` would report
            // `max_seg_size`, not the true used length.
            let size = match active_used {
                Some(v) => v,
                None => seg.file.size()?,
            };
            (seg.id, size, seg.file.clone())
        } else {
            let pf = Arc::new(PlatformFile::create(&segment_path(dir, 0))?);
            pf.preallocate_sync(max_seg_size)?;
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogPreallocations);
            read_segments.push(ReadSegment {
                id: 0,
                file: pf.clone(),
                live: Cell::new(0),
                used: Cell::new(0),
                tombs: Cell::new(0),
                // Created here and empty: nothing in it is unknown.
                verified: Cell::new(true),
                _credit: None,
            });
            (0u16, 0u64, pf)
        };

        // A read-only store never appends: no committer task, nothing
        // registered with the shared one that could outlive the store.
        let committer = if read_only {
            drop(active_file);
            GroupCommitter::read_only(active_size)
        } else {
            GroupCommitter::start(active_file, active_size).await
        };

        // Add this shard's recovered live bytes into the (shared) disk counter.
        recover_tenant_disk(&index, &tenant_disk)?;

        Ok(Self {
            inner: Rc::new(VLogInner {
                read_only,
                dir: dir.to_owned(),
                max_seg_size,
                read_segments: RefCell::new(read_segments),
                index: RefCell::new(index),
                cache: RefCell::new(S3Fifo::new(CACHE_BUDGET_BYTES)),
                tenant_disk,
                active: RefCell::new(ActiveState {
                    id: active_id,
                    reserved: Arc::new(AtomicU64::new(0)),
                    committer,
                }),
                sealing: RefCell::new(std::collections::VecDeque::new()),
                growth: RefCell::new(None),
                list_growth: RefCell::new((0, None)),
                snapshotted: Cell::new(None),
                publication: tokio::sync::RwLock::new(()),
                rotate_lock: Arc::new(tokio::sync::Mutex::new(())),
                layout_revision: Cell::new(0),
                retired_signal: tokio::sync::Notify::new(),
                retired: Cell::new(0),
                snapshot_io: tokio::sync::Mutex::new(()),
                pins: Arc::new(Mutex::new(crate::backup::Pins::new(max_seg_size))),
                key_stripes: (0..KEY_STRIPES)
                    .map(|_| tokio::sync::RwLock::new(()))
                    .collect(),
                #[cfg(test)]
                stripe_waits: Cell::new(0),
                clock: Cell::new(max_ts + 1),
                recovered,
                recovery_cost: RecoveryCost {
                    elapsed: opened_at.elapsed(),
                    ..cost
                },
                _lock: Arc::clone(&store_lock),
            }),
        })
    }

    /// GET a key. Returns `None` if not found.
    ///
    /// Checks the hot-key cache first; on a miss reads the vLog and populates it.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn get(&self, key: &[u8]) -> Result<Option<Bytes>> {
        self.get_scoped(key, 0).await
    }

    /// GET a key, charging any read-path cache insert to `tenant`. Tenant `0` is
    /// the unscoped default; reach this via [`VLog::tenant`] for a scoped view.
    async fn get_scoped(&self, key: &[u8], tenant: u128) -> Result<Option<Bytes>> {
        self.get_scoped_full(key, tenant, true, None).await
    }

    /// The PADDED ON-DISK RECORD SIZE the index already holds for `key`,
    /// without reading a byte of the record. `None` when the key is absent.
    ///
    /// This is the number a caller needs BEFORE it decides whether it can
    /// afford the value: `get` allocates exactly `entry.size` for its
    /// `pread`, so an upper bound on what the read costs is available from
    /// the index alone, in one hashmap lookup and no IO. It over-states the
    /// value's own length - the record carries a header and the key, and the
    /// whole thing is padded to 128 bytes - which is the direction an
    /// admission bound has to err in.
    ///
    /// A key held only in the hot-key cache is still in the index: the cache
    /// is populated from a read that found an index entry, or written through
    /// by a set that made one. There is no "cached but unindexed" state for
    /// this to miss.
    #[must_use]
    pub fn record_size(&self, key: &[u8]) -> Option<u32> {
        self.inner.index.borrow().get(key).map(|e| e.size)
    }

    /// GET a key, refusing to allocate for a record larger than
    /// `max_record_bytes` instead of reading it.
    ///
    /// The guard a caller that reserved memory from [`record_size`](Self::record_size) needs, and
    /// the reason it is HERE rather than in the caller: between a caller's
    /// size probe and its fetch, another writer on this shard can overwrite
    /// the key with a larger value, and a bound checked in the caller would be
    /// checking a number that is no longer the one the `pread` is about to
    /// use. This checks THE SAME `IndexEntry` the read allocates from, in the
    /// same synchronous borrow, before the allocation - so a value that grew
    /// in that window is refused rather than materialised.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn get_bounded(&self, key: &[u8], max_record_bytes: u32) -> Result<BoundedGet> {
        self.get_scoped_bounded(key, 0, max_record_bytes, None)
            .await
    }

    /// [`get_bounded`](Self::get_bounded) read on the calling thread: the
    /// `pread` is made here, not handed to the runtime's blocking pool, and
    /// nothing is cached. For a caller already allowed to block - a bulk
    /// reader that charges what each read allocates and must find nothing of
    /// a read still alive once it has returned.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub fn get_bounded_sync(&self, key: &[u8], max_record_bytes: u32) -> Result<BoundedGet> {
        let entry = { self.inner.index.borrow().get(key).copied() };
        let Some(entry) = entry else {
            return Ok(BoundedGet::Missing);
        };
        if entry.size > max_record_bytes {
            return Ok(BoundedGet::Oversize {
                record_bytes: entry.size,
            });
        }
        let file = {
            let segs = self.inner.read_segments.borrow();
            segment_at(&segs, entry.segment_id).map(|s| s.file.clone())
        };
        let file = file.ok_or(Error::InvalidRecord {
            msg: "index references missing segment",
        })?;
        let mut buf = vec![0u8; entry.size as usize];
        let mut at = 0usize;
        while at < buf.len() {
            let n = file.pread_sync(u64::from(entry.offset) + at as u64, &mut buf[at..])?;
            if n == 0 {
                return Err(Error::InvalidRecord {
                    msg: "a record past the end of its segment",
                });
            }
            at += n;
        }
        let value = Bytes::copy_from_slice(decode_record_ref(&buf)?.value);
        Ok(BoundedGet::Found(value))
    }

    /// The value if the hot-key cache already holds it, and nothing if it
    /// does not: no read, no allocation, no wait.
    ///
    /// For a caller that reserves memory for what a read would allocate. A
    /// cached value allocates NOTHING - the `Bytes` handed back shares the
    /// buffer the cache is already holding and already counting - so a
    /// reservation for it would be a reservation against a copy nobody is
    /// going to make.
    #[must_use]
    pub fn get_cached(&self, key: &[u8]) -> Option<Bytes> {
        self.inner.cache.borrow_mut().get(key)
    }

    async fn get_scoped_bounded(
        &self,
        key: &[u8],
        tenant: u128,
        max_record_bytes: u32,
        hold: Option<Box<dyn Send>>,
    ) -> Result<BoundedGet> {
        // The cache holds the value itself, so what it would hand back is
        // measurable directly. Checked against the same ceiling: a cache hit
        // costs no read, but the `Bytes` it returns is what the reply then
        // carries, and the budget was granted for a size.
        let cached = self.inner.cache.borrow_mut().get(key);
        if let Some(value) = cached {
            return Ok(if value.len() as u64 > u64::from(max_record_bytes) {
                BoundedGet::Oversize {
                    record_bytes: u32::try_from(value.len()).unwrap_or(u32::MAX),
                }
            } else {
                BoundedGet::Found(value)
            });
        }
        let entry = { self.inner.index.borrow().get(key).copied() };
        let Some(entry) = entry else {
            return Ok(BoundedGet::Missing);
        };
        // BEFORE the read, and from the entry the read is about to use: this
        // is the whole point of the function.
        if entry.size > max_record_bytes {
            return Ok(BoundedGet::Oversize {
                record_bytes: entry.size,
            });
        }
        let file = {
            let segs = self.inner.read_segments.borrow();
            segment_at(&segs, entry.segment_id).map(|s| s.file.clone())
        };
        let file = file.ok_or(Error::InvalidRecord {
            msg: "index references missing segment",
        })?;
        let buf = file
            .pread_holding(u64::from(entry.offset), entry.size as usize, hold)
            .await?;
        let value = Bytes::copy_from_slice(decode_record_ref(&buf)?.value);
        self.cache_if_current(key, &entry, &value, tenant);
        Ok(BoundedGet::Found(value))
    }

    /// The size `key`'s record is stored at: what a read of it is handed back,
    /// before its value is copied out. `None` when the key is absent.
    #[must_use]
    pub fn record_bytes(&self, key: &[u8]) -> Option<u64> {
        self.inner
            .index
            .borrow()
            .get(key)
            .map(|e| u64::from(e.size))
    }

    /// [`get_uncached`](Self::get_uncached) carrying `hold` until the read
    /// itself is over, as [`TenantView::get_bounded_holding`]
    /// does: dropping this future does not drop the queued read, which
    /// allocates its buffer regardless. A cache hit or an absent key reads
    /// nothing and drops it at once.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn get_uncached_holding(
        &self,
        key: &[u8],
        hold: Box<dyn Send>,
    ) -> Result<Option<Bytes>> {
        self.get_scoped_full(key, 0, false, Some(hold)).await
    }

    /// GET a key without letting the read populate the hot-key cache.
    ///
    /// For bulk scans that read every value once. The cache exists to keep hot
    /// keys close; a scan has no hot keys, so populating it evicts whatever was
    /// actually hot and leaves a copy of data the caller is about to hold in
    /// its own structure. An existing cache entry is still used: skipping a hit
    /// would be a pointless read.
    ///
    /// Not tenant-scoped, and it does not need to be: the tenant only decides
    /// which tenant a cache insert is charged to, and there is no insert here.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn get_uncached(&self, key: &[u8]) -> Result<Option<Bytes>> {
        self.get_scoped_full(key, 0, false, None).await
    }

    async fn get_scoped_full(
        &self,
        key: &[u8],
        tenant: u128,
        populate_cache: bool,
        hold: Option<Box<dyn Send>>,
    ) -> Result<Option<Bytes>> {
        if let Some(value) = self.inner.cache.borrow_mut().get(key) {
            return Ok(Some(value));
        }
        let entry = { self.inner.index.borrow().get(key).copied() };
        let Some(entry) = entry else {
            return Ok(None);
        };
        let file = {
            let segs = self.inner.read_segments.borrow();
            segment_at(&segs, entry.segment_id).map(|s| s.file.clone())
        };
        let file = file.ok_or(Error::InvalidRecord {
            msg: "index references missing segment",
        })?;
        let buf = file
            .pread_holding(u64::from(entry.offset), entry.size as usize, hold)
            .await?;
        let value = Bytes::copy_from_slice(decode_record_ref(&buf)?.value);
        if populate_cache {
            self.cache_if_current(key, &entry, &value, tenant);
        }
        Ok(Some(value))
    }

    /// Cache what a read found at `entry`, if `entry` is still the key's
    /// copy. The read waited on IO: a write or a delete that completed
    /// meanwhile has already updated the cache, and caching the older copy
    /// over it would answer every later read with a value the index no
    /// longer holds - a deleted key made readable again. The read itself may
    /// return the copy it found; what it must not do is outlive its request.
    fn cache_if_current(&self, key: &[u8], entry: &IndexEntry, value: &Bytes, tenant: u128) {
        if self.inner.index.borrow().get(key) == Some(entry) {
            self.inner
                .cache
                .borrow_mut()
                .insert_for(key, value.clone(), value.len(), tenant);
        }
    }

    /// Release `bytes` of `dtenant`'s disk charge: the copy a write or a
    /// delete removed, taken from the index at its publication.
    fn release_disk(&self, dtenant: u128, bytes: u64) {
        self.inner.tenant_disk.lock().sub(dtenant, bytes);
    }

    /// SET key = value at the given durability.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn set(&self, key: &[u8], value: &[u8], durability: Durability) -> Result<()> {
        self.set_scoped(key, value, durability, 0, None).await
    }

    /// SET key = value, charging the write-through cache entry to `tenant` and
    /// enforcing `disk_limit` (if any) against the key's tenant disk quota.
    /// Tenant `0` is the unscoped default; reach this via [`VLog::tenant`].
    ///
    /// An over-limit set is rejected with [`Error::DiskQuota`] BEFORE anything
    /// is written, so storage never crosses the limit - and the check and the
    /// counter update happen in the SAME critical section, so a concurrent
    /// writer of the same tenant can never read stale headroom between them.
    async fn set_scoped(
        &self,
        key: &[u8],
        value: &[u8],
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<()> {
        let _key = self.share_stripe(key_stripe(key)).await;
        self.set_held(key, value, durability, tenant, disk_limit)
            .await
    }

    /// The authority over `key`'s value (`VLogInner::key_stripes`), alone,
    /// for a writer that reads the key first; until the guard drops.
    async fn hold_key(&self, key: &[u8]) -> tokio::sync::RwLockWriteGuard<'_, ()> {
        let stripe = &self.inner.key_stripes[key_stripe(key)];
        #[cfg(test)]
        match stripe.try_write() {
            Ok(held) => return held,
            Err(_) => self
                .inner
                .stripe_waits
                .set(self.inner.stripe_waits.get() + 1),
        }
        stripe.write().await
    }

    /// One stripe of the key authority, shared with other blind writers;
    /// until the guard drops.
    async fn share_stripe(&self, stripe: usize) -> tokio::sync::RwLockReadGuard<'_, ()> {
        let stripe = &self.inner.key_stripes[stripe];
        #[cfg(test)]
        match stripe.try_read() {
            Ok(held) => return held,
            Err(_) => self
                .inner
                .stripe_waits
                .set(self.inner.stripe_waits.get() + 1),
        }
        stripe.read().await
    }

    /// [`set_scoped`](Self::set_scoped)'s write, for a caller already holding
    /// `key`'s stripe ([`hold_key`](Self::hold_key)).
    async fn set_held(
        &self,
        key: &[u8],
        value: &[u8],
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<()> {
        // Held until this function returns, so the timestamp it takes and the
        // index entry it publishes are one instant as far as a snapshot is
        // concerned. See `VLogInner::publication`.
        let _publication = self.inner.publication.read().await;

        // Prior on-disk charge for this key, and the prospective new one. Both
        // known without writing.
        let prev = { self.inner.index.borrow().get(key).copied() };
        let old_disk = prev.map_or(0, |p| u64::from(p.size));
        let dtenant = tenant_from_key(key);
        let new_disk = padded_record_size(key.len(), value.len()) as u64;

        // Reserve atomically: evaluate the projected total and, if it fits,
        // APPLY it to the tenant counter right here - before `append_raw`'s
        // `.await` below gives another writer of the same tenant a chance to
        // run. Without this the check and the update were two separate
        // critical sections either side of an await: two concurrent writers
        // of different keys under one tenant could each read the same
        // pre-write total, each pass their own check, and both proceed -
        // reproduced at 5.3x a 1.5-unit budget with 8 concurrent writers.
        // Applied unconditionally, not only when `disk_limit`
        // is `Some`, so the counter is written in exactly one place: a call
        // with no limit still reserves, it just never has anything to refuse.
        //
        // The check projects the replacement (`- old + new`), so a write that
        // shrinks a key fits at the limit. The counter takes only `+ new`
        // here, and the replaced copy is released at publication: the copy
        // current at the start may be replaced by a concurrent write of the
        // same key before this one lands, and only one of them may release
        // it. Until then the counter over-counts - never under. The `+ new`
        // goes back unless the write publishes: see `DiskHold`.
        let hold = {
            let mut disk = self.inner.tenant_disk.lock();
            let cur = disk.get(&dtenant).copied().unwrap_or(0);
            let projected = cur.saturating_sub(old_disk).saturating_add(new_disk);
            if let Some(limit) = disk_limit
                && projected > limit
            {
                return Err(Error::DiskQuota);
            }
            DiskHold::take(
                &self.inner.tenant_disk,
                &mut disk,
                [(dtenant, new_disk)].into_iter().collect(),
            )?
        };

        let ts = self.next_ts();
        let (seg_id, offset, padded) = self
            .append_raw(key, value, RecordKind::Scalar, ts, durability)
            .await?;
        debug_assert_eq!(
            u64::from(padded),
            new_disk,
            "the reservation above assumed the record pads to `new_disk`; \
             the disk counter is wrong if the actual write padded to \
             something else"
        );

        // Publication, with no await from here: the copy this write
        // replaces is the one current now, not the one it reserved against.
        let replaced = { self.inner.index.borrow().get(key).copied() };
        if let Some(replaced) = replaced {
            self.release_disk(dtenant, u64::from(replaced.size));
            self.dec_live(replaced.segment_id, replaced.size);
        }
        self.inc_live(seg_id, padded);

        let entry = IndexEntry {
            fingerprint: fingerprint(key),
            segment_id: seg_id,
            _pad: 0,
            offset,
            size: padded,
        };
        self.inner.index.borrow_mut().set(key.to_vec(), entry);
        hold.publish();
        // Write-through: a just-written key is likely to be read back hot.
        self.inner.cache.borrow_mut().insert_for(
            key,
            Bytes::copy_from_slice(value),
            value.len(),
            tenant,
        );
        Ok(())
    }

    /// Append `value` to `key`'s current value (creating the key if absent) and
    /// return the new value's length, mirroring Redis `APPEND`.
    ///
    /// Read-modify-write: it reads the whole current value, concatenates, and
    /// writes the whole result as one new record - so a single append is
    /// O(current value length). A key whose value grows over many appends costs
    /// O(n^2) in total; that is the naive log-store cost, fine for bounded
    /// values (e.g. a capped adjacency list) but not for an unbounded one.
    ///
    /// Atomic against every other writer of the key: the read and the write
    /// are under the key's stripe (`VLogInner::key_stripes`), so no write of
    /// the key lands between them and is written over.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure or if the disk quota would be exceeded.
    pub async fn append(&self, key: &[u8], value: &[u8], durability: Durability) -> Result<u64> {
        self.append_scoped(key, value, durability, 0, None).await
    }

    async fn append_scoped(
        &self,
        key: &[u8],
        value: &[u8],
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<u64> {
        let _key = self.hold_key(key).await;
        let combined = match self.get_scoped(key, tenant).await? {
            Some(current) => {
                let mut buf = Vec::with_capacity(current.len() + value.len());
                buf.extend_from_slice(&current);
                buf.extend_from_slice(value);
                buf
            }
            None => value.to_vec(),
        };
        let new_len = combined.len() as u64;
        self.set_held(key, &combined, durability, tenant, disk_limit)
            .await?;
        Ok(new_len)
    }

    /// Add `delta` to the counter at `key` (an absent key counts 0) and return
    /// the new value, as Redis `INCRBY` does. Read, sum and write under the
    /// key's stripe, so no write of the key lands between the read and the
    /// write. A value that is not a decimal i64, or a sum past i64, is
    /// refused with nothing written.
    ///
    /// # Errors
    ///
    /// IO failure, or the disk quota.
    pub async fn incr_by(
        &self,
        key: &[u8],
        delta: i64,
        durability: Durability,
    ) -> Result<std::result::Result<i64, crate::counter::Refused>> {
        self.incr_scoped(key, delta, durability, 0, None).await
    }

    async fn incr_scoped(
        &self,
        key: &[u8],
        delta: i64,
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<std::result::Result<i64, crate::counter::Refused>> {
        use crate::counter::{Refused, counter_add, parse_counter};
        let _key = self.hold_key(key).await;
        let current = match self.get_scoped(key, tenant).await? {
            Some(v) => match parse_counter(&v) {
                Some(n) => n,
                None => return Ok(Err(Refused::NotInteger)),
            },
            None => 0,
        };
        let Some(new) = counter_add(current, delta) else {
            return Ok(Err(Refused::Overflow));
        };
        self.set_held(
            key,
            new.to_string().as_bytes(),
            durability,
            tenant,
            disk_limit,
        )
        .await?;
        Ok(Ok(new))
    }

    /// Atomically write every `(key, value)` pair, or none. The pairs are
    /// encoded behind a single `BatchBegin(N)` header and submitted as one
    /// group-commit append - one contiguous write, one flush. If a crash tears
    /// the write, recovery finds fewer than `N` members after the header and
    /// drops the whole batch, so a reopened store never shows a partial MSET.
    ///
    /// All-or-nothing holds for THIS store only. A caller that shards keys
    /// across several `VLog`s gets per-store atomicity, not a global
    /// transaction - there is no cross-store coordination here.
    ///
    /// Later pairs win over earlier ones for a duplicate key (each carries a
    /// higher timestamp), matching last-write-wins.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, or if the encoded batch exceeds one
    /// segment (`max_seg_size`) - split into smaller batches.
    pub async fn set_many(&self, pairs: &[(&[u8], &[u8])], durability: Durability) -> Result<()> {
        self.set_many_with_disk_limit(pairs, durability, 0, None)
            .await
    }

    /// [`set_many`](Self::set_many), enforcing `disk_limit` (if any) against
    /// `tenant`'s disk quota - the SUM of the batch's net delta to that
    /// tenant's charge, not a per-pair check. `tenant`/`disk_limit` decide
    /// only whether the write is REFUSED; every pair's bytes are still
    /// credited to its own key-derived tenant unconditionally, exactly as
    /// `set_scoped` does, so a caller with no limit to
    /// enforce (`disk_limit: None`) is byte-for-byte [`set_many`](Self::set_many).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DiskQuota`] if the batch's sum would push `tenant`
    /// over `disk_limit` - before a single byte is written, so a refused
    /// batch writes NONE of its members, the same all-or-nothing contract
    /// [`set_many`](Self::set_many) already has for a crash. Otherwise, the
    /// same errors as [`set_many`](Self::set_many).
    pub async fn set_many_with_disk_limit(
        &self,
        pairs: &[(&[u8], &[u8])],
        durability: Durability,
        tenant: u128,
        disk_limit: Option<u64>,
    ) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        // Refused before anything is reserved or rotated. `append_raw` checks
        // this at its own entry, but a batch does not go through it: it sized
        // itself, rotated - creating a segment file on a store opened
        // read-only, under a shared lock - and only failed at the write.
        if self.inner.read_only {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "store opened read-only",
            )));
        }
        // Every member's stripe, before the publication: see
        // `VLogInner::key_stripes`.
        let mut _keys = Vec::new();
        for stripe in batch_stripes(pairs.iter().map(|(k, _)| *k)) {
            _keys.push(self.share_stripe(stripe).await);
        }
        // See `VLogInner::publication`: the batch's timestamps and the entries
        // it publishes are one instant to a snapshot.
        let _publication = self.inner.publication.read().await;

        // Build the contiguous blob: BatchBegin(N) then one Scalar per pair,
        // each with its own increasing timestamp so a repeated key resolves
        // last-wins on recovery. Record the padded offset of each member
        // relative to the blob start so we can index them after the append.
        let n = u32::try_from(pairs.len()).map_err(|_| Error::InvalidRecord {
            msg: "batch too large",
        })?;
        let header = encode_record(
            b"",
            &n.to_le_bytes(),
            RecordKind::BatchBegin,
            self.next_ts(),
        );
        // The header is a record of the segment like any other: a recovery
        // scan sees it, so the running length has to count it too or the
        // mirror would disagree with itself across a restart.
        let header_padded = u32::try_from(header.len()).expect("padded record fits u32");
        let mut blob = header;
        let mut member_rel: Vec<(u32, u32)> = Vec::with_capacity(pairs.len()); // (rel_offset, padded)
        for (key, value) in pairs {
            let rel = u32::try_from(blob.len()).map_err(|_| Error::InvalidRecord {
                msg: "batch too large",
            })?;
            let rec = encode_record(key, value, RecordKind::Scalar, self.next_ts());
            let padded = u32::try_from(rec.len()).expect("padded record fits u32");
            member_rel.push((rel, padded));
            blob.extend_from_slice(&rec);
        }

        // Reservation: the batch's net delta to EVERY tenant it touches,
        // evaluated and applied in one atomic step under the SAME
        // `tenant_disk` mutex `set_scoped` uses, before `maybe_rotate`'s
        // `.await` below gives another writer a chance to run. A duplicate
        // key inside one batch nets to its LAST occurrence only - the same
        // fold the per-key accounting loop further down performs one key at
        // a time, done here in one pass because every size is already known
        // from `member_rel` and nothing has been written yet. `tenant`/
        // `disk_limit` decide only whether the batch is REFUSED; the deltas
        // for every tenant present are applied regardless, exactly like an
        // unlimited `set_scoped` still accounts.
        let mut last_new: AHashMap<&[u8], u64> = AHashMap::default();
        for ((key, _value), (_rel, padded)) in pairs.iter().zip(&member_rel) {
            last_new.insert(key, u64::from(*padded));
        }
        // `deltas` projects the replacement, for the check; `added` is what
        // the counter takes now. The replaced copies are released at
        // publication, as `set_scoped` releases its own.
        let (deltas, added) = {
            let index = self.inner.index.borrow();
            let mut deltas: AHashMap<u128, i128> = AHashMap::default();
            let mut added: AHashMap<u128, u64> = AHashMap::default();
            for (key, new_size) in &last_new {
                let dtenant = tenant_from_key(key);
                let old = index.get(key).map_or(0, |e| u64::from(e.size));
                *deltas.entry(dtenant).or_insert(0) += i128::from(*new_size) - i128::from(old);
                let a = added.entry(dtenant).or_insert(0);
                *a = a.saturating_add(*new_size);
            }
            (deltas, added)
        };
        // `added` goes back unless the batch publishes: see `DiskHold`.
        let hold = {
            let mut disk = self.inner.tenant_disk.lock();
            if let Some(limit) = disk_limit {
                let cur = disk.get(&tenant).copied().unwrap_or(0);
                let delta = deltas.get(&tenant).copied().unwrap_or(0);
                let projected = (i128::from(cur) + delta).max(0) as u64;
                if projected > limit {
                    return Err(Error::DiskQuota);
                }
            }
            DiskHold::take(&self.inner.tenant_disk, &mut disk, added)?
        };

        let blob_len = blob.len() as u64;
        if blob_len > self.inner.max_seg_size {
            return Err(Error::InvalidRecord {
                msg: "batch exceeds one segment",
            });
        }

        // One rotation decision for the whole blob, then one append: the members
        // cannot be split across segments or interleaved with another writer's
        // records, which is what makes the header/member run contiguous for
        // recovery.
        self.maybe_rotate(blob_len).await?;
        let (committer, seg_id, reserved) = {
            // Reserve synchronously - see the matching comment in
            // `append_raw` for why this must happen in the same
            // (non-`await`-ing) `RefCell` borrow that reads the committer,
            // not after the write completes.
            let a = self.inner.active.borrow();
            a.reserved
                .fetch_add(blob_len, std::sync::atomic::Ordering::AcqRel);
            (a.committer.clone(), a.id, Arc::clone(&a.reserved))
        };
        let reservation = Box::new(Reservation {
            counter: reserved,
            bytes: blob_len,
        });
        let (start, padded_total) = committer
            .append_holding(blob, durability, Some(reservation))
            .await
            .map_err(Error::Io)?;
        debug_assert_eq!(
            u64::from(padded_total),
            blob_len,
            "padded write size must match the blob_len maybe_rotate checked against"
        );

        // The batch header, before its members: it is in the segment, so it
        // is in the segment's length.
        self.inc_used(seg_id, header_padded, false);
        // Now durable: apply each member to the index + live-byte bookkeeping.
        // Same steps as `set_scoped`, minus the per-key durability wait
        // (already paid once).
        // The copies the batch replaces are the ones current now, released as
        // `set_scoped` releases its own: a concurrent write of one of these
        // keys may have replaced its copy while the batch committed.
        for key in last_new.keys() {
            let replaced = self
                .inner
                .index
                .borrow()
                .get(key)
                .map(|e| u64::from(e.size));
            if let Some(bytes) = replaced {
                self.release_disk(tenant_from_key(key), bytes);
            }
        }
        let mut index = self.inner.index.borrow_mut();
        let mut cache = self.inner.cache.borrow_mut();
        for ((key, _value), (rel, padded)) in pairs.iter().zip(&member_rel) {
            let offset = start + u64::from(*rel);
            if let Some(prev) = index.get(key).copied() {
                self.dec_live(prev.segment_id, prev.size);
            }
            self.inc_live(seg_id, *padded);
            // `set_many` writes its batch itself rather than through
            // `append_raw`, so it keeps the logical length itself too. Its
            // members are never tombstones.
            self.inc_used(seg_id, *padded, false);
            index.set(
                key.to_vec(),
                IndexEntry {
                    fingerprint: fingerprint(key),
                    segment_id: seg_id,
                    _pad: 0,
                    offset: u32::try_from(offset).expect("offset fits u32"),
                    size: *padded,
                },
            );
            // Invalidated, not cached. `set_many` is the bulk primitive: nobody
            // writes thousands of keys expecting to read them straight back,
            // and the cache has a byte budget, so caching the batch means
            // pushing out whatever was actually hot. Loading 669.405 keys into
            // a real store filled a 256 MB budget and evicted 150.760 entries.
            //
            // Removing rather than skipping: a key already cached would
            // otherwise keep its old value and be served stale.
            cache.remove(key);
        }
        hold.publish();
        Ok(())
    }

    /// DEL a key at the given durability. Returns `true` if the key existed.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn del(&self, key: &[u8], durability: Durability) -> Result<bool> {
        let _key = self.hold_key(key).await;
        // See `VLogInner::publication`: the tombstone's timestamp and the
        // removal from the index are one instant to a snapshot.
        let _publication = self.inner.publication.read().await;

        if self.inner.index.borrow().get(key).is_none() {
            return Ok(false);
        }

        let ts = self.next_ts();
        self.append_raw(key, b"", RecordKind::Tombstone, ts, durability)
            .await?;
        // What the delete removes is the copy current now: a write of the
        // same key may have replaced `prev` while the tombstone committed,
        // or another delete removed it, and released its bytes already.
        let current = { self.inner.index.borrow().get(key).copied() };
        let Some(prev) = current else {
            self.inner.cache.borrow_mut().remove(key);
            return Ok(true);
        };
        self.inner.index.borrow_mut().remove(key);
        self.dec_live(prev.segment_id, prev.size);
        self.inner.cache.borrow_mut().remove(key);
        // Disk quota: release the deleted record's bytes, key-derived tenant.
        self.release_disk(tenant_from_key(key), u64::from(prev.size));
        Ok(true)
    }

    /// MGET multiple keys. Returns a `Vec` parallel to `keys`.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn mget(&self, keys: &[&[u8]]) -> Result<Vec<Option<Bytes>>> {
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            out.push(self.get(k).await?);
        }
        Ok(out)
    }

    /// Barrier: everything written to the active segment before this call is
    /// on stable storage when it returns `Ok(())`.
    ///
    /// Including bytes a `Durability::Relaxed` batch left unsynced - the
    /// committer tracks them and syncs while any are outstanding, so this is a
    /// promise about the store and not about whichever batch happened to be
    /// pending. See `docs/adr-flush-barrier.md`.
    ///
    /// # Errors
    ///
    /// Returns an error if the flush fails. An `Err` means the barrier did not
    /// happen and no caller may treat it as one.
    pub async fn flush(&self) -> Result<()> {
        self.durable_barrier().await
    }

    /// Every byte written to the store before this call is on stable storage
    /// when it returns `Ok(())`: the active segment's and every sealed one's
    /// that could still owe a sync. A sealed committer leaves the list only
    /// once a flush of it has succeeded, so a failure is met again by the
    /// next barrier and never forgotten.
    async fn durable_barrier(&self) -> Result<()> {
        let active = { self.inner.active.borrow().committer.clone() };
        let sealed: Vec<GroupCommitter> = self.inner.sealing.borrow().iter().cloned().collect();
        for committer in &sealed {
            committer.flush().await?;
            self.inner
                .sealing
                .borrow_mut()
                .retain(|c| !c.same(committer));
        }
        active.flush().await?;
        Ok(())
    }

    /// Write an index snapshot for fast recovery. A later `open` loads the
    /// index directly and rescans only segments written after this point,
    /// turning recovery from O(dataset) into O(recent writes).
    ///
    /// # Errors
    ///
    /// Returns an error if the snapshot file cannot be written.
    pub async fn write_snapshot(&self) -> Result<(u64, u64)> {
        if self.inner.read_only {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "store opened read-only",
            )));
        }
        // `hwm` alone (a segment id) only lets recovery skip WHOLE segments,
        // so before the first roll it saves nothing: the active segment is
        // rescanned in full however recent the snapshot is. `size` is how much
        // of it these entries already cover, and is where recovery resumes.
        // One instant: no write is between reserving its bytes and publishing
        // its index entry while this is held, so the mark below covers exactly
        // the records these entries describe, and every timestamp already
        // handed out is in them. See `VLogInner::publication`.
        loop {
            let capture = self.inner.publication.write().await;
            // Taken inside the instant, with the entries: a change that arrives
            // while the file is being written belongs to the next snapshot, and
            // would be lost if this one claimed to cover the state at the moment
            // it finished.
            let covers = self.revision();
            let retired = self.inner.retired.get();
            // The committer's frontier, not the reserved size: a reservation can
            // stand for an append that failed, or for one whose caller was
            // cancelled before it could reconcile anything, and a high-water mark
            // past what the file holds sends recovery beyond records that are
            // there. Behind the truth is safe - the tail scan replays what follows
            // - ahead of it is not.
            let (hwm, hwm_offset) = {
                let a = self.inner.active.borrow();
                (a.id, a.committer.frontier())
            };
            let max_ts = self.inner.clock.get();
            let entries: Vec<(Vec<u8>, IndexEntry)> = {
                self.inner
                    .index
                    .borrow()
                    .iter()
                    .map(|(k, e)| (k.to_vec(), *e))
                    .collect()
            };
            let dir = self.inner.dir.clone();
            // Writing the file is not part of the instant: what the file says is
            // already decided, so writes can resume while it lands on disk.
            drop(capture);
            // Every entry above names a record written before this point. The
            // barrier makes each of them durable, in the active segment and in any
            // sealed one, and a snapshot is only ever written over it: what it
            // names survives whatever it survives.
            self.durable_barrier().await?;
            crate::failpoint::wait_before_snapshot_write(&dir, false).await;
            // One at a time with a compaction's removal of the old snapshot. A
            // capture taken before a segment was retired may name it; written
            // after the removal it would put that segment's keys back on disk.
            // Checked under the lock the removal holds: a segment retired since
            // the capture means capture again.
            let io = self.inner.snapshot_io.lock().await;
            if self.inner.retired.get() != retired {
                continue;
            }
            crate::failpoint::wait_before_snapshot_write(&dir, true).await;
            tokio::task::spawn_blocking(move || {
                snapshot::write(&dir, hwm, hwm_offset, max_ts, &entries)
            })
            .await
            .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))??;
            drop(io);
            // Only now: a write that failed describes nothing, and the next
            // periodic pass has to try again rather than skip.
            self.inner.snapshotted.set(Some(Saved {
                covers,
                stamp: (u64::from(hwm), hwm_offset),
            }));
            // Returned so a caller can stamp its own derived state with the exact
            // position this snapshot covers, which is what makes that state
            // reusable at the next open.
            return Ok((u64::from(hwm), hwm_offset));
        }
    }

    /// What a snapshot taken now would describe: the index's revision and the
    /// segments'.
    ///
    /// Two numbers, because two things can make a snapshot stale and neither
    /// sees the other: the index moving, and a segment being retired or made.
    fn revision(&self) -> (u64, u64) {
        (
            self.inner.index.borrow().revision(),
            self.inner.layout_revision.get(),
        )
    }

    /// What the last successful snapshot covers, if there was one.
    ///
    /// A periodic pass that skipped writing still has work to stamp: the
    /// snapshot on disk is the one that work belongs to, and answering "no
    /// snapshot" there would strand everything derived from it.
    #[must_use]
    pub fn last_snapshot_stamp(&self) -> Option<(u64, u64)> {
        self.inner.snapshotted.get().map(|saved| saved.stamp)
    }

    /// True when the snapshot on disk describes the index and the segments as
    /// they are now.
    #[must_use]
    pub fn snapshot_is_current(&self) -> bool {
        self.inner
            .snapshotted
            .get()
            .is_some_and(|saved| saved.covers == self.revision())
    }

    /// How far the snapshot on disk is behind the store.
    ///
    /// An open after a crash replays every change the snapshot does not
    /// describe, and whoever derives state from the log (a payload index)
    /// reads each of them back. This is what decides whether saving now is
    /// worth a snapshot's cost.
    #[must_use]
    pub fn snapshot_lag(&self) -> SnapshotLag {
        let state = self.revision();
        // With no snapshot yet every change the index has seen is behind.
        let covered = self
            .inner
            .snapshotted
            .get()
            .map_or(0, |saved| saved.covers.0);
        SnapshotLag {
            state,
            changes: state.0.saturating_sub(covered),
        }
    }

    /// Resolves once a compaction has retired a segment. The retirement
    /// removes the snapshot file, so until a new one is written a crash opens
    /// by reading every segment.
    ///
    /// One waiter. A retirement that happens while nobody waits is kept, so a
    /// pass that was busy still sees it afterwards; several in a row are one.
    pub async fn segment_retired(&self) {
        self.inner.retired_signal.notified().await;
    }

    /// Write a snapshot unless one already describes this exact state.
    ///
    /// For the periodic path, which runs whether or not anything happened. A
    /// store that is being read and not written would otherwise rewrite the
    /// same file for ever - and on a large index that file is not cheap.
    ///
    /// `None` means nothing had changed. An explicit
    /// [`write_snapshot`](Self::write_snapshot) is a different request and
    /// keeps its own contract: it always writes.
    ///
    /// # Errors
    ///
    /// Whatever `write_snapshot` returns.
    pub async fn write_snapshot_if_changed(&self) -> Result<Option<(u64, u64)>> {
        if let Some(saved) = self.inner.snapshotted.get()
            && saved.covers == self.revision()
        {
            return Ok(None);
        }
        self.write_snapshot().await.map(Some)
    }

    /// Where recovery started and what it replayed on top, when it seeded from
    /// a snapshot and the tail was short enough to track. `None` means no
    /// stamped cache may be reused.
    #[must_use]
    pub fn recovered_from(&self) -> Option<&RecoveredFrom> {
        self.inner.recovered.as_ref()
    }

    /// What the open that produced this state cost: re-reads, the bytes they
    /// moved, the comparisons the cache answered, and the time it took.
    ///
    /// A memory gain bought with reads is not a gain until both are reported,
    /// which is why these leave recovery together.
    #[must_use]
    pub fn recovery_cost(&self) -> RecoveryCost {
        self.inner.recovery_cost
    }

    /// Number of live keys in the index.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.index.borrow().len()
    }

    /// True if no live keys.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.index.borrow().is_empty()
    }

    /// Monotonic write sequence for this store: it advances by one on every
    /// durable SET and DEL (an N-pair MSET advances it by N) and never moves on
    /// a read. Restored across restart from the snapshot, so it does not reset.
    /// O(1), no lock.
    ///
    /// A cheap store version stamp: read it once, and an unchanged value means
    /// nothing was written since. Useful for change-detected STATS refresh,
    /// snapshot/backup consistency checks, and invalidating derived state.
    #[must_use]
    pub fn write_seq(&self) -> u64 {
        self.inner.clock.get()
    }

    /// Every live key, in unspecified order. One pass over the in-memory index;
    /// dead (deleted/tombstoned) keys are already absent from it, so they never
    /// appear. The returned `Vec` owns its bytes and outlives the internal
    /// borrow.
    ///
    /// For GC / compaction / backup / export / key-space audits that must visit
    /// every key once. Not a resumable cursor: the order is not stable across
    /// mutations (the index is a hash map). Materialises the whole key set; at
    /// large key counts prefer [`for_each_key`](Self::for_each_key), which
    /// streams without allocating.
    #[must_use]
    pub fn keys(&self) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(self.inner.index.borrow().len());
        self.for_each_key(|k| out.push(k.to_vec()));
        out
    }

    /// Visit every live key once, in unspecified order, without allocating: `f`
    /// is called with a borrow of each key. The zero-copy form of
    /// [`keys`](Self::keys) for GC / erasure / backup sweeps that do not need to
    /// keep the keys around.
    ///
    /// The index is borrowed for the whole walk, so `f` must not call back into
    /// this store in a way that mutates it (`set` / `del` would panic on the
    /// borrow). Collect what you need and act after the walk returns.
    pub fn for_each_key(&self, mut f: impl FnMut(&[u8])) {
        for (k, _) in self.inner.index.borrow().iter() {
            f(k);
        }
    }

    /// One window of the live keys, walked by their records: from `from`,
    /// segment by segment in id order, each record the index points to
    /// hands its key to `f` while the window holds fewer than `max_keys` and
    /// its bytes stay within `max_bytes`. Every live key is pointed to by
    /// exactly one record, so a walk resumed at each window's `next` hands
    /// each key once, as long as the index is unchanged, which the window's
    /// `revision` names. The records are read in chunks of at most `read`
    /// bytes; a record wider than that, or a key wider than `max_bytes`,
    /// with nothing taken, is the window's `need`.
    ///
    /// A whole walk reads every record once, those no key points to
    /// included: its cost is the segments', not the keys squared.
    ///
    /// # Errors
    /// A read of a segment failed.
    pub fn key_window(
        &self,
        from: KeyCursor,
        max_keys: usize,
        max_bytes: usize,
        read: usize,
        mut f: impl FnMut(&[u8]),
    ) -> std::io::Result<KeyWindow> {
        let index = self.inner.index.borrow();
        let segs = self.inner.read_segments.borrow();
        let revision = index.revision();
        let (mut taken, mut bytes, mut scanned) = (0usize, 0usize, 0u64);
        for seg in segs.iter().filter(|s| s.id >= from.segment) {
            let start = if seg.id == from.segment {
                from.offset
            } else {
                0
            };
            let mut wide = None;
            // The scan's window, read through again by the check below.
            let mut buf = Vec::new();
            let (offset, stop) = crate::segment::for_each_record_chunked_in(
                &mut buf,
                &seg.file,
                start,
                read,
                |want| {
                    if want <= read {
                        std::ops::ControlFlow::Continue(())
                    } else {
                        std::ops::ControlFlow::Break(())
                    }
                },
                |off, rec| {
                    if !index_points_at(&index, rec.key, seg.id, off) {
                        scanned += 1;
                        return std::ops::ControlFlow::Continue(());
                    }
                    if let Some(b) = window_take(taken, bytes, rec.key.len(), max_keys, max_bytes) {
                        scanned += 1;
                        bytes = b;
                        taken += 1;
                        f(rec.key);
                        std::ops::ControlFlow::Continue(())
                    } else {
                        wide = Some(rec.key.len());
                        std::ops::ControlFlow::Break(())
                    }
                },
            )?;
            let here = Some(KeyCursor {
                segment: seg.id,
                offset,
                taken: from.taken + taken as u64,
            });
            match stop {
                crate::segment::ScanStop::Caller => {
                    return Ok(KeyWindow {
                        revision,
                        next: here,
                        need: wide.filter(|_| taken == 0),
                        scanned,
                    });
                }
                crate::segment::ScanStop::WindowRefused { window } => {
                    return Ok(KeyWindow {
                        revision,
                        next: here,
                        need: (taken == 0).then_some(window),
                        scanned,
                    });
                }
                // The end of what the segment holds - its end, or a zero
                // header past its last record, the preallocation - goes on to
                // the next one. Any other stop is a record the walk cannot
                // read. Only the header is read: a record zeroed whole reads
                // as the end, and the count at the walk's end catches the
                // live keys it hid.
                crate::segment::ScanStop::EndOfFile => {}
                stop => {
                    let header = (offset + crate::record::HEADER_SIZE as u64).min(seg.file.size()?);
                    if !crate::verify::zeros_in(&seg.file, offset, header, &mut buf, read)? {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "segment {} at {offset}: a record the key walk cannot read ({stop:?})",
                                seg.id
                            ),
                        ));
                    }
                }
            }
        }
        // Every live key, once: a walk that ended short hid some behind a
        // record it read as an end.
        let walked = from.taken + taken as u64;
        if walked != index.len() as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "the walk of the live keys ended after {walked} of the {} the index holds",
                    index.len()
                ),
            ));
        }
        Ok(KeyWindow {
            revision,
            next: None,
            need: None,
            scanned,
        })
    }

    /// The segments a reclaim would consider, in the order it would reach
    /// them, with their open files: what a test needs to name one of them for
    /// a failpoint keyed by file, without restating the order itself.
    ///
    /// These are the candidates, before the reclaim's own survey narrows them
    /// to the ones actually worth rewriting.
    ///
    /// Only compiled for tests. The key a reclaim failpoint takes is the
    /// address of the file the reclaim is about to unlink, which nothing
    /// outside this module can otherwise reach. A test reading this before a
    /// pass sees the plan as it stands then: the pass seals the active segment
    /// first, which can add one target ahead of these.
    #[cfg(any(test, feature = "failpoints"))]
    #[must_use]
    pub fn reclaim_plan(&self) -> Vec<(u16, Arc<PlatformFile>)> {
        let segs = self.inner.read_segments.borrow();
        self.reclaim_targets()
            .into_iter()
            .filter_map(|id| segment_at(&segs, id).map(|s| (id, s.file.clone())))
            .collect()
    }

    /// Number of segment files currently open.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.inner.read_segments.borrow().len()
    }

    /// Bytes of the records the index points at, padding included: what is
    /// left of [`disk_bytes_total`](Self::disk_bytes_total) without the
    /// overwritten and deleted ones.
    #[must_use]
    pub fn live_bytes(&self) -> u64 {
        let segs = self.inner.read_segments.borrow();
        segs.iter().map(|s| s.live.get()).sum()
    }

    /// Approximate total bytes the vlog owns on disk, including dead
    /// records pending compaction. Sealed segments are sized at their
    /// rotation cap (`max_seg_size`); the trailing active segment uses
    /// its current write offset. Cheap to call (no `stat()`), suitable
    /// for the `STATS` / `/metrics` refresh path.
    #[must_use]
    pub fn disk_bytes_total(&self) -> u64 {
        let segs = self.inner.read_segments.borrow();
        let active_id = self.inner.active.borrow().id;
        let active_size = self.inner.active.borrow().committer.frontier();
        let sealed_count = segs.iter().filter(|s| s.id != active_id).count() as u64;
        sealed_count.saturating_mul(self.inner.max_seg_size) + active_size
    }

    /// The active segment's failpoint key, for a test of another crate
    /// arming this log's commit failpoints.
    #[cfg(any(test, feature = "failpoints"))]
    #[must_use]
    pub fn active_file_key(&self) -> u64 {
        let id = self.inner.active.borrow().id;
        let segments = self.inner.read_segments.borrow();
        let segment = segments
            .iter()
            .find(|s| s.id == id)
            .expect("the active segment is readable");
        crate::failpoint::file_key(&segment.file)
    }

    /// Scope storage operations to `tenant` for per-tenant cache accounting.
    ///
    /// Returns a zero-cost [`TenantView`] (a `&VLog` plus the tenant id). Every
    /// write/read through the view charges its cache residency to `tenant`,
    /// instead of the unscoped default `0` used by the bare [`VLog`] methods.
    /// This is the first-class scope on which per-tenant quota, eviction
    /// fairness, and snapshots hang.
    #[must_use]
    pub fn tenant(&self, tenant: u128) -> TenantView<'_> {
        TenantView {
            vlog: self,
            tenant,
            disk_limit: None,
        }
    }

    /// Bytes of hot-key cache currently charged to `tenant` (0 if none).
    #[must_use]
    pub fn tenant_cache_bytes(&self, tenant: u128) -> usize {
        self.inner.cache.borrow().charged_bytes(tenant)
    }

    /// The entries this store's tenant table has room for, and its credit.
    #[must_use]
    pub fn tenant_table(&self) -> (usize, u64) {
        self.inner.tenant_disk.lock().table()
    }

    /// Live on-disk bytes (padded KV records) charged to `tenant` (0 if none).
    #[must_use]
    pub fn tenant_disk_bytes(&self, tenant: u128) -> u64 {
        self.inner
            .tenant_disk
            .lock()
            .get(&tenant)
            .copied()
            .unwrap_or(0)
    }

    /// Ask `hold` for each rotation's bytes before it makes anything, each
    /// credit kept by what it covers: the segment list's growth past its
    /// capacity now, by the list; [`SEGMENT_STORE`], by the preparation and
    /// then the new segment; [`SEGMENT_COMMITTER`] and the committer's table
    /// room, by its state; the task cells, by the runtime ([`Keeper::Runtime`]).
    /// An error from any fails the rotation, and the append that needed it,
    /// with that error.
    pub fn hold_growth(
        &self,
        hold: impl FnMut(u64, Keeper) -> std::io::Result<Box<dyn Send>> + 'static,
    ) {
        *self.inner.list_growth.borrow_mut() = (self.inner.read_segments.borrow().capacity(), None);
        *self.inner.growth.borrow_mut() = Some(Box::new(hold));
    }

    /// Replace the hot-key cache with an empty one of `bytes`; `1` keeps
    /// nothing, no entry costing that little. For a log whose values are
    /// each read once, where a cache only holds memory.
    pub fn set_cache_budget(&self, bytes: usize) {
        *self.inner.cache.borrow_mut() = S3Fifo::new(bytes);
    }

    /// Hot-key cache statistics: `(bytes_used, evictions, n_keys, byte_budget)`.
    #[must_use]
    pub fn cache_stats(&self) -> (u64, u64, u64, u64) {
        let cache = self.inner.cache.borrow();
        (
            cache.current_bytes() as u64,
            cache.evictions(),
            self.inner.index.borrow().len() as u64,
            cache.budget() as u64,
        )
    }

    /// The hot-key cache's queue state, for the tests that churn it:
    /// `(tokens, bytes, stale bytes, stale ceiling)`.
    #[cfg(test)]
    fn cache_queue_state(&self) -> (usize, usize, usize, usize) {
        self.inner.cache.borrow().queue_state()
    }

    /// Replace the hot-key cache with a small one, so a test reaches the
    /// ceiling on stale queue storage in seconds rather than in half a million
    /// writes. Drops whatever was cached, which a test does not mind.
    #[cfg(test)]
    fn shrink_cache_for_test(&self, budget_bytes: usize) {
        *self.inner.cache.borrow_mut() = S3Fifo::new(budget_bytes);
    }

    /// Total `pread` calls across all segments; a cache-effectiveness stat.
    /// The recovery scan uses synchronous reads and is not counted.
    #[must_use]
    pub fn disk_reads(&self) -> u64 {
        self.inner
            .read_segments
            .borrow()
            .iter()
            .map(|s| s.file.read_count())
            .sum()
    }

    // ── Compaction ────────────────────────────────────────────────────────────

    /// Pick a non-active segment whose live-bytes ratio is below `threshold`.
    ///
    /// Measured against the segment's LOGICAL length - the bytes appended to
    /// it - and not against its file length, which after preallocation is the
    /// rotation cap and stays there. Dividing by the cap made a nearly empty
    /// segment look mostly dead however live it was, so a segment holding
    /// nothing but live records was picked, found to have nothing to recover,
    /// left alone, and picked again on the next tick, for ever - with the
    /// segments behind it never reached.
    ///
    /// Tombstones count as unrecoverable here: while the key stays deleted a
    /// compaction has to carry the tombstone forward, so it cannot give those
    /// bytes back either.
    ///
    /// A segment this process has not read has no ratio to measure. One of
    /// them is offered when nothing else qualifies: compacting it reads it,
    /// which is what establishes the numbers, so a store that came up from a
    /// snapshot learns what its old segments hold over a few ticks instead of
    /// staying blind to them until an erasure.
    pub fn pick_compaction_candidate(&self, threshold: f64) -> Option<u16> {
        let active_id = self.inner.active.borrow().id;
        let segs = self.inner.read_segments.borrow();
        let mut unread = None;
        for s in segs.iter() {
            if s.id == active_id {
                continue;
            }
            if !s.verified.get() {
                unread = unread.or(Some(s.id));
                continue;
            }
            let used = s.used.get();
            if used == 0 {
                continue;
            }
            let unrecoverable = s.live.get().saturating_add(s.tombs.get());
            if unrecoverable >= used {
                continue; // nothing in it can be given back
            }
            #[allow(clippy::cast_precision_loss)]
            let ratio = unrecoverable as f64 / used as f64;
            if ratio < threshold {
                return Some(s.id);
            }
        }
        unread
    }

    /// Compact one segment if any is below the live-ratio threshold.
    ///
    /// Returns the id of the segment that was compacted, if any.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn maybe_compact(&self) -> Result<Option<u16>> {
        self.refuse_if_read_only()?;
        match self.pick_compaction_candidate(COMPACTION_LIVE_RATIO) {
            Some(id) => {
                // `Some` means a segment is gone. A segment that turned out
                // to have nothing to recover was read and left alone, and
                // reporting that as a compaction would count a run that did
                // not happen.
                // Its own tally: one segment, and not a reclaim, so the
                // reclaim counters are not about it.
                let mut tally = ReclaimTally::compaction();
                let work = self.compact_segment_counted(id, &mut tally).await?;
                Ok(work.reclaimed_source.then_some(id))
            }
            None => Ok(None),
        }
    }

    /// Physically reclaim every dead byte in the store: seal the active
    /// segment, then compact every sealed segment that holds any dead record.
    /// Returns the number of dead bytes reclaimed.
    ///
    /// `del`/overwrite only tombstone: the old value stays in its segment until
    /// compaction rewrites the segment without it. The background loop only
    /// compacts a segment once it is past `COMPACTION_LIVE_RATIO` dead, so a
    /// freshly deleted value can linger indefinitely. This forces the issue for
    /// erasure-with-guarantee (GDPR): after it returns, no tombstoned value
    /// remains on disk.
    ///
    /// It reads more than it gives back, for two reasons worth knowing before
    /// calling it on a schedule. Every segment holding a tombstone is read:
    /// only the newest tombstone of a key keeps anything buried, and which of
    /// two is the newest is a fact about two segments. And every segment a
    /// recovery snapshot let the open skip is read the first time, because
    /// what those hold was never established. Both readings are reported in
    /// [`ReclaimStats::scanned_bytes`].
    ///
    /// Store-wide, not scoped: a segment interleaves every tenant's records in
    /// write order, so "reclaim only tenant T" is not expressible at this
    /// layer. Reclaiming other tenants' already-dead bytes too is harmless.
    /// O(bytes in segments that have any dead record) - heavy; call it after a
    /// batch of deletes, not per key.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn reclaim_all_dead(&self) -> Result<u64> {
        Ok(self.reclaim_all_dead_stats().await?.reclaimed_bytes)
    }

    /// [`reclaim_all_dead`](Self::reclaim_all_dead), with a receipt for the
    /// physical work it did rather than only the bytes it gave back.
    ///
    /// The freed bytes are not the cost. The work is proportional to the
    /// segments that had to be read and rewritten, which is why the receipt
    /// names all three: see [`ReclaimStats`].
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure. A failure part way through is an
    /// error and not a receipt: the segments finished before it stay
    /// finished, because they really were, but no caller is handed an `Ok`
    /// describing a reclaim that did not complete.
    pub async fn reclaim_all_dead_stats(&self) -> Result<ReclaimStats> {
        self.reclaim_all_dead_with(true).await
    }

    /// The reclaim without its closing sweep: every dead value gone, and
    /// each deleted key's newest tombstone still carried. What the tests
    /// of that choice read; tests outside the crate reach it through the
    /// `failpoints` feature.
    #[cfg(any(test, feature = "failpoints"))]
    pub async fn reclaim_rewrite_phase_stats(&self) -> Result<ReclaimStats> {
        self.reclaim_all_dead_with(false).await
    }

    async fn reclaim_all_dead_with(&self, sweep_tombstones: bool) -> Result<ReclaimStats> {
        let (mut tally, started_at) = self.reclaim_rewrite().await?;
        if sweep_tombstones {
            self.reclaim_sweep(&mut tally, started_at).await?;
        }
        Ok(tally.stats())
    }

    /// The first half of a reclaim: every dead value in the segments there
    /// are when it starts is read, and the segments that hold one rewritten
    /// without it. Returns what it decided and the clock it started at.
    async fn reclaim_rewrite(&self) -> Result<(ReclaimTally, u64)> {
        self.refuse_if_read_only()?;
        // Seal the active segment so its own dead bytes become compactable
        // (the active segment is never a compaction candidate). A huge
        // `incoming` forces the rotation unless the active is empty, in which
        // case it holds nothing to reclaim anyway.
        self.maybe_rotate(self.inner.max_seg_size).await?;

        // What a tombstone stamped before this has to bury is on disk now and
        // in the targets below; what is stamped after it is not this reclaim's.
        let started_at = self.inner.clock.get();
        // The targets are fixed up front, so segments written by this pass's
        // own relocations are never picked and the loop cannot diverge.
        let targets = self.reclaim_targets();
        let mut tally = ReclaimTally::reclaim();

        // First pass over them: read, and decide nothing yet.
        //
        // Which of two tombstones for one key keeps it buried is the one with
        // the higher timestamp, and that is a fact about two segments: a
        // decision taken while rewriting would have already carried the older
        // one forward by the time it met the newer, and keeping both would
        // never converge. So every target is read first, every tombstone
        // noted, and only then is anything written. What this establishes also
        // corrects each segment's own counts, which is why the list below is
        // exact where the one above could only be a guess.
        let mut rewrite = Vec::with_capacity(targets.len());
        for &id in &targets {
            // Every target is read before anything is rewritten, including a
            // segment this process has read before and found no tombstone in:
            // its own counts would say whether it holds dead bytes, but only a
            // reading now says it is still readable to its end. Meeting damage
            // while compacting it, after others were rewritten on a tally
            // that did not include it, is what this rules out.
            let may_hold = self.may_hold_a_tombstone(id);
            if self.survey_segment(id, &mut tally).await? || !may_hold {
                rewrite.push(id);
            }
        }
        // A segment whose own contents looked settled but which holds a
        // tombstone a higher-timestamped one supersedes has bytes to give back
        // after all.
        for &id in &targets {
            if !rewrite.contains(&id) && tally.superseded_segments().contains(&id) {
                rewrite.push(id);
            }
        }
        rewrite.sort_unstable_by(|a, b| b.cmp(a));

        for id in rewrite {
            // Each segment records its own work as it goes, so an error here
            // leaves the reads and writes that really happened counted, and
            // returns no receipt for them.
            self.compact_segment_counted(id, &mut tally).await?;
        }
        Ok((tally, started_at))
    }

    /// The second half: every dead value the first half found is gone, and
    /// the removals are durable, so a tombstone stamped before `started_at`,
    /// for a key that stays deleted, buries nothing. Each one carried forward
    /// is a key a recovery has to hold for as long as the store lives. It
    /// runs only after the first half returned: a failure there leaves a
    /// value on disk, and its tombstone with it.
    async fn reclaim_sweep(&self, tally: &mut ReclaimTally, started_at: u64) -> Result<()> {
        self.maybe_rotate(self.inner.max_seg_size).await?;
        tally.sweep_before = Some(started_at);
        let mut sweep = self.reclaim_targets();
        sweep.retain(|&id| self.may_hold_a_tombstone(id));
        sweep.sort_unstable_by(|a, b| b.cmp(a));
        for id in sweep {
            self.compact_segment_counted(id, tally).await?;
        }
        Ok(())
    }

    /// Tombstone bytes and total bytes of the sealed segments this process has
    /// read to their end: what a reclaim could bring to nothing, and what it
    /// would have to read. A segment not read yet is in neither.
    #[must_use]
    pub fn tombstone_bytes(&self) -> (u64, u64) {
        let active_id = self.inner.active.borrow().id;
        self.inner
            .read_segments
            .borrow()
            .iter()
            .filter(|s| s.id != active_id && s.verified.get())
            .fold((0u64, 0u64), |(tombs, used), s| {
                (
                    tombs.saturating_add(s.tombs.get()),
                    used.saturating_add(s.used.get()),
                )
            })
    }

    /// What this process knew of a segment's contents no longer holds: its
    /// counts are a reading's again, not a fact.
    fn unverify(&self, seg_id: u16) {
        if let Some(seg) = segment_at(&self.inner.read_segments.borrow(), seg_id) {
            seg.verified.set(false);
        }
    }

    /// Could this segment hold a tombstone?
    ///
    /// True when it does, and true when this process has not read it and so
    /// cannot say. False only for a segment whose records this process has
    /// counted and found none among them.
    fn may_hold_a_tombstone(&self, seg_id: u16) -> bool {
        let segs = self.inner.read_segments.borrow();
        segment_at(&segs, seg_id).is_none_or(|s| !s.verified.get() || s.tombs.get() > 0)
    }

    /// Read one segment to learn what it holds, writing nothing.
    ///
    /// Establishes the segment's own counts from the records that are really
    /// there, notes every tombstone of a still-deleted key in `tally`, and
    /// answers whether anything in it can be given back on what this segment
    /// alone shows: a record that is no longer the live copy of its key, or a
    /// tombstone whose key has come back. Whether one of its tombstones is
    /// superseded by a higher-timestamped one elsewhere is not knowable here,
    /// and the caller asks `tally` about that once every segment is surveyed.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    async fn survey_segment(&self, seg_id: u16, tally: &mut ReclaimTally) -> Result<bool> {
        let file = {
            let segs = self.inner.read_segments.borrow();
            segment_at(&segs, seg_id).map(|s| s.file.clone())
        };
        let Some(file) = file else {
            return Ok(false); // already gone
        };
        let mut used = 0u64;
        let mut tombs = 0u64;
        let mut recoverable = false;
        let mut offset = 0u64;
        // Windowed and off this runtime, for the same reason the compaction is:
        // a reclaim surveys every segment in the store, and a survey that read
        // synchronously here would stop the shard answering for the length of
        // the store.
        loop {
            let Some(window) = self.read_window(&file, offset, tally, false).await? else {
                break;
            };
            let next = {
                let index = self.inner.index.borrow();
                crate::scanning(|| {
                    crate::segment::for_each_record_in(&window.bytes, offset, |off, rec| {
                        let padded = padded_record_size(rec.key.len(), rec.value.len()) as u64;
                        used = used.saturating_add(padded);
                        if rec.kind == RecordKind::Tombstone {
                            tombs = tombs.saturating_add(padded);
                            match index.get(rec.key) {
                                // The key came back: this tombstone buries nothing.
                                Some(_) => recoverable = true,
                                None => tally.note_tombstone(rec.key, rec.ts, seg_id, off),
                            }
                        } else if !index_points_at(&index, rec.key, seg_id, off) {
                            recoverable = true;
                        }
                        std::ops::ControlFlow::Continue(())
                    })
                })
            };
            if next == offset {
                break;
            }
            offset = next;
        }
        if let Err(e) = confirm_read_to_end(&file, seg_id, offset).await {
            self.unverify(seg_id);
            return Err(e);
        }
        let segs = self.inner.read_segments.borrow();
        if let Some(seg) = segment_at(&segs, seg_id) {
            seg.used.set(used);
            seg.tombs.set(tombs);
            seg.verified.set(true);
        }
        Ok(recoverable)
    }

    /// Take a cut for a hot copy: every segment in the inventory but those a
    /// compaction has retired, named by its file's identity, its prefix the
    /// bytes of the records published so far, and pinned until the lease is
    /// closed, expired or dropped. The cut is taken under the publication
    /// lock with no await, so a write is wholly before it or after it, and so
    /// is a compaction's decision to retire a segment. The lease is admitted
    /// against `options` and the owner's [`set_backup_limits`](Self::set_backup_limits)
    /// in the same step, or nothing is pinned.
    ///
    /// # Errors
    ///
    /// [`BackupError::LineageFailed`](crate::backup::BackupError::LineageFailed)
    /// once a cut's barrier has failed in this open;
    /// [`BackupError::DurabilityFault`](crate::backup::BackupError::DurabilityFault)
    /// if this one's fails; `InvalidRequest` for options that admit no read
    /// or no deadline; `Busy` and `RetentionExceeded` past a limit;
    /// `Deadline` once `begin_deadline` has passed, with nothing kept; an IO
    /// error if a segment's file cannot be stat'ed.
    pub async fn begin_backup(
        &self,
        options: crate::backup::BackupOptions,
    ) -> std::result::Result<crate::backup::BackupLease, crate::backup::BackupError> {
        if options.max_chunk_bytes == 0
            || options.ttl.is_zero()
            || std::time::Instant::now().checked_add(options.ttl).is_none()
        {
            return Err(crate::backup::BackupError::InvalidRequest(format!(
                "{options:?} admits no read or no deadline"
            )));
        }
        if self.inner.pins.lock().lineage_failed() {
            return Err(crate::backup::BackupError::LineageFailed);
        }
        let producer = crate::backup::incarnation()?;
        let capture = match options.begin_deadline {
            Some(at) => tokio::time::timeout_at(
                tokio::time::Instant::from_std(at),
                self.inner.publication.write(),
            )
            .await
            .map_err(|_| crate::backup::BackupError::Deadline)?,
            None => self.inner.publication.write().await,
        };
        let lease = self.cut(&options, producer)?;
        drop(capture);
        #[cfg(test)]
        if let Some(hook) = backup_tests::BEFORE_BARRIER.with(|h| h.borrow_mut().take()) {
            hook();
        }
        // Every byte of the cut was handed to a committer before this
        // barrier. One that fails is never retried into a cut: the lease and
        // its pins go, and so does every later Begin of this open.
        if let Err(e) = self.durable_barrier().await {
            self.inner.pins.lock().fail_lineage();
            return Err(crate::backup::BackupError::DurabilityFault(e.to_string()));
        }
        // The barrier is let finish, then the deadline judged: a lease given
        // past it would be one the caller has given up on. Dropping it gives
        // back the cut's pins, its lease slot and its retention.
        if options
            .begin_deadline
            .is_some_and(|at| std::time::Instant::now() >= at)
        {
            drop(lease);
            return Err(crate::backup::BackupError::Deadline);
        }
        Ok(lease)
    }

    /// What every hot copy of this store is allowed together.
    pub fn set_backup_limits(&self, limits: crate::backup::BackupLimits) {
        self.inner.pins.lock().set_limits(limits);
    }

    /// The cut itself, synchronous: inventory, admission and pins in one step.
    fn cut(
        &self,
        options: &crate::backup::BackupOptions,
        producer: [u8; 16],
    ) -> std::result::Result<crate::backup::BackupLease, crate::backup::BackupError> {
        let segs = self.inner.read_segments.borrow();
        let mut pins = self.inner.pins.lock();
        // A sync that failed anywhere in the store's history ends the lineage,
        // however it was met: an ordinary write's, a barrier's, this Begin's.
        if segs.iter().any(|s| s.file.sync_failed()) {
            pins.fail_lineage();
        }
        if pins.lineage_failed() {
            return Err(crate::backup::BackupError::LineageFailed);
        }
        let opening = pins.opening();
        let mut inventory = Vec::with_capacity(segs.len());
        for s in segs.iter().filter(|s| !pins.is_retiring(s.id)) {
            let (dev, ino) = s.file.identity().map_err(crate::backup::BackupError::Io)?;
            let path = segment_path(std::path::Path::new(""), s.id);
            inventory.push((s.id, dev, ino, path, s.used.get(), s.file.clone()));
        }
        inventory.sort_unstable_by_key(|e| e.0);
        let files = inventory.iter().map(|e| e.5.clone()).collect();
        let held = inventory.iter().map(|e| (e.0, (e.1, e.2))).collect();
        let session = pins.begin(held, options, std::time::Instant::now())?;
        let inventory = inventory
            .into_iter()
            .map(
                |(segment, dev, ino, path, prefix_len, _)| crate::backup::InventoryEntry {
                    object: crate::backup::ObjectId {
                        opening,
                        session,
                        segment,
                        dev,
                        ino,
                    },
                    path,
                    prefix_len,
                },
            )
            .collect();
        drop(pins);
        let context = crate::backup::manifest::Context {
            producer,
            opening,
            session,
            durability: crate::backup::effective_class(),
        };
        Ok(crate::backup::BackupLease::new(
            context,
            inventory,
            files,
            options.max_chunk_bytes,
            self.inner.pins.clone(),
        ))
    }

    /// Compact `seg_id`: relocate its still-live records into the active
    /// segment, then delete the source file. The active segment is never
    /// compacted.
    ///
    /// Relocations are written at `Relaxed` durability so they batch through
    /// the committer; before the source is unlinked, every destination segment
    /// gets one `F_FULLFSYNC`. This turns compaction from one fsync per record
    /// into one per destination segment (usually one, two if the active
    /// segment rotated mid-compaction).
    ///
    /// Returns the number of live records relocated.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn compact_segment(&self, seg_id: u16) -> Result<usize> {
        self.refuse_if_read_only()?;
        let mut tally = ReclaimTally::compaction();
        Ok(self
            .compact_segment_counted(seg_id, &mut tally)
            .await?
            .moved_records)
    }

    /// [`compact_segment`](Self::compact_segment), with the bytes it wrote as
    /// well as the records it moved.
    /// The sealed segments a reclaim would read, in the order it reads them,
    /// decided from what each one holds and what is known to be unrecoverable
    /// in it: live records, and tombstones the index still needs.
    ///
    /// No file is read to decide, and a segment with nothing recoverable is
    /// not read at all. That is what makes a reclaim cost the segments that
    /// hold dead records rather than every segment in the store.
    fn reclaim_targets(&self) -> Vec<u16> {
        let active_id = self.inner.active.borrow().id;
        let segs = self.inner.read_segments.borrow();
        let mut ids: Vec<u16> = segs
            .iter()
            .filter(|s| s.id != active_id)
            .filter(|s| {
                // Not read yet, so its numbers mean nothing and the only way
                // to know what it holds is to read it.
                if !s.verified.get() {
                    return true;
                }
                let used = s.used.get();
                if used == 0 {
                    return false;
                }
                if s.live.get().saturating_add(s.tombs.get()) < used {
                    return true;
                }
                // It holds a tombstone. Whether that tombstone is the newest
                // one for its key, or a leftover a newer one has already
                // buried, is a fact about two segments, and no number kept on
                // this one can answer it: the pass reads them and compares.
                s.tombs.get() > 0
            })
            .map(|s| s.id)
            .collect();
        // Newest first, stated rather than inherited from whatever order the
        // inventory happens to be in. Nothing depends on it any more - which
        // tombstone of a key to keep is settled by timestamp, before any of
        // this is rewritten - but a fixed order makes a pass that stops part
        // way leave a predictable store behind.
        ids.sort_unstable_by(|a, b| b.cmp(a));
        ids
    }

    /// `tally` is what the caller is keeping across segments: the tombstones
    /// already kept, the receipt so far, and whether the reclaim counters are
    /// about this work. It is recorded into as the work happens, not at the
    /// end, so a failure part way leaves what was really done counted.
    async fn compact_segment_counted(
        &self,
        seg_id: u16,
        tally: &mut ReclaimTally,
    ) -> Result<CompactionWork> {
        if self.inner.active.borrow().id == seg_id {
            return Ok(CompactionWork::default()); // never compact the segment being appended to
        }
        let file = {
            let segs = self.inner.read_segments.borrow();
            segment_at(&segs, seg_id).map(|s| s.file.clone())
        };
        let Some(file) = file else {
            return Ok(CompactionWork::default()); // already gone
        };
        // Telemetry: track that this compaction is in flight from now
        // until any return path. The RAII guard handles the `--` side
        // for all early returns and the normal end.
        let _gauge = InFlightCompaction::start();

        // The source is walked in windows, and every window is read off this
        // runtime. Two things follow from that: a compaction never holds more
        // than a window of the segment, and the thread that answers GET and
        // SET is never the thread waiting on a `pread` of somebody else's
        // maintenance.
        //
        // Two walks, and the second one is conditional. The first establishes
        // what the segment holds, notes its tombstones and finds out whether
        // any data record is already dead. The second runs ONLY when none is:
        // a segment whose every data record is still live can still be worth
        // compacting, but only if one of its tombstones is no longer needed,
        // and that answer needs every tombstone in the store before it can be
        // trusted. When a dead data record has already been seen there is
        // nothing to decide, and the walk is skipped.
        let mut source_bytes = 0u64;
        let mut tombstone_bytes = 0u64;
        let mut dead_data_seen = false;
        let mut tombstones_seen = 0u64;
        let mut offset = 0u64;
        loop {
            let Some(window) = self.read_window(&file, offset, tally, false).await? else {
                break;
            };
            let next = {
                let index = self.inner.index.borrow();
                crate::scanning(|| {
                    crate::segment::for_each_record_in(&window.bytes, offset, |off, rec| {
                        let padded = padded_record_size(rec.key.len(), rec.value.len()) as u64;
                        source_bytes = source_bytes.saturating_add(padded);
                        if rec.kind == RecordKind::Tombstone {
                            tombstones_seen += 1;
                            tombstone_bytes = tombstone_bytes.saturating_add(padded);
                            if index.get(rec.key).is_none() {
                                tally.note_tombstone(rec.key, rec.ts, seg_id, off);
                            }
                        } else if !index_points_at(&index, rec.key, seg_id, off) {
                            dead_data_seen = true;
                        }
                        std::ops::ControlFlow::Continue(())
                    })
                })
            };
            if next == offset {
                break; // nothing whole left in this window: the file ends here
            }
            offset = next;
        }
        // Before the counts, the tombstone decisions and the unlink: a walk
        // that stopped short of the segment's end has not established what it
        // holds.
        if let Err(e) = confirm_read_to_end(&file, seg_id, offset).await {
            self.unverify(seg_id);
            return Err(e);
        }
        // What the segment holds, now established by reading it rather than
        // carried over from anywhere. A segment that came up unverified stops
        // being a candidate on every pass from here on, and one whose numbers
        // had drifted gets them back.
        {
            let segs = self.inner.read_segments.borrow();
            if let Some(seg) = segment_at(&segs, seg_id) {
                seg.used.set(source_bytes);
                seg.tombs.set(tombstone_bytes);
                seg.verified.set(true);
            }
        }
        // The block above must release its borrow before the `retain` this
        // function reaches further down: this survived unnoticed as long as
        // the lookup was a `.borrow()` temporary living only for the `if let`
        // - naming it `segs` as a local extends it to the end of the
        // function, which is exactly what a later `borrow_mut` does not
        // survive. Kept explicit rather than trusted to NLL a second time.

        // Nothing to recover, nothing to do. A segment whose every record is
        // still the live copy of its key would be read, written out again byte
        // for byte and unlinked, to give back nothing: the same bytes in a
        // different file. Deciding it before any write is what makes a reclaim
        // cost the segments that hold dead records rather than every segment
        // in the store.
        //
        // A tombstone is needed only while its key stays deleted, and then
        // only the one with the highest timestamp for that key: recovery keeps
        // the highest-timestamped record of a key, so that one buries every
        // older record of it and the ones before it bury nothing. The answer
        // comes from the tally, which by now has been told about every
        // tombstone in this segment - and in a full reclaim, about every
        // tombstone in the store.
        if !dead_data_seen {
            let mut a_tombstone_can_go = false;
            let mut offset = 0u64;
            while !a_tombstone_can_go && tombstones_seen > 0 {
                let Some(window) = self.read_window(&file, offset, tally, false).await? else {
                    break;
                };
                let next = {
                    let index = self.inner.index.borrow();
                    crate::scanning(|| {
                        crate::segment::for_each_record_in(&window.bytes, offset, |off, rec| {
                            if rec.kind == RecordKind::Tombstone
                                && !tally.carries_tombstone(
                                    index.get(rec.key).is_some(),
                                    rec.key,
                                    rec.ts,
                                    seg_id,
                                    off,
                                )
                            {
                                a_tombstone_can_go = true;
                                return std::ops::ControlFlow::Break(());
                            }
                            std::ops::ControlFlow::Continue(())
                        })
                    })
                };
                if next == offset {
                    break;
                }
                offset = next;
            }
            if !a_tombstone_can_go {
                return Ok(CompactionWork::default());
            }
        }

        let mut moved = 0usize;
        // Padded bytes relocated during this run, ticked once at the end.
        let mut moved_bytes: u64 = 0;
        let mut dest_files: Vec<(u16, Arc<PlatformFile>)> = Vec::new();

        // Move what has to move. A relocated record is written out exactly as
        // it was read - same bytes, same timestamp, same CRC - so it travels
        // as the bytes it already is: one copy, charged to the credit before
        // it exists, and released when the committer is done with it rather
        // than when this loop moves on.
        let mut offset = 0u64;
        loop {
            let Some(window) = self.read_window(&file, offset, tally, true).await? else {
                break;
            };
            let mut movers: Vec<(u64, std::ops::Range<usize>)> = Vec::new();
            let next = {
                let index = self.inner.index.borrow();
                crate::scanning(|| {
                    crate::segment::for_each_record_in(&window.bytes, offset, |off, rec| {
                        let padded = padded_record_size(rec.key.len(), rec.value.len());
                        let moves = if rec.kind == RecordKind::Tombstone {
                            tally.carries_tombstone(
                                index.get(rec.key).is_some(),
                                rec.key,
                                rec.ts,
                                seg_id,
                                off,
                            )
                        } else {
                            index_points_at(&index, rec.key, seg_id, off)
                        };
                        if moves {
                            let at = usize::try_from(off - offset).expect("inside the window");
                            movers.push((off, at..at + padded));
                        }
                        std::ops::ControlFlow::Continue(())
                    })
                })
            };
            if window.one_oversized_record && movers.len() == 1 {
                // One record, one buffer, one credit: it goes to the committer
                // as it stands. Its key is the only thing copied out first -
                // the index needs it after the write, and by then the buffer
                // belongs to the committer.
                let at = movers[0].0;
                let Window { bytes, credit, .. } = window;
                let key = crate::record::decode_record_ref(&bytes)?.key.to_vec();
                // The committer gets a clone, this frame keeps one: the key
                // copy outlives the write - the index is repointed after it -
                // and credit that came back while the copy was still here
                // would let the next oversized record in beside it.
                let outcome = self
                    .relocate_one(seg_id, at, &key, bytes, Arc::clone(&credit))
                    .await?;
                if let Some((nseg, dest_file, npad, is_data)) = outcome {
                    if !dest_files.iter().any(|&(id, _)| id == nseg) {
                        dest_files.push((nseg, dest_file));
                    }
                    moved_bytes += u64::from(npad);
                    if is_data {
                        moved += 1;
                    }
                }
                drop(key);
                drop(credit);
            } else {
                if !movers.is_empty() {
                    let (batch_moved, batch_bytes) = self
                        .relocate_batch(seg_id, &window, movers, &mut dest_files)
                        .await?;
                    moved += batch_moved;
                    moved_bytes += batch_bytes;
                }
                crate::sections::timed(crate::sections::Section::Release, || drop(window));
            }
            if next == offset {
                break;
            }
            offset = next;
        }

        // Each relocation's `append_raw` used `Durability::Relaxed` (no
        // per-record fsync), so a compaction that moves many records can
        // leave a large run of dirty pages sitting entirely unflushed. Nudge
        // writeback for each destination now, before the blocking durability
        // call below - by the time that call actually waits, the kernel has
        // already had a head start pushing the pages out, instead of the
        // wait absorbing the whole compaction's writeback in one go.
        // Best-effort: `sync_file_range` gives no durability guarantee on
        // its own and its failure does not change the correctness of the
        // `sync_durable` call that follows, so errors are not propagated.
        //
        // Both loops below use the file handle captured per-relocation in
        // `dest_files`, not a fresh by-id lookup into `read_segments` - a
        // *different*, concurrent `compact_segment` call can delete a
        // destination out of `read_segments` (and unlink its path) between
        // this compaction's relocation phase and this point, and unlinking
        // does not invalidate an already-open fd: `sync_durable` on the
        // captured handle still flushes whatever this compaction wrote to
        // it. A fresh `find(|s| s.id == dest)` lookup here would instead
        // silently skip that destination's fsync entirely.
        for (_, dest_file) in &dest_files {
            if dest_file.hint_writeback(0, 0).await.is_ok() {
                skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogWritebackHints);
            }
        }

        // Each relocation's `append_raw` resolved only after its `write_at`, so
        // every relocated byte is in the page cache. One `F_FULLFSYNC` per
        // destination segment makes them power-durable before the source goes.
        for (_, dest_file) in &dest_files {
            if crate::failpoint::reclaim_hit(
                crate::failpoint::ReclaimFailpoint::DestinationSync,
                crate::failpoint::file_key(dest_file),
            ) {
                return Err(
                    std::io::Error::other("reclaim failpoint: destination sync refused").into(),
                );
            }
            dest_file.sync_durable().await?;
        }

        // Telemetry: amount of live data the compaction moved across to
        // new segments. Ticked once per successful run.
        skeg_telemetry::add_counter(skeg_telemetry::Counter::CompactionBytesTotal, moved_bytes);
        // Written and durable. Recorded here rather than after the unlink: if
        // the unlink fails, these bytes were still written, and a cost report
        // that omitted them would understate the work by a whole segment.
        tally.wrote(moved_bytes);

        // A hot copy's segment stays: its records are relocated and durable,
        // so a later pass finds nothing live in it and retires it once no
        // lease holds it. Decided with no await since the check: a Begin is
        // before the decision (and pins it) or after it (and leaves it out).
        if !self.inner.pins.lock().retire(seg_id, file.sync_failed()) {
            return Ok(CompactionWork {
                reclaimed_source: false,
                moved_records: moved,
            });
        }

        // Unlinked BEFORE it leaves the inventory. An unlink that fails for
        // any reason other than "already gone" leaves the segment exactly as
        // it was - on disk, in the inventory, and so tried again by a later
        // pass - whereas taking it out first would hide a file that is still
        // there from every pass after this one, which would then report
        // success over data nothing had removed. A reader that still finds
        // it in the inventory in between is fine: an open descriptor
        // outlives the unlink.
        //
        // An already-removed file is tolerated: `compact_segment` has two
        // callers on one store (the maintenance loop and `reclaim_all_dead`)
        // and they interleave at the awaits above, so both can relocate the
        // same segment's records - harmless, the recheck-CAS dedups - and
        // both reach here. The second unlink is `ENOENT`: work already done,
        // not a failure.
        //
        // A test makes this unlink fail, which is the failure the order
        // exists for.
        let unlinked = if crate::failpoint::reclaim_hit(
            crate::failpoint::ReclaimFailpoint::SourceUnlink,
            crate::failpoint::file_key(&file),
        ) {
            Err(std::io::Error::other("reclaim failpoint: unlink refused"))
        } else {
            std::fs::remove_file(segment_path(&self.inner.dir, seg_id))
        };
        match unlinked {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        // A snapshot written before this names the keys the source held, and
        // an unlink is only in the page cache until its directory is synced:
        // until both removals are durable, a power loss brings the erased
        // bytes back. A failure leaves the segment in the inventory, and the
        // next pass finds the name gone and makes the removal durable.
        let io = self.inner.snapshot_io.lock().await;
        let dir = self.inner.dir.clone();
        let removal_sync = crate::failpoint::reclaim_hit(
            crate::failpoint::ReclaimFailpoint::SourceRemovalSync,
            crate::failpoint::file_key(&file),
        );
        tokio::task::spawn_blocking(move || {
            snapshot::remove(&dir)?;
            if removal_sync {
                return Err(std::io::Error::other(
                    "reclaim failpoint: removal sync refused",
                ));
            }
            skeg_platform::sync_dir(&dir)
        })
        .await
        .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))??;
        self.inner
            .read_segments
            .borrow_mut()
            .retain(|s| s.id != seg_id);
        self.inner.pins.lock().retired(seg_id);
        self.inner
            .layout_revision
            .set(self.inner.layout_revision.get() + 1);
        self.inner.retired.set(self.inner.retired.get() + 1);
        drop(io);
        self.inner.retired_signal.notify_one();
        // The source is gone, so now the segment is finished and its dead
        // bytes are given back.
        tally.completed(source_bytes, moved_bytes);
        Ok(CompactionWork {
            reclaimed_source: true,
            moved_records: moved,
        })
    }

    /// Read the next window of the source, off this runtime.
    ///
    /// The credit is taken before the read is even queued, and travels with
    /// the buffer: a compaction abandoned while a window is in flight leaves
    /// the blocking task to finish, and the bytes it read are accounted for
    /// until that task drops them. `None` means the file has nothing more to
    /// give.
    async fn read_window(
        &self,
        file: &Arc<PlatformFile>,
        offset: u64,
        tally: &mut ReclaimTally,
        copies: bool,
    ) -> Result<Option<Window>> {
        // Room for the window, and for the copies that will be made out of it
        // when this is the relocation pass: those copies are at most the
        // window itself, and asking for them now is what keeps this from
        // asking again while it is already holding memory.
        let mut want = if copies {
            COMPACTION_WINDOW_BYTES * 2
        } else {
            COMPACTION_WINDOW_BYTES
        };
        let mut read_size = COMPACTION_WINDOW_BYTES;
        let mut oversized = false;
        loop {
            let credit = Arc::new(if oversized {
                crate::compaction_budget::take_oversized(want).await?
            } else {
                crate::compaction_budget::take(want).await?
            });
            let file = Arc::clone(file);
            let size = usize::try_from(read_size).unwrap_or(usize::MAX);
            let read = tokio::task::spawn_blocking(move || {
                let mut buf = vec![0u8; size];
                let read = file.pread_sync(offset, &mut buf);
                read.map(|n| {
                    buf.truncate(n);
                    let held = crate::segment::records_len(&buf);
                    Window {
                        bytes: buf,
                        held,
                        credit,
                        one_oversized_record: oversized,
                    }
                })
            })
            .await
            .map_err(|why| Error::Io(std::io::Error::other(why)))??;
            tally.read(read.held);
            if read.bytes.is_empty() {
                return Ok(None);
            }
            // A record wider than the window has to be read whole or not at
            // all: it is charged for what it is, and it travels alone.
            match crate::segment::record_size_at(&read.bytes) {
                Some(padded) if padded as u64 > read_size => {
                    // The record, and the one copy taken out of it: its key,
                    // which the index needs after the buffer has gone to the
                    // committer. Charged here, before either exists.
                    let key = crate::segment::key_size_at(&read.bytes).unwrap_or(0) as u64;
                    read_size = padded as u64;
                    want = read_size + key;
                    oversized = true;
                    continue;
                }
                _ => return Ok(Some(read)),
            }
        }
    }

    /// Relocate the records this window says have to move, and report what
    /// moved.
    ///
    /// Every relocation is driven to completion before this returns, on the
    /// error path too: a caller that walked away from work it had started
    /// would leave writes landing into a segment it is about to unlink.
    async fn relocate_batch(
        &self,
        seg_id: u16,
        window: &Window,
        movers: Vec<(u64, std::ops::Range<usize>)>,
        dest_files: &mut Vec<(u16, Arc<PlatformFile>)>,
    ) -> Result<(usize, u64)> {
        let outcomes: Vec<RelocOutcome> = stream::iter(movers)
            .map(|(offset, range)| async move {
                // The window already paid for this copy, and its credit goes
                // into the request: the bytes stop being anyone's when the
                // committer drops them, which is neither when this future ends
                // nor when its caller does. Asking the budget again here, while
                // the window is held, is what deadlocked four compactions.
                let key = crate::sections::timed(crate::sections::Section::Decode, || {
                    crate::record::decode_record_ref(&window.bytes[range.clone()]).map(|r| r.key)
                })?;
                let copy = crate::sections::timed(crate::sections::Section::Copy, || {
                    window.bytes[range].to_vec()
                });
                self.relocate_one(seg_id, offset, key, copy, Arc::clone(&window.credit))
                    .await
            })
            .buffer_unordered(RELOCATE_CONCURRENCY)
            .collect()
            .await;

        let mut moved = 0usize;
        let mut moved_bytes = 0u64;
        let mut failure = None;
        for outcome in outcomes {
            match outcome {
                Ok(Some((nseg, dest_file, npad, is_data))) => {
                    if !dest_files.iter().any(|&(id, _)| id == nseg) {
                        dest_files.push((nseg, dest_file));
                    }
                    moved_bytes += u64::from(npad);
                    if is_data {
                        moved += 1;
                    }
                }
                Ok(None) => {}
                Err(why) => failure = failure.or(Some(why)),
            }
        }
        match failure {
            Some(why) => Err(why),
            None => Ok((moved, moved_bytes)),
        }
    }

    /// Move one record into the active segment, as the bytes it already is.
    ///
    /// Returns what it wrote, or `None` when the record turned out not to
    /// need moving after all - a concurrent SET can overtake a data record
    /// between the window being read and this running.
    async fn relocate_one(
        &self,
        seg_id: u16,
        offset: u64,
        key: &[u8],
        encoded: Vec<u8>,
        credit: Arc<crate::compaction_budget::Credit>,
    ) -> Result<Option<(u16, Arc<PlatformFile>, u32, bool)>> {
        let kind = crate::sections::timed(crate::sections::Section::Decode, || {
            crate::record::decode_record_ref(&encoded).map(|r| r.kind)
        })?;
        if kind != RecordKind::Tombstone && !self.index_points_at(key, seg_id, offset) {
            return Ok(None);
        }
        let (nseg, noff, npad) = self
            .append_encoded(encoded, kind, Durability::Relaxed, Some(Box::new(credit)))
            .await?;
        // Captured immediately after the write that produced `nseg`, not
        // re-looked-up later by id - see the `RelocOutcome` doc comment for
        // why that distinction matters.
        let dest_file = self.segment_file(nseg).ok_or(Error::InvalidRecord {
            msg: "relocation target segment vanished mid-write",
        })?;
        if kind == RecordKind::Tombstone {
            // Its real padded size: a carried tombstone is a record written to
            // the destination, and a receipt that called it zero would
            // understate what the reclaim wrote.
            return Ok(Some((nseg, dest_file, npad, false)));
        }
        // Recheck-CAS: a concurrent SET may have moved the key during the
        // await above. Only adopt the relocated copy if nothing changed;
        // otherwise it is dead bytes in the active segment, reclaimed when
        // that segment is itself compacted.
        //
        // `repoint` rather than `set`: the index already holds these key
        // bytes, and a key can be megabytes - copying it to hand it back would
        // be memory nobody budgeted for, held for the length of one call.
        crate::sections::timed(crate::sections::Section::Index, || {
            if self.index_points_at(key, seg_id, offset) {
                let entry = IndexEntry {
                    fingerprint: fingerprint(key),
                    segment_id: nseg,
                    _pad: 0,
                    offset: noff,
                    size: npad,
                };
                if self.inner.index.borrow_mut().repoint(key, entry) {
                    self.inc_live(nseg, npad);
                }
            }
        });
        Ok(Some((nseg, dest_file, npad, true)))
    }

    fn index_points_at(&self, key: &[u8], seg_id: u16, offset: u64) -> bool {
        index_points_at(&self.inner.index.borrow(), key, seg_id, offset)
    }

    // ── Internals ─────────────────────────────────────────────────────────────

    /// Encode and append a record at `ts`, returning `(segment_id, offset, padded_size)`.
    #[allow(clippy::cast_possible_truncation)]
    async fn append_raw(
        &self,
        key: &[u8],
        value: &[u8],
        kind: RecordKind,
        ts: u64,
        durability: Durability,
    ) -> Result<(u16, u32, u32)> {
        let encoded = encode_record(key, value, kind, ts);
        debug_assert_eq!(
            encoded.len(),
            padded_record_size(key.len(), value.len()),
            "encoded size must match the padded estimate maybe_rotate checks against"
        );
        self.append_encoded(encoded, kind, durability, None).await
    }

    /// Append a record that is already encoded, carrying `held` with it.
    ///
    /// Relocation reads records that are already in their final form: the
    /// bytes on disk are what a re-encode would produce, ts and CRC included.
    /// Handing those bytes straight through is one copy instead of three, and
    /// `held` - whatever the caller must keep alive until those bytes are the
    /// committer's problem and then nobody's - travels with the request rather
    /// than with the caller, who may be gone.
    async fn append_encoded(
        &self,
        encoded: Vec<u8>,
        kind: RecordKind,
        durability: Durability,
        held: Option<Box<dyn Send>>,
    ) -> Result<(u16, u32, u32)> {
        if self.inner.read_only {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "store opened read-only",
            )));
        }
        let incoming = encoded.len() as u64;
        self.maybe_rotate(incoming).await?;
        let (committer, seg_id, reserved) = {
            // Reserve `incoming` bytes of the active segment's tracked size
            // *synchronously*, in the same `RefCell` borrow that reads the
            // committer - not after the write completes. `VLog` is `Rc`-backed
            // (single-threaded; see the struct def), so this borrow_mut is
            // atomic with respect to every other in-flight append: none of
            // them can observe a `maybe_rotate`-sized "does it fit" gap
            // against a size this call already reserved but hasn't finished
            // writing. Without this, two concurrent callers can each read the
            // same pre-reservation size, each pass their own `maybe_rotate`
            // check independently, and jointly write past `max_seg_size` -
            // silently outgrowing the segment's preallocated capacity (see
            // `PlatformFile::preallocate`'s documented invariant that a
            // size-fixed handle is never written past its fixed length).
            let a = self.inner.active.borrow();
            a.reserved
                .fetch_add(incoming, std::sync::atomic::Ordering::AcqRel);
            (a.committer.clone(), a.id, Arc::clone(&a.reserved))
        };
        // Handed to the committer, not held here: a cancelled caller takes its
        // own guards with it, and the request it already queued is written all
        // the same - so room released on cancellation was room the next append
        // was then admitted into, and the segment outgrew its cap. The same
        // reasoning is why `held` goes here and not into the caller's frame.
        let carried: Box<dyn Send> = Box::new((
            Reservation {
                counter: reserved,
                bytes: incoming,
            },
            held,
        ));
        let appended = committer
            .append_holding(encoded, durability, Some(carried))
            .await;
        let (offset, padded) = match appended {
            Ok(written) => written,
            Err(why) => {
                return Err(why.into());
            }
        };
        // Every append goes through here, so this is where a segment's
        // logical length is kept: one place, and a new caller cannot forget
        // it.
        self.inc_used(seg_id, padded, kind == RecordKind::Tombstone);
        Ok((seg_id, offset as u32, padded))
    }

    /// The refusal every mutator owes a store opened read-only.
    ///
    /// A read-only handle holds a SHARED lock: another process may be writing
    /// this store. Maintenance that rotates, compacts or reclaims does not
    /// merely fail late - it creates and unlinks files under that lock, which
    /// is why the check belongs before the first effect and not at the write.
    fn refuse_if_read_only(&self) -> Result<()> {
        if self.inner.read_only {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "store opened read-only",
            )));
        }
        Ok(())
    }

    fn next_ts(&self) -> u64 {
        let t = self.inner.clock.get();
        self.inner.clock.set(t + 1);
        t
    }

    /// Look up the currently-open file handle for `seg_id`, if the segment
    /// is still present in `read_segments`.
    fn segment_file(&self, seg_id: u16) -> Option<Arc<PlatformFile>> {
        let segs = self.inner.read_segments.borrow();
        segment_at(&segs, seg_id).map(|s| s.file.clone())
    }

    /// Record `bytes` appended to `seg_id`, and whether they are a
    /// tombstone's. Called wherever a record is appended, beside
    /// [`inc_live`](Self::inc_live) - which counts only the ones the index
    /// points at.
    fn inc_used(&self, seg_id: u16, bytes: u32, tombstone: bool) {
        let segs = self.inner.read_segments.borrow();
        if let Some(s) = segment_at(&segs, seg_id) {
            s.used.set(s.used.get().saturating_add(u64::from(bytes)));
            if tombstone {
                s.tombs.set(s.tombs.get().saturating_add(u64::from(bytes)));
            }
        }
    }

    fn inc_live(&self, seg_id: u16, bytes: u32) {
        let segs = self.inner.read_segments.borrow();
        if let Some(s) = segment_at(&segs, seg_id) {
            s.live.set(s.live.get() + u64::from(bytes));
        }
    }

    fn dec_live(&self, seg_id: u16, bytes: u32) {
        let segs = self.inner.read_segments.borrow();
        if let Some(s) = segment_at(&segs, seg_id) {
            s.live.set(s.live.get().saturating_sub(u64::from(bytes)));
        }
    }

    // `bump_active_size` (post-await size update) removed: `active.size` is
    // now reserved synchronously in `append_raw` / `set_many`, before the
    // `.await` on the committer, closing a race where two concurrent
    // callers could both pass `maybe_rotate`'s "does it fit" check against
    // the same stale size and jointly write past `max_seg_size`.

    /// Rotate to a fresh segment if the next record would overflow the active
    /// one. Awaits when the new committer is `DeviceGlobal`-backed (the
    /// `SharedCommitter` attach round-trips through its bg task); the
    /// `PerFile` path resolves synchronously.
    async fn maybe_rotate(&self, incoming: u64) -> Result<()> {
        let needs = {
            let a = self.inner.active.borrow();
            occupied_bytes(&a.reserved, || a.committer.frontier()) + incoming
                > self.inner.max_seg_size
        };
        if !needs {
            return Ok(());
        }

        // Serialise the rotation itself. Without this, two concurrent appends
        // both see the segment full and both create `old_id + 1` (EEXIST on the
        // loser). Re-check the fill under the lock: if a peer rotated while we
        // waited, the active is fresh and our record now fits, so there is
        // nothing to do.
        let rotating = Arc::clone(&self.inner.rotate_lock).lock_owned().await;
        let needs = {
            let a = self.inner.active.borrow();
            occupied_bytes(&a.reserved, || a.committer.frontier()) + incoming
                > self.inner.max_seg_size
        };
        if !needs {
            return Ok(());
        }
        // Past MAX_SEALING sealed committers awaiting a barrier, the oldest is
        // made durable here, and a rotation whose oldest cannot be is refused
        // before anything is created.
        let oldest = {
            let sealing = self.inner.sealing.borrow();
            if sealing.len() >= MAX_SEALING {
                sealing.front().cloned()
            } else {
                None
            }
        };
        if let Some(committer) = oldest {
            committer.flush().await?;
            self.inner
                .sealing
                .borrow_mut()
                .retain(|c| !c.same(&committer));
        }

        let old_id = self.inner.active.borrow().id;
        let new_id = old_id.checked_add(1).ok_or(Error::InvalidRecord {
            msg: "segment id overflow",
        })?;
        // The new segment's structures, asked for before any is made, each
        // credit for its keeper: the list's growth when it is full, at the
        // capacity reserved below, past the capacity the hold found; the
        // segment's share, for the preparation and then the segment; the
        // committer's, and its room in a shared committer's table.
        let slots = {
            let segs = self.inner.read_segments.borrow();
            if segs.len() < segs.capacity() {
                0
            } else {
                (segs.capacity() * 2).max(4) - segs.capacity()
            }
        };
        // In a block: the guard ends before the first await.
        let (list, committer_credit, room, job) = {
            let mut growth = self.inner.growth.borrow_mut();
            let (list, segment, committer_credit, room) = match growth.as_mut() {
                Some(hold) => {
                    let list = if slots == 0 {
                        None
                    } else {
                        let base = self.inner.list_growth.borrow().0;
                        let grown = self.inner.read_segments.borrow().capacity() + slots - base;
                        Some(hold(
                            (grown * std::mem::size_of::<ReadSegment>()) as u64,
                            Keeper::Store,
                        )?)
                    };
                    let segment = hold(SEGMENT_STORE, Keeper::Store)?;
                    let committer = hold(SEGMENT_COMMITTER, Keeper::Store)?;
                    let room = match GroupCommitter::table_room() {
                        0 => None,
                        room => Some(hold(room, Keeper::Store)?),
                    };
                    (list, Some(segment), Some(committer), room)
                }
                None => (None, None, None, None),
            };
            let path = segment_path(&self.inner.dir, new_id);
            let dir = self.inner.dir.clone();
            let cap = self.inner.max_seg_size;
            // Creating the file, preallocating it and fsyncing the directory are
            // three blocking calls - about ten milliseconds together on an APFS
            // volume - so they do not run on the thread that answers requests:
            // every request behind them would wait for all three.
            //
            // The lock travels INTO the blocking work and comes back out with it.
            // A caller cancelled mid-rotation leaves the preparation running, and
            // that preparation still holds the lock until it is done: without
            // that, the next rotation would choose the same id and adopt a file
            // another thread was still preallocating.
            // The directory's own lock goes with it. The rotation mutex only
            // serialises rotations of THIS store; a store that is dropped while a
            // preparation runs would otherwise let another process open the
            // directory and rotate into the same id.
            // The segment's credit travels with them, and comes back after the
            // path and before the result: the preparation runs on it whatever
            // becomes of the caller, and only a published segment keeps it.
            let store_lock = Arc::clone(&self.inner._lock);
            let job = move || {
                let prepared = prepare_segment(&path, &dir, cap);
                drop((path, dir));
                (prepared.map(|file| (file, rotating, store_lock)), segment)
            };
            // The cells of the preparation's task and the committer's, which
            // the runtime keeps: last, so a refusal leaves nothing made.
            if let Some(hold) = growth.as_mut() {
                hold(
                    task_cell(&job) + GroupCommitter::task_cell(),
                    Keeper::Runtime,
                )?;
            }
            (list, committer_credit, room, job)
        };
        if slots > 0 {
            self.inner.read_segments.borrow_mut().reserve_exact(slots);
            // The old credit goes once the new one covers the grown list.
            if let Some(list) = list {
                self.inner.list_growth.borrow_mut().1 = Some(list);
            }
        }
        let (prepared, segment) = tokio::task::spawn_blocking(job)
            .await
            .map_err(|why| Error::Io(std::io::Error::other(why)))?;
        // A preparation that failed publishes nothing: the active segment is
        // the one it was, and the next append tries again.
        let (pf, _rotating, _store_lock) = prepared?;
        let pf = Arc::new(pf);
        skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogPreallocations);
        let committer = GroupCommitter::start_held(pf.clone(), 0, committer_credit, room).await;
        self.inner.read_segments.borrow_mut().push(ReadSegment {
            id: new_id,
            file: pf,
            live: Cell::new(0),
            used: Cell::new(0),
            tombs: Cell::new(0),
            // Empty, and everything appended to it from here on is counted as
            // it is written.
            verified: Cell::new(true),
            _credit: segment,
        });
        // VlogSegmentsLive + VlogTotalBytes are refreshed from the
        // server's STATS handler, which has cheap access to both via
        // `segment_count()` and `disk_bytes_total()`; no per-rotation
        // gauge writes here.
        // The sealed segment can still owe a sync for bytes a Relaxed batch
        // left behind: its committer stays where the store's barriers reach it.
        let sealed = std::mem::replace(
            &mut *self.inner.active.borrow_mut(),
            ActiveState {
                id: new_id,
                reserved: Arc::new(AtomicU64::new(0)),
                committer,
            },
        );
        self.inner.sealing.borrow_mut().push_back(sealed.committer);
        self.inner
            .layout_revision
            .set(self.inner.layout_revision.get() + 1);
        Ok(())
    }
}

/// Make segment `path` in `dir`, `cap` bytes long and durable in the
/// directory, on a blocking thread: a rotation's preparation.
fn prepare_segment(path: &Path, dir: &Path, cap: u64) -> std::io::Result<PlatformFile> {
    crate::failpoint::wait_at_rotation_prep();
    let file = match PlatformFile::create(path) {
        Ok(file) => file,
        // A rotation cancelled between creating this file and
        // publishing it leaves the file behind: the id was chosen
        // under this same lock, so the only writer that could have
        // made it is that abandoned rotation. Adopt it - but only if
        // it holds no record, because anything else means this id is a
        // segment that was never retired, and reusing it would
        // overwrite data.
        Err(why) if why.kind() == std::io::ErrorKind::AlreadyExists => {
            let existing = PlatformFile::open(path)?;
            let used = scan_file(&existing, |_, _| {})?;
            if used != 0 {
                return Err(std::io::Error::other(
                    "rotation target already holds records",
                ));
            }
            existing
        }
        Err(why) => return Err(why),
    };
    // Fix the new segment's length at the rotation cap up front: later
    // appends into it never change its length, so the Power tier can
    // downgrade to fdatasync on Linux (see `PlatformFile::preallocate`).
    // The old segment is deliberately left untouched (not truncated to
    // its true used length) - shrinking it here would race a write
    // that is still in flight through its own committer; the wasted
    // tail is reclaimed whenever that segment is later compacted away.
    file.preallocate_sync(cap)?;
    // Keyed 0: a test arms this before the file it would name exists.
    if crate::failpoint::reclaim_hit(crate::failpoint::ReclaimFailpoint::RotationSync, 0) {
        return Err(std::io::Error::other("rotation failpoint: sync refused"));
    }
    // Persist the new segment's directory entry before any
    // Power-durable write lands in it. fsync of the file alone does
    // not commit the dirent on ext4/APFS, so without this a
    // just-rotated segment (and the acked record it holds) could
    // vanish on power loss.
    skeg_platform::sync_dir(dir)?;
    Ok(file)
}

/// [`VLog::snapshot_lag`]'s answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotLag {
    /// What a snapshot taken now would describe. Equal between two looks
    /// when nothing was written, deleted, retired or made in between.
    pub state: (u64, u64),
    /// Writes and deletes since the snapshot on disk, one each.
    pub changes: u64,
}

/// What the last snapshot to succeed says about the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Saved {
    /// The index and layout revisions it describes.
    covers: (u64, u64),
    /// The position it covers, for stamping whatever is derived from it.
    stamp: (u64, u64),
}

/// A [`VLog`] scoped to one tenant for per-tenant cache accounting.
///
/// Created by [`VLog::tenant`]. Zero-cost: a borrow of the `VLog` plus the
/// tenant id. Operations delegate to the same private core the bare `VLog`
/// methods use, so there is one implementation, not a parallel API. This is the
/// extension point for per-tenant quota, eviction fairness, and snapshots.
#[derive(Clone, Copy)]
pub struct TenantView<'a> {
    vlog: &'a VLog,
    tenant: u128,
    /// Disk-quota limit applied on `set`. `None` skips enforcement.
    disk_limit: Option<u64>,
}

impl TenantView<'_> {
    /// Apply a disk-quota limit on this view's `set`. An over-limit set is
    /// rejected with [`Error::DiskQuota`] before anything is written.
    #[must_use]
    pub fn with_disk_limit(mut self, limit: Option<u64>) -> Self {
        self.disk_limit = limit;
        self
    }

    /// GET a key, charging any read-path cache insert to this tenant.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn get(&self, key: &[u8]) -> Result<Option<Bytes>> {
        self.vlog.get_scoped(key, self.tenant).await
    }

    /// SET key = value, charging the write-through cache entry to this tenant.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn set(&self, key: &[u8], value: &[u8], durability: Durability) -> Result<()> {
        self.vlog
            .set_scoped(key, value, durability, self.tenant, self.disk_limit)
            .await
    }

    /// APPEND to a key, charged and quota-checked against this view's tenant.
    /// Returns the new value length. See [`VLog::append`].
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure or if the disk quota would be exceeded.
    pub async fn append(&self, key: &[u8], value: &[u8], durability: Durability) -> Result<u64> {
        self.vlog
            .append_scoped(key, value, durability, self.tenant, self.disk_limit)
            .await
    }

    /// [`VLog::incr_by`], charged and quota-checked against this view's tenant.
    ///
    /// # Errors
    ///
    /// IO failure, or the disk quota.
    pub async fn incr_by(
        &self,
        key: &[u8],
        delta: i64,
        durability: Durability,
    ) -> Result<std::result::Result<i64, crate::counter::Refused>> {
        self.vlog
            .incr_scoped(key, delta, durability, self.tenant, self.disk_limit)
            .await
    }

    /// DEL a key. Returns `true` if it existed. Cache release is self-attributed
    /// from the evicted entry, so this needs no tenant argument.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure.
    pub async fn del(&self, key: &[u8], durability: Durability) -> Result<bool> {
        self.vlog.del(key, durability).await
    }

    /// The padded on-disk record size for `key`, from the index alone. See
    /// [`VLog::record_size`]; the tenant plays no part in it, and it is here
    /// so a caller working through a scoped view does not have to reach
    /// around it.
    #[must_use]
    pub fn record_size(&self, key: &[u8]) -> Option<u32> {
        self.vlog.record_size(key)
    }

    /// GET a key, refusing a record larger than `max_record_bytes` instead of
    /// reading it, and charging any cache insert to this tenant. See
    /// [`VLog::get_bounded`].
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn get_bounded(&self, key: &[u8], max_record_bytes: u32) -> Result<BoundedGet> {
        self.vlog
            .get_scoped_bounded(key, self.tenant, max_record_bytes, None)
            .await
    }

    /// [`VLog::get_cached`]: the value if the hot-key cache holds it, without
    /// reading or allocating anything.
    #[must_use]
    pub fn get_cached(&self, key: &[u8]) -> Option<Bytes> {
        self.vlog.get_cached(key)
    }

    /// [`get_bounded`](Self::get_bounded) carrying something until the read
    /// itself is over.
    ///
    /// Dropping this future does not drop the queued read, which allocates
    /// its buffer regardless; whatever accounts for that buffer belongs to
    /// the read and not to the waiting, so it travels with it. A cache hit
    /// reads nothing and drops it at once.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn get_bounded_holding(
        &self,
        key: &[u8],
        max_record_bytes: u32,
        hold: Box<dyn Send>,
    ) -> Result<BoundedGet> {
        self.vlog
            .get_scoped_bounded(key, self.tenant, max_record_bytes, Some(hold))
            .await
    }

    /// MGET keys, charging read-path cache inserts to this tenant.
    ///
    /// # Errors
    ///
    /// Returns an error on IO failure, CRC mismatch, or corrupt record.
    pub async fn mget(&self, keys: &[&[u8]]) -> Result<Vec<Option<Bytes>>> {
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            out.push(self.vlog.get_scoped(k, self.tenant).await?);
        }
        Ok(out)
    }
}

/// RAII telemetry guard for [`VLog::compact_segment`]. Increments the
/// `CompactionInProgress` + `VlogSegmentsCompacting` gauges on
/// construction and decrements both on drop, so every return path
/// (early return, `?`, normal end) leaves the gauges balanced.
struct InFlightCompaction;

impl InFlightCompaction {
    fn start() -> Self {
        skeg_telemetry::incr_gauge(skeg_telemetry::Gauge::CompactionInProgress);
        skeg_telemetry::incr_gauge(skeg_telemetry::Gauge::VlogSegmentsCompacting);
        Self
    }
}

impl Drop for InFlightCompaction {
    fn drop(&mut self) {
        skeg_telemetry::decr_gauge(skeg_telemetry::Gauge::CompactionInProgress);
        skeg_telemetry::decr_gauge(skeg_telemetry::Gauge::VlogSegmentsCompacting);
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "vlog_open_bound_tests.rs"]
mod open_bound_tests;

#[cfg(test)]
#[path = "vlog_snapshot_lag_tests.rs"]
mod snapshot_lag_tests;

#[cfg(test)]
#[path = "vlog_read_tests.rs"]
mod read_tests;

#[cfg(test)]
#[path = "vlog_partition_tests.rs"]
mod partition_tests;

#[cfg(test)]
#[path = "vlog_backup_tests.rs"]
mod backup_tests;
#[cfg(test)]
#[path = "vlog_bounded_recovery_tests.rs"]
mod bounded_recovery_tests;
#[cfg(test)]
#[path = "vlog_counter_tests.rs"]
mod counter_tests;
#[cfg(test)]
#[path = "vlog_crash_tests.rs"]
mod crash_tests;
#[cfg(all(test, target_os = "macos"))]
#[path = "vlog_full_disk_tests.rs"]
mod full_disk_tests;
#[cfg(test)]
#[path = "vlog_lock_handoff_tests.rs"]
mod lock_handoff_tests;
#[cfg(test)]
#[path = "vlog_race_tests.rs"]
mod race_tests;
#[cfg(test)]
#[path = "vlog_reclaim_damage_tests.rs"]
mod reclaim_damage_tests;
#[cfg(test)]
#[path = "vlog_restore_cases.rs"]
mod restore_cases;
#[cfg(test)]
#[path = "vlog_tombstone_sweep_tests.rs"]
mod tombstone_sweep_tests;

#[cfg(test)]
mod tests {
    /// The snapshot must record how far into the ACTIVE segment it reaches.
    ///
    /// `hwm` alone is a segment id, and recovery skipped only segments with a
    /// LOWER id. With a single segment there is no lower id, so the whole active
    /// segment was rescanned however recent the snapshot was. Measured on Model
    /// Graveyard: a 512 MB segment, a 3.2 MB snapshot, and ~31 s of open spent
    /// decoding records regardless.
    /// Read-only replicas coexist over one directory; the writer excludes
    /// them and they exclude the writer; a replica cannot write.
    #[tokio::test]
    async fn read_only_opens_coexist_and_refuse_writes() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(b"alpha", b"1", Durability::Kernel).await.unwrap();
        }
        let r1 = VLog::open_read_only(dir.path()).await.unwrap();
        let r2 = VLog::open_read_only(dir.path()).await.unwrap();
        assert_eq!(r1.get(b"alpha").await.unwrap().as_deref(), Some(&b"1"[..]));
        assert_eq!(r2.get(b"alpha").await.unwrap().as_deref(), Some(&b"1"[..]));
        assert!(
            r1.set(b"beta", b"2", Durability::Kernel).await.is_err(),
            "a read-only store accepted a write"
        );
        assert!(
            r1.write_snapshot().await.is_err(),
            "a read-only store wrote a snapshot"
        );
        assert!(
            VLog::open(dir.path()).await.is_err(),
            "the writer opened while readers hold the shared lock"
        );
        drop((r1, r2));
        VLog::open(dir.path())
            .await
            .expect("writer reopens after readers close");
    }

    /// A serve replica must open data files with read permission only. This is
    /// stronger than refusing `SET`: an operator can mount the completed store
    /// read-only and the open path itself must still work.
    #[cfg(unix)]
    #[tokio::test]
    async fn read_only_open_needs_no_write_access_to_existing_store_files() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(b"alpha", b"1", Durability::Kernel).await.unwrap();
        }
        let paths = [
            crate::segment::segment_path(dir.path(), 0),
            dir.path().join(skeg_platform::LOCK_FILE),
        ];
        let saved: Vec<_> = paths
            .iter()
            .map(|path| std::fs::metadata(path).unwrap().permissions())
            .collect();
        for path in &paths {
            std::fs::set_permissions(path, PermissionsExt::from_mode(0o400)).unwrap();
        }

        let reader = VLog::open_read_only(dir.path())
            .await
            .expect("a read-only open must not require writable segment files");
        assert_eq!(
            reader.get(b"alpha").await.unwrap().as_deref(),
            Some(&b"1"[..])
        );
        drop(reader);

        for (path, permissions) in paths.iter().zip(saved) {
            std::fs::set_permissions(path, permissions).unwrap();
        }
    }

    #[tokio::test]
    async fn snapshot_records_the_active_segment_offset() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0..300u32 {
            v.set(format!("k{i}").as_bytes(), b"v", Durability::Kernel)
                .await
                .unwrap();
        }
        v.write_snapshot().await.unwrap();
        let snap = crate::snapshot::read(dir.path()).expect("snapshot written");
        assert!(
            snap.hwm_offset > 0,
            "a snapshot over a non-empty active segment must record its offset"
        );
    }

    /// Resuming mid-segment must not lose anything: keys from before the
    /// snapshot come from its entries, keys after it from the replayed tail.
    #[tokio::test]
    async fn recovery_from_the_offset_keeps_every_key() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            for i in 0..300u32 {
                v.set(format!("k{i}").as_bytes(), b"v1", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.write_snapshot().await.unwrap();
            // after the snapshot: new keys AND an overwrite, which must win
            for i in 300..400u32 {
                v.set(format!("k{i}").as_bytes(), b"v1", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.set(b"k7", b"v2", Durability::Kernel).await.unwrap();
            v.flush().await.unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0..400u32 {
            assert!(
                v.get(format!("k{i}").as_bytes()).await.unwrap().is_some(),
                "k{i} lost across recovery"
            );
        }
        assert_eq!(
            v.get(b"k7").await.unwrap().as_deref(),
            Some(b"v2".as_slice()),
            "an overwrite after the snapshot must win over the snapshot entry"
        );
    }

    #[tokio::test]
    async fn snapshot_tail_does_not_lose_a_set_followed_by_an_older_relocated_tombstone() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
            v.set(b"subject", b"old", Durability::Kernel).await.unwrap();
            assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
            v.flush().await.unwrap();
            let tombstones = tombstones_for(&v, b"subject");
            assert_eq!(tombstones.len(), 1, "the fixture needs one old tombstone");
            let old_tombstone_ts = tombstones[0];

            v.write_snapshot().await.unwrap();
            assert_eq!(v.get(b"subject").await.unwrap(), None);

            v.set(b"subject", b"new-value", Durability::Kernel)
                .await
                .unwrap();
            v.append_raw(
                b"subject",
                b"",
                RecordKind::Tombstone,
                old_tombstone_ts,
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.flush().await.unwrap();
            assert_eq!(
                v.get(b"subject").await.unwrap().as_deref(),
                Some(b"new-value".as_slice()),
                "relocating an old tombstone does not change the live index"
            );
        }

        let recovered = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        assert!(
            recovered.recovered_from().is_some(),
            "the fixture must exercise snapshot-tail recovery"
        );
        assert_eq!(
            recovered.get(b"subject").await.unwrap().as_deref(),
            Some(b"new-value".as_slice()),
            "timestamp order must beat physical relocation order in the snapshot tail"
        );
    }

    #[tokio::test]
    async fn snapshot_tail_does_not_let_an_old_relocation_override_a_snapshotted_set() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
            v.set(b"subject", b"old", Durability::Kernel).await.unwrap();
            assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
            v.flush().await.unwrap();
            let tombstones = tombstones_for(&v, b"subject");
            assert_eq!(tombstones.len(), 1, "the fixture needs one old tombstone");
            let old_tombstone_ts = tombstones[0];

            v.set(b"subject", b"new-value", Durability::Kernel)
                .await
                .unwrap();
            v.write_snapshot().await.unwrap();
            assert_eq!(
                v.get(b"subject").await.unwrap().as_deref(),
                Some(b"new-value".as_slice()),
                "the snapshot must contain the replacement value"
            );

            v.append_raw(
                b"subject",
                b"",
                RecordKind::Tombstone,
                old_tombstone_ts,
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.flush().await.unwrap();
            assert_eq!(
                v.get(b"subject").await.unwrap().as_deref(),
                Some(b"new-value".as_slice()),
                "finishing an old relocation does not change the live index"
            );
        }

        let recovered = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        assert!(
            recovered.recovered_from().is_some(),
            "the fixture must exercise snapshot-tail recovery"
        );
        assert_eq!(
            recovered.get(b"subject").await.unwrap().as_deref(),
            Some(b"new-value".as_slice()),
            "an older tail relocation must not override a value already in the snapshot"
        );
    }

    #[tokio::test]
    async fn snapshot_tail_does_not_resurrect_a_deleted_snapshotted_key() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
            v.set(b"subject", b"old-value", Durability::Kernel)
                .await
                .unwrap();
            v.flush().await.unwrap();
            let scalars = timestamps_for(&v, b"subject", RecordKind::Scalar);
            assert_eq!(scalars.len(), 1, "the fixture needs one old value");
            let old_value_ts = scalars[0];

            assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
            v.write_snapshot().await.unwrap();
            assert_eq!(v.get(b"subject").await.unwrap(), None);

            v.append_raw(
                b"subject",
                b"old-value",
                RecordKind::Scalar,
                old_value_ts,
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.flush().await.unwrap();
            assert_eq!(
                v.get(b"subject").await.unwrap(),
                None,
                "finishing an old relocation does not change the live index"
            );
        }

        let recovered = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        assert!(
            recovered.recovered_from().is_some(),
            "the fixture must exercise snapshot-tail recovery"
        );
        assert_eq!(
            recovered.get(b"subject").await.unwrap(),
            None,
            "an older tail relocation must not resurrect a key deleted in the snapshot"
        );
    }

    #[tokio::test]
    async fn snapshot_tail_is_applied_by_timestamp_when_the_positions_disagree() {
        // Two writes take their timestamps in one critical section and reserve
        // their bytes in another, with an await between, so the record with the
        // higher timestamp can sit at the lower offset. Replaying the tail by
        // position would then let the older write win.
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
            v.set(b"subject", b"before", Durability::Kernel)
                .await
                .unwrap();
            v.write_snapshot().await.unwrap();

            // Both after the snapshot, so both are the tail's own business;
            // the higher timestamp is written first, at the lower offset.
            let base = v.inner.clock.get();
            v.append_raw(
                b"subject",
                b"winner",
                RecordKind::Scalar,
                base + 5,
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.append_raw(
                b"subject",
                b"loser",
                RecordKind::Scalar,
                base + 1,
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.flush().await.unwrap();
        }

        let recovered = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        assert!(
            recovered.recovered_from().is_some(),
            "the fixture must exercise snapshot-tail recovery"
        );
        assert_eq!(
            recovered.get(b"subject").await.unwrap().as_deref(),
            Some(b"winner".as_slice()),
            "the tail is applied by timestamp, not by the order the bytes landed in"
        );
    }

    #[test]
    fn the_tail_summary_ceiling_counts_entries_and_not_only_key_bytes() {
        // One huge key is the obvious way over the ceiling; a few million tiny
        // ones are the quiet way, and a limit expressed in key bytes alone
        // would not see them. Both copies of the key are charged, because both
        // structures hold one.
        assert_eq!(
            tail_summary_cost(0),
            TAIL_SUMMARY_OVERHEAD,
            "an empty key still costs an entry"
        );
        assert_eq!(
            tail_summary_cost(10) - tail_summary_cost(0),
            20,
            "a key's bytes are held twice, so they are charged twice"
        );
        let tiny_keys_that_fit = MAX_TRACKED_TAIL_BYTES / tail_summary_cost(8);
        assert!(
            tiny_keys_that_fit < 500_000,
            "eight-byte keys must run out of ceiling within a bounded count, \
             got {tiny_keys_that_fit}"
        );
    }

    /// A store whose snapshot tail cannot be summarised, built small enough to
    /// be a unit test: one key far larger than the tracking ceiling crosses it
    /// on its own, so the fixture costs one allocation and not half a million
    /// records.
    /// A store built by `write`, flushed, dropped and reopened.
    ///
    /// The flush is what makes the fixture's bytes durable, so the writes
    /// themselves are free to be `Relaxed`: the file this reopens is the same
    /// either way, and a sync per record costs minutes on fixtures this size.
    async fn store_that_falls_back(dir: &std::path::Path, write: impl AsyncFnOnce(&VLog)) -> VLog {
        let max_segment = (MAX_TRACKED_TAIL_BYTES as u64) + (64 << 20);
        {
            let v = VLog::open_with_max_segment(dir, max_segment).await.unwrap();
            write(&v).await;
            v.flush().await.unwrap();
        }
        VLog::open_with_max_segment(dir, max_segment).await.unwrap()
    }

    /// Push the tail past the ceiling with one key nothing else reads.
    async fn make_the_tail_untrackable(v: &VLog) {
        let untrackable = vec![b'x'; MAX_TRACKED_TAIL_BYTES + 1];
        v.set(&untrackable, b"1", Durability::Kernel).await.unwrap();
    }

    #[tokio::test]
    async fn the_snapshot_path_and_the_fallback_recover_the_same_state() {
        // The fallback is a second implementation of the same decision. Two
        // stores written identically - one whose tail can be summarised, one
        // whose tail cannot - must answer the same for every key, or the
        // cheaper path is not the same recovery.
        let write = async |v: &VLog| {
            for i in 0..64u64 {
                let key = format!("k{i}");
                v.set(key.as_bytes(), b"first", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.write_snapshot().await.unwrap();
            for i in 0..64u64 {
                let key = format!("k{i}");
                if i % 3 == 0 {
                    v.set(key.as_bytes(), b"second", Durability::Kernel)
                        .await
                        .unwrap();
                } else if i % 7 == 0 {
                    v.del(key.as_bytes(), Durability::Kernel).await.unwrap();
                }
            }
        };

        let summarised = TempDir::new().unwrap();
        let summarised = store_that_falls_back(summarised.path(), write).await;
        assert!(
            summarised.recovered_from().is_some(),
            "control: this tail is summarisable"
        );

        let fell_back_dir = TempDir::new().unwrap();
        let fell_back = store_that_falls_back(fell_back_dir.path(), async |v: &VLog| {
            write(v).await;
            make_the_tail_untrackable(v).await;
        })
        .await;
        assert!(
            fell_back.recovered_from().is_none(),
            "the fixture must take the fallback"
        );

        for i in 0..64u64 {
            let key = format!("k{i}");
            let want: Option<&[u8]> = if i % 3 == 0 {
                Some(b"second")
            } else if i % 7 == 0 {
                None
            } else {
                Some(b"first")
            };
            assert_eq!(
                summarised.get(key.as_bytes()).await.unwrap().as_deref(),
                want,
                "snapshot path, key {i}"
            );
            assert_eq!(
                fell_back.get(key.as_bytes()).await.unwrap().as_deref(),
                want,
                "fallback, key {i}"
            );
        }
    }

    #[tokio::test]
    async fn the_fallback_holds_keys_not_records() {
        // What recovery keeps has to follow the DISTINCT keys, not the history.
        // Measured differentially, and at the PEAK of each window rather than
        // at its end: two stores with the same four keys, one rewritten three
        // times and one thirty thousand times. Everything fixed - the log's own
        // structures, and the giant key this fixture uses to force the fallback
        // - appears in both windows and cancels; what is left is the history,
        // whether it is still held at the end or only during the scan.
        let recovery_bytes = async |rounds: u64| -> usize {
            let dir = TempDir::new().unwrap();
            let max_segment = (MAX_TRACKED_TAIL_BYTES as u64) + (64 << 20);
            {
                let v = VLog::open_with_max_segment(dir.path(), max_segment)
                    .await
                    .unwrap();
                v.set(b"a", b"0", Durability::Kernel).await.unwrap();
                v.write_snapshot().await.unwrap();
                for round in 0..rounds {
                    for key in [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()] {
                        v.set(key, round.to_le_bytes().as_slice(), Durability::Relaxed)
                            .await
                            .unwrap();
                    }
                }
                make_the_tail_untrackable(&v).await;
                v.flush().await.unwrap();
            }
            // The PEAK inside the window, not what is left after it: a scan
            // that built a list of every record and dropped it before
            // returning would leave the same residue as one that built
            // nothing.
            let before = crate::counting_allocator::live_bytes();
            crate::counting_allocator::reset_peak();
            let v = VLog::open_with_max_segment(dir.path(), max_segment)
                .await
                .unwrap();
            let owned = crate::counting_allocator::peak_bytes() - before;
            assert!(v.recovered_from().is_none(), "the fixture must fall back");
            assert_eq!(v.len(), 4, "three rewritten keys plus the untrackable one");
            for key in [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()] {
                assert_eq!(
                    v.get(key).await.unwrap().as_deref(),
                    Some((rounds - 1).to_le_bytes().as_slice()),
                    "the last round must win"
                );
            }
            usize::try_from(owned).unwrap_or(usize::MAX)
        };

        let short = recovery_bytes(3).await;
        let long = recovery_bytes(10_000).await;
        let extra = long.saturating_sub(short);
        println!("fallback peak: short={short} long={long} extra={extra}");
        // Measured at 0 on this fixture: the two peaks are the same number.
        // The ceiling is what a per-record structure would cost - 30,000
        // descriptors of a timestamp and a position are 720 KiB - so it is set
        // an order of magnitude below that and still far above the noise.
        assert!(
            extra < (64 << 10),
            "recovering 30,000 records over four keys peaked {extra} bytes above \
             recovering nine over the same four: that scales with the history \
             ({short} against {long})"
        );
    }

    #[test]
    fn the_metadata_cache_spreads_aligned_positions_across_its_cells() {
        // Real positions are not arbitrary numbers: every offset is a multiple
        // of 128 and the segment id sits in the high bits. Taken modulo, those
        // positions reached one cell in 128 and every segment landed on the
        // same ones. This is that shape, and what it must now do with it.
        let slots = 1 << 12;
        let mut cache = RecordMetaCache::with_ceiling(slots);
        cache.grow_for(slots as u64);
        let positions: Vec<u64> = (0..4u16)
            .flat_map(|segment| (0..1024u32).map(move |i| record_position(segment, i * 128)))
            .collect();
        let used: std::collections::HashSet<usize> =
            positions.iter().map(|p| cache.slot_of(*p)).collect();
        assert!(
            used.len() > slots / 2,
            "4,096 aligned positions over four segments reached only {} of \
             {slots} cells",
            used.len()
        );

        // And the cell is still only a hint: what answers is the full position.
        cache.remember(positions[0], 7, RecordKind::Scalar);
        assert_eq!(cache.get(positions[0]), Some((7, RecordKind::Scalar)));
        let colliding = positions
            .iter()
            .find(|p| **p != positions[0] && cache.slot_of(**p) == cache.slot_of(positions[0]));
        if let Some(other) = colliding {
            assert_eq!(
                cache.get(*other),
                None,
                "a position sharing a cell must be a miss, never an identity"
            );
        }
    }

    /// Recovery re-reads a record to compare its timestamp, and the compare
    /// needs eight bytes and a kind - not another copy of the value.
    ///
    /// Measured on the re-read itself: in a whole recovery the metadata cache
    /// answers most comparisons, so the copy would hide behind the cache and
    /// behind the scan's own buffers.
    /// A compaction holds a window, not a segment.
    ///
    /// Reading every record of the source into a list before writing any of
    /// them would make the memory it needs follow the bytes it is about to
    /// throw away: sixteen dead values of 256 KiB would cost five megabytes
    /// to discard. What it has to hold is the live data currently in flight.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn a_compaction_holds_a_window_and_not_the_segment() {
        let dir = TempDir::new().unwrap();
        let value = vec![3u8; 256 << 10];
        // A sealed source four times the window: 96 values of 256 KiB rotate
        // at 16 MiB, so the segment compacted here is 16 MiB of dead bytes.
        let v = VLog::open_with_max_segment(dir.path(), 16 << 20)
            .await
            .unwrap();
        for i in 0..96u32 {
            v.set(format!("k{i}").as_bytes(), &value, Durability::Relaxed)
                .await
                .unwrap();
        }
        // Half of them overwritten: the segment compacted here holds 8 MiB
        // of dead bytes and 8 MiB of live records that have to be carried
        // out of it, twice the window.
        for i in (1..96u32).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        let target = list_segments(dir.path()).unwrap()[0];

        let before = crate::counting_allocator::global_live_bytes();
        crate::counting_allocator::reset_global_peak();
        v.compact_segment(target).await.unwrap();
        let peak = crate::counting_allocator::global_peak_bytes() - before;

        println!("compaction peak: {peak} over a {} byte segment", 16 << 20);
        let ceiling = isize::try_from(crate::compaction_budget::ceiling_bytes()).unwrap();
        assert!(
            peak < ceiling,
            "compacting a {} byte segment peaked {peak}, above the {ceiling} \
             the whole process is allowed",
            16 << 20
        );
        assert_eq!(
            crate::compaction_budget::outstanding_bytes(),
            0,
            "the window's credit came back"
        );
    }

    /// Four compactions at once must all finish. Each one holds a window and
    /// then needs room for the copies it makes out of it; asking the budget a
    /// second time while holding the first is how four of them can end up
    /// holding everything and waiting for each other.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn four_compactions_at_once_all_finish() {
        let dirs: Vec<TempDir> = (0..4).map(|_| TempDir::new().unwrap()).collect();
        let mut work = Vec::new();
        for dir in &dirs {
            let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
                .await
                .unwrap();
            // 64 records of 256 KiB fill a 1 MiB segment sixteen times over,
            // so the first one is sealed and full - a target that is still the
            // active segment is skipped on sight, and four skips prove nothing.
            for i in 0..64u32 {
                v.set(
                    format!("k{i}").as_bytes(),
                    &[3u8; 256 << 10],
                    Durability::Relaxed,
                )
                .await
                .unwrap();
            }
            for i in (1..64u32).step_by(2) {
                v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                    .await
                    .unwrap();
            }
            v.flush().await.unwrap();
            let target = list_segments(dir.path()).unwrap()[0];
            assert_ne!(
                target,
                v.inner.active.borrow().id,
                "the target has to be a sealed segment"
            );
            work.push((v, target));
        }
        let all = async {
            let running = work
                .iter()
                .map(|(v, target)| v.compact_segment(*target))
                .collect::<Vec<_>>();
            futures_util::future::join_all(running).await
        };
        let done = tokio::time::timeout(std::time::Duration::from_secs(60), all)
            .await
            .expect("four compactions at once must make progress, not wait for each other");
        let mut moved = 0usize;
        for outcome in done {
            moved += outcome.unwrap();
        }
        assert!(
            moved > 0,
            "four compactions that moved nothing would finish whatever the budget did"
        );
        assert_eq!(crate::compaction_budget::outstanding_bytes(), 0);
    }

    /// A reclaim surveys every segment before it compacts any, and the survey
    /// reads. Off this runtime like the rest: `compact_segment` alone never
    /// goes through it, which is why this case drives the public entry point.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn a_reclaim_issues_no_blocking_read_on_the_shard_thread() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        for i in 0..32u32 {
            v.set(
                format!("k{i}").as_bytes(),
                &[6u8; 4096],
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        for i in (1..32u32).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();

        let before = skeg_platform::sync_reads_on_this_thread();
        let stats = v.reclaim_all_dead_stats().await.unwrap();
        let after = skeg_platform::sync_reads_on_this_thread();
        assert!(stats.scanned_bytes > 0, "{stats:?}");
        assert_eq!(
            after,
            before,
            "the reclaim read {} times on the thread that serves requests",
            after - before
        );
    }

    /// A key can be megabytes. On the ordinary path it is never copied - the
    /// index is repointed through the bytes still in the window. An oversized
    /// record is the one exception: its buffer goes to the committer, and the
    /// index needs those key bytes after it has gone, so one copy is made and
    /// CHARGED before it exists. The ceiling that covers it says so: the
    /// budget, the record, and its key.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn a_large_key_costs_its_own_size_and_not_more() {
        let dir = TempDir::new().unwrap();
        let key = vec![b'k'; 24 << 20];
        let v = VLog::open_with_max_segment(dir.path(), 64 << 20)
            .await
            .unwrap();
        v.set(&key, b"live", Durability::Relaxed).await.unwrap();
        v.set(b"dead", &[1u8; 1 << 20], Durability::Relaxed)
            .await
            .unwrap();
        // Rotate, then kill the second record: the first segment now holds the
        // big key, alive, and a dead record worth reclaiming.
        v.set(b"filler", &[2u8; 40 << 20], Durability::Relaxed)
            .await
            .unwrap();
        v.set(b"dead", b"gone", Durability::Relaxed).await.unwrap();
        v.flush().await.unwrap();
        let target = list_segments(dir.path()).unwrap()[0];

        let before = crate::counting_allocator::global_live_bytes();
        crate::counting_allocator::reset_global_peak();
        v.compact_segment(target).await.unwrap();
        let peak = crate::counting_allocator::global_peak_bytes() - before;
        assert_eq!(
            v.get(&key).await.unwrap().as_deref(),
            Some(b"live".as_slice()),
            "the big key must still answer after its record moved"
        );
        let record = padded_record_size(key.len(), b"live".len()) as u64;
        // The budget, the record, its key, and the scratch one call needs on
        // top of those - vectors growing, a frame or two. Anything more would
        // be a second copy of the record.
        let ceiling = isize::try_from(
            crate::compaction_budget::COMPACTION_BUDGET_BYTES
                + record
                + key.len() as u64
                + (64 << 10),
        )
        .unwrap();
        println!("large key peak: {peak} for a {} byte key", key.len());
        assert!(
            peak < ceiling,
            "moving a record with a {} byte key peaked {peak}, above the \
             {ceiling} the budget, that record and its key allow",
            key.len()
        );
    }

    /// A store that is filled one record to a segment, so the next write has
    /// to rotate. Returns the value each record carries.
    async fn store_that_rotates_on_every_write(dir: &std::path::Path) -> (VLog, Vec<u8>) {
        let value = vec![4u8; 600 << 10];
        let v = VLog::open_with_max_segment(dir, 1 << 20).await.unwrap();
        v.set(b"first", &value, Durability::Relaxed).await.unwrap();
        v.set(b"warm", b"value", Durability::Relaxed).await.unwrap();
        (v, value)
    }

    /// While a rotation's preparation is parked, the store still answers.
    ///
    /// The gate is what makes this a proof rather than a race: the write is
    /// stopped INSIDE the blocking preparation, and the read is served with it
    /// still stopped there. A threshold on how long a poll took would be a
    /// statement about this machine.
    #[tokio::test]
    #[ignore = "closes a process-wide rotation gate; run serially"]
    // The gate is held across awaits on purpose: that is what parks the
    // preparation while the rest of the test asks what the store can still
    // do. One thread, one runtime, no other holder.
    #[allow(clippy::await_holding_lock)]
    async fn a_read_is_answered_while_a_rotation_is_parked_in_its_preparation() {
        let dir = TempDir::new().unwrap();
        let (v, value) = store_that_rotates_on_every_write(dir.path()).await;
        let before = skeg_telemetry::counter_value(skeg_telemetry::Counter::VlogPreallocations);
        let entered = crate::failpoint::rotation_gate::entered();
        let gate = crate::failpoint::rotation_gate::close();

        let mut rotating = Box::pin(v.set(b"rotates", &value, Durability::Relaxed));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        let mut spins = 0;
        while crate::failpoint::rotation_gate::entered() == entered {
            assert!(
                std::future::Future::poll(rotating.as_mut(), &mut cx).is_pending(),
                "the write finished without ever reaching the preparation"
            );
            tokio::task::yield_now().await;
            spins += 1;
            assert!(spins < 100_000, "the preparation never reached the gate");
        }
        // Parked in the preparation, and the store answers anyway.
        assert_eq!(
            v.get(b"warm").await.unwrap().as_deref(),
            Some(b"value".as_slice()),
            "a read waited for a rotation parked in its preparation"
        );
        drop(gate);
        rotating.await.unwrap();
        assert!(
            skeg_telemetry::counter_value(skeg_telemetry::Counter::VlogPreallocations) > before,
            "the write under test has to have rotated"
        );
    }

    /// A caller that walks away while the preparation is parked leaves it
    /// running, and the next rotation waits for it rather than adopting a file
    /// that is still being made.
    #[tokio::test]
    #[ignore = "closes a process-wide rotation gate; run serially"]
    // The gate is held across awaits on purpose: that is what parks the
    // preparation while the rest of the test asks what the store can still
    // do. One thread, one runtime, no other holder.
    #[allow(clippy::await_holding_lock)]
    async fn a_rotation_cancelled_while_parked_does_not_collide_with_the_next_one() {
        let dir = TempDir::new().unwrap();
        let (v, value) = store_that_rotates_on_every_write(dir.path()).await;
        let entered = crate::failpoint::rotation_gate::entered();
        let gate = crate::failpoint::rotation_gate::close();
        {
            let mut rotating = std::pin::pin!(v.set(b"abandoned", &value, Durability::Relaxed));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            let mut spins = 0;
            while crate::failpoint::rotation_gate::entered() == entered {
                assert!(std::future::Future::poll(rotating.as_mut(), &mut cx).is_pending());
                tokio::task::yield_now().await;
                spins += 1;
                assert!(spins < 100_000, "the preparation never reached the gate");
            }
        }
        // The abandoned preparation is still parked, and still holds the
        // rotation lock. A second rotation must wait for it: not merely
        // succeed afterwards, but not even reach its own preparation.
        let entered_before_second = crate::failpoint::rotation_gate::entered();
        let mut second = Box::pin(v.set(b"after", &value, Durability::Relaxed));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        for _ in 0..1_000 {
            assert!(
                std::future::Future::poll(second.as_mut(), &mut cx).is_pending(),
                "the second rotation ran while the first was still preparing"
            );
            tokio::task::yield_now().await;
        }
        assert_eq!(
            crate::failpoint::rotation_gate::entered(),
            entered_before_second,
            "a second preparation started while the first one was still going"
        );

        drop(gate);
        second.await.unwrap();
        assert_eq!(
            v.get(b"after").await.unwrap().as_deref(),
            Some(value.as_slice()),
            "the write after a cancelled rotation must land"
        );
        v.flush().await.unwrap();
        drop(v);
        let reopened = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        assert_eq!(
            reopened.get(b"after").await.unwrap().as_deref(),
            Some(value.as_slice()),
            "and must still be there after a reopen"
        );
    }

    /// An open waits for a directory lock that is on its way out.
    #[tokio::test]
    async fn an_open_waits_for_a_lock_that_is_released() {
        let dir = TempDir::new().unwrap();
        VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        let held = skeg_platform::DirLock::acquire_exclusive(dir.path()).unwrap();
        let path = dir.path().to_path_buf();
        let opening = tokio::spawn(async move { VLog::open(&path).await.map(|_| ()) });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        drop(held);
        opening
            .await
            .unwrap()
            .expect("the lock was released well inside the wait");
    }

    /// And reports the conflict it found when the lock does not come free.
    ///
    /// That it stops AT the deadline, and does not retry after a late
    /// wake-up, is `dir_lock_retry`'s own test: a stopwatch here would be a
    /// statement about this machine's scheduler.
    #[tokio::test]
    async fn an_open_reports_a_lock_it_could_not_take() {
        let dir = TempDir::new().unwrap();
        VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        let _held = skeg_platform::DirLock::acquire_exclusive(dir.path()).unwrap();
        let Err(Error::Io(why)) = VLog::open(dir.path()).await else {
            panic!("a locked directory must be refused");
        };
        assert_eq!(why.kind(), std::io::ErrorKind::WouldBlock);
    }

    /// A failure that is not contention is returned as it is.
    ///
    /// That it is returned WITHOUT waiting is `dir_lock_retry`'s test; what
    /// this one adds is that a real open takes that path at all.
    #[tokio::test]
    async fn an_open_does_not_retry_a_failure_that_is_not_contention() {
        let dir = TempDir::new().unwrap();
        VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        let lock_file = dir.path().join(skeg_platform::LOCK_FILE);
        let mode = std::fs::metadata(&lock_file).unwrap().permissions();
        let mut sealed = mode.clone();
        std::os::unix::fs::PermissionsExt::set_mode(&mut sealed, 0o000);
        std::fs::set_permissions(&lock_file, sealed).unwrap();
        // Root ignores the mode, and a container often runs as root: if the
        // file is still readable there is no failure here to observe, and
        // pretending otherwise would make this test lie on that machine.
        let sealed_for_real = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_file)
            .is_err();

        let refused = VLog::open(dir.path()).await;
        std::fs::set_permissions(&lock_file, mode).unwrap();
        if sealed_for_real {
            let Err(Error::Io(why)) = refused else {
                panic!("a lock it cannot open is an error");
            };
            assert_ne!(
                why.kind(),
                std::io::ErrorKind::WouldBlock,
                "this is not contention and must not be reported as it"
            );
        }
    }

    /// The periodic path writes when something changed, and only then.
    ///
    /// Every mutator is asked in turn, because "nothing changed" has to be
    /// wrong for every way of changing something - one that forgets to say so
    /// leaves a snapshot describing a store that has moved on.
    #[tokio::test]
    async fn a_periodic_snapshot_writes_once_per_change() {
        let dir = TempDir::new().unwrap();
        let value = [1u8; 256 << 10];
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();

        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "the first snapshot has nothing to compare against"
        );
        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_none(),
            "nothing changed and it wrote anyway"
        );

        // A write.
        v.set(b"one", b"v", Durability::Relaxed).await.unwrap();
        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "a set left the snapshot describing the store before it"
        );
        assert!(v.write_snapshot_if_changed().await.unwrap().is_none());

        // A batch.
        v.set_many(&[(b"two".as_slice(), b"v".as_slice())], Durability::Relaxed)
            .await
            .unwrap();
        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "a batch left the snapshot behind"
        );

        // A delete.
        assert!(v.del(b"one", Durability::Relaxed).await.unwrap());
        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "a delete left the snapshot behind"
        );

        // A rotation, and then a compaction that retires a segment: neither
        // moves the index by itself, and both make a snapshot stale.
        for i in 0..6u32 {
            v.set(format!("k{i}").as_bytes(), &value, Durability::Relaxed)
                .await
                .unwrap();
        }
        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "rotations left the snapshot behind"
        );
        for i in 0..6u32 {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        v.write_snapshot_if_changed().await.unwrap();
        let target = list_segments(dir.path()).unwrap()[0];
        v.compact_segment(target).await.unwrap();
        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "a compaction retired a segment and the snapshot still named it"
        );
    }

    /// A segment can go without the index moving, and that still leaves a
    /// snapshot describing a store that is not there.
    ///
    /// Compacting a segment whose every record is dead relocates nothing: the
    /// index is untouched, the segment is unlinked - and the snapshot naming
    /// it was deleted with it. A periodic pass that called this "no change"
    /// would leave the store with no snapshot at all until someone wrote a
    /// key, and the next open would read every segment.
    #[tokio::test]
    async fn a_segment_retired_without_touching_the_index_is_still_a_change() {
        let dir = TempDir::new().unwrap();
        let value = [2u8; 256 << 10];
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        for i in 0..6u32 {
            v.set(format!("k{i}").as_bytes(), &value, Durability::Relaxed)
                .await
                .unwrap();
        }
        // Every key of the first segment overwritten: it holds nothing live.
        for i in 0..6u32 {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        v.write_snapshot_if_changed().await.unwrap();
        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_none(),
            "the store is settled before the compaction"
        );

        let target = list_segments(dir.path()).unwrap()[0];
        let index_before = v.inner.index.borrow().revision();
        let moved = v.compact_segment(target).await.unwrap();
        assert_eq!(moved, 0, "this fixture has nothing to relocate");
        assert_eq!(
            v.inner.index.borrow().revision(),
            index_before,
            "and nothing to change in the index"
        );
        assert!(
            !list_segments(dir.path()).unwrap().contains(&target),
            "the segment has to be gone for this to be the case it is about"
        );

        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "a segment was retired and the periodic pass called it no change"
        );
    }

    /// A retired segment takes the snapshot with it, and whoever owns the
    /// periodic pass has to be told: the next regular pass can be minutes away
    /// and a crash in between opens by reading every segment.
    #[tokio::test]
    async fn a_retired_segment_is_announced_and_leaves_the_snapshot_stale() {
        let dir = TempDir::new().unwrap();
        let value = [2u8; 256 << 10];
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        for i in 0..6u32 {
            v.set(format!("k{i}").as_bytes(), &value, Durability::Relaxed)
                .await
                .unwrap();
        }
        for i in 0..6u32 {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        v.write_snapshot_if_changed().await.unwrap();
        assert!(v.snapshot_is_current(), "settled before the compaction");
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), v.segment_retired())
                .await
                .is_err(),
            "nothing was retired yet, so nothing is announced"
        );

        let target = list_segments(dir.path()).unwrap()[0];
        v.compact_segment(target).await.unwrap();
        assert!(
            !crate::snapshot::snapshot_path(dir.path()).exists(),
            "the retirement removes the snapshot file"
        );
        assert!(!v.snapshot_is_current());
        tokio::time::timeout(std::time::Duration::from_secs(5), v.segment_retired())
            .await
            .expect("a retired segment is announced");

        v.write_snapshot_if_changed().await.unwrap();
        assert!(v.snapshot_is_current());
        assert!(crate::snapshot::snapshot_path(dir.path()).exists());
    }

    /// A change that arrives while the snapshot is being written is the next
    /// snapshot's, not this one's.
    #[tokio::test]
    async fn a_change_during_a_snapshot_stays_pending() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        v.set(b"before", b"v", Durability::Relaxed).await.unwrap();

        // Drive the snapshot to the point where its state is captured and the
        // file is still being written, then change the store.
        let mut writing = Box::pin(v.write_snapshot());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            std::future::Future::poll(writing.as_mut(), &mut cx).is_pending(),
            "the snapshot has to be in flight for this to mean anything"
        );
        v.set(b"during", b"v", Durability::Relaxed).await.unwrap();
        writing.await.unwrap();

        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "the write that arrived mid-snapshot was counted as covered by it"
        );
    }

    /// A snapshot that failed covers nothing.
    #[tokio::test]
    async fn a_failed_snapshot_does_not_mark_the_state_as_saved() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        v.set(b"k", b"v", Durability::Relaxed).await.unwrap();

        {
            let _armed = crate::snapshot::fail_after::bytes(dir.path(), 0);
            assert!(v.write_snapshot().await.is_err(), "the write was refused");
        }
        assert!(
            v.write_snapshot_if_changed().await.unwrap().is_some(),
            "a snapshot that failed was taken for one that saved the state"
        );
    }

    /// The two costs of a snapshot, apart: the capture and the writing.
    ///
    /// Streaming the file does not remove the copy of the index the capture
    /// takes - that copy is what makes the snapshot an instant - so reporting
    /// one number for both would credit the streaming with memory it never
    /// touched. This measures them separately, on the same store.
    #[tokio::test]
    async fn a_snapshot_capture_and_its_writing_cost_their_own_bytes() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 64 << 20)
            .await
            .unwrap();
        for i in 0..20_000u32 {
            v.set(format!("k{i:06}").as_bytes(), b"v", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();

        // The capture: every key copied out of the index, under the lock.
        let before = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        let entries: Vec<(Vec<u8>, IndexEntry)> = {
            let index = v.inner.index.borrow();
            index.iter().map(|(k, e)| (k.to_vec(), *e)).collect()
        };
        let capture = crate::counting_allocator::peak_bytes() - before;

        // The writing, with the capture already in hand.
        let held = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        crate::snapshot::write(dir.path(), 1, 0, 0, &entries).unwrap();
        let writing = crate::counting_allocator::peak_bytes() - held;

        let file = std::fs::metadata(crate::snapshot::snapshot_path(dir.path()))
            .unwrap()
            .len();
        println!(
            "snapshot of {} entries: capture {capture} B, writing {writing} B, file {file} B",
            entries.len()
        );
        // Against the buffer, not against a fraction of the capture: the
        // capture's size is a property of the fixture, and a snapshot of a
        // smaller store would make that comparison pass or fail for reasons
        // that have nothing to do with how the file is written.
        let buffer = isize::try_from(crate::snapshot::STREAM_BUFFER + (64 << 10)).unwrap();
        assert!(
            writing < buffer,
            "writing peaked {writing} against a buffer of {buffer}: the file is \
             still being built in memory (the capture was {capture})"
        );
        assert!(
            writing < isize::try_from(file).unwrap(),
            "writing a {file} byte snapshot peaked {writing}"
        );
    }

    /// A preparation that cannot be made durable publishes nothing, and the
    /// store is exactly what it was: same active segment, same inventory.
    #[tokio::test]
    #[ignore = "arms a process-wide rotation failpoint; run serially"]
    async fn a_rotation_that_cannot_sync_leaves_the_active_segment_alone() {
        let dir = TempDir::new().unwrap();
        let (v, value) = store_that_rotates_on_every_write(dir.path()).await;
        let active_before = v.inner.active.borrow().id;
        // The inventory as it is BEFORE the failure, to compare against.
        let segments_before = {
            let segs = v.inner.read_segments.borrow();
            let mut ids: Vec<u16> = segs.iter().map(|s| s.id).collect();
            ids.sort_unstable();
            ids
        };
        let on_disk_before = list_segments(dir.path()).unwrap();

        crate::failpoint::arm_reclaim_at(crate::failpoint::ReclaimFailpoint::RotationSync, 0);
        let refused = v.set(b"rotates", &value, Durability::Relaxed).await;
        crate::failpoint::disarm_reclaim_at(crate::failpoint::ReclaimFailpoint::RotationSync, 0);
        assert!(refused.is_err(), "the directory could not be made durable");

        // Checked before anything else touches the store: a rotation that
        // failed must not have moved the active segment, and must not have
        // left its half-made one in the inventory.
        assert_eq!(
            v.inner.active.borrow().id,
            active_before,
            "a failed rotation published its segment anyway"
        );
        assert_eq!(
            {
                let segs = v.inner.read_segments.borrow();
                let mut ids: Vec<u16> = segs.iter().map(|s| s.id).collect();
                ids.sort_unstable();
                ids
            },
            segments_before,
            "the inventory changed under a rotation that failed"
        );
        for i in ["first", "warm"] {
            assert!(
                v.get(i.as_bytes()).await.unwrap().is_some(),
                "{i} was lost by a rotation that failed"
            );
        }

        v.set(b"later", &value, Durability::Relaxed).await.unwrap();
        v.flush().await.unwrap();
        drop(v);
        let reopened = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        assert_eq!(
            reopened.get(b"later").await.unwrap().as_deref(),
            Some(value.as_slice()),
            "the write after the failure must survive a reopen"
        );
        assert!(
            list_segments(dir.path()).unwrap().len() >= on_disk_before.len(),
            "a failed rotation must not have removed a segment"
        );
    }

    /// The directory stays locked until the preparation finishes, even when
    /// the store that started it is gone.
    ///
    /// Otherwise a second process opens the directory while a segment is still
    /// being created and preallocated in it, and rotates into the same id.
    #[tokio::test]
    #[ignore = "closes a process-wide rotation gate; run serially"]
    // The gate is held across awaits on purpose: that is what parks the
    // preparation while the rest of the test asks what the store can still
    // do. One thread, one runtime, no other holder.
    #[allow(clippy::await_holding_lock)]
    async fn the_directory_stays_locked_until_the_preparation_finishes() {
        let dir = TempDir::new().unwrap();
        let (v, value) = store_that_rotates_on_every_write(dir.path()).await;
        let entered = crate::failpoint::rotation_gate::entered();
        let gate = crate::failpoint::rotation_gate::close();
        {
            let mut rotating = std::pin::pin!(v.set(b"abandoned", &value, Durability::Relaxed));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            let mut spins = 0;
            while crate::failpoint::rotation_gate::entered() == entered {
                assert!(std::future::Future::poll(rotating.as_mut(), &mut cx).is_pending());
                tokio::task::yield_now().await;
                spins += 1;
                assert!(spins < 100_000, "the preparation never reached the gate");
            }
        }
        drop(v);
        // The store is gone; the preparation is not.
        assert!(
            skeg_platform::DirLock::acquire_exclusive(dir.path()).is_err(),
            "the directory was open to a second writer while a segment was \
             still being made in it"
        );
        drop(gate);
        // Once the preparation is done the directory is free, and the store
        // opens and works.
        let mut spins = 0;
        while skeg_platform::DirLock::acquire_exclusive(dir.path()).is_err() {
            tokio::task::yield_now().await;
            spins += 1;
            assert!(
                spins < 100_000,
                "the preparation never released the directory"
            );
        }
        let reopened = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        reopened
            .set(b"later", &value, Durability::Relaxed)
            .await
            .unwrap();
        assert_eq!(
            reopened.get(b"later").await.unwrap().as_deref(),
            Some(value.as_slice())
        );
    }

    /// Maintenance reads on a blocking pool, never on the thread that answers
    /// requests. Counted rather than timed: a stopwatch would only say that
    /// this run happened to be quick.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn a_compaction_issues_no_blocking_read_on_the_shard_thread() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 4 << 20)
            .await
            .unwrap();
        for i in 0..64u32 {
            v.set(
                format!("k{i}").as_bytes(),
                &[2u8; 128 << 10],
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        for i in (1..64u32).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        let target = list_segments(dir.path()).unwrap()[0];

        let before = skeg_platform::sync_reads_on_this_thread();
        v.compact_segment(target).await.unwrap();
        let after = skeg_platform::sync_reads_on_this_thread();
        assert_eq!(
            after,
            before,
            "the compaction read {} times on the thread that serves requests",
            after - before
        );
    }

    /// Every pass over the source is work, and the receipt says so: the
    /// survey of every target, and the classification and relocation of each
    /// segment compacted. A report that counted the first pass only would
    /// understate the read cost of the very maintenance it exists to explain.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn the_receipt_counts_every_pass_over_the_source() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        for i in 0..8u32 {
            v.set(
                format!("k{i}").as_bytes(),
                &[1u8; 256 << 10],
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        for i in (1..8u32).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        // A tombstone still needed, alone in a segment of its own: that
        // segment is surveyed and not compacted.
        v.maybe_rotate(v.inner.max_seg_size).await.unwrap();
        v.del(b"k0", Durability::Relaxed).await.unwrap();
        v.flush().await.unwrap();

        // What the receipt has to say, from the store's own inventory: the
        // survey reads every target once - the segments this pass picks,
        // after the same rotation it starts with - and each segment it
        // compacts is read twice more, to classify and to move. Record bytes
        // throughout, never the padding a preallocated segment carries.
        async fn expected(v: &VLog) -> (u64, std::collections::HashMap<u16, u64>) {
            v.maybe_rotate(v.inner.max_seg_size).await.unwrap();
            let targets = v.reclaim_targets();
            let segs = v.inner.read_segments.borrow();
            let used: std::collections::HashMap<u16, u64> =
                segs.iter().map(|s| (s.id, s.used.get())).collect();
            (targets.iter().map(|id| used[id]).sum(), used)
        }
        let (surveyed, used) = expected(&v).await;
        let stats = v.reclaim_all_dead_stats().await.unwrap();
        assert!(
            surveyed > stats.source_bytes,
            "the fixture must survey a segment it does not compact: {stats:?}"
        );
        assert!(stats.completed_segments > 0, "{stats:?}");
        let after = segment_ids(&v);
        let removed: u64 = used
            .iter()
            .filter(|(id, _)| !after.contains(id))
            .map(|(_, bytes)| bytes)
            .sum();
        assert_eq!(stats.source_bytes, removed, "{stats:?}");
        assert_eq!(
            stats.scanned_bytes,
            surveyed + 2 * removed,
            "survey {surveyed} plus two passes over {removed}: {stats:?}"
        );
    }

    /// The credit is the whole point: a compaction that allocated first and
    /// asked afterwards would be bounded by nothing. With the budget held
    /// elsewhere, a compaction cannot get past its first window - and while it
    /// waits it holds no buffers, and the store it belongs to still answers.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn a_full_budget_parks_a_compaction_before_it_reads_anything() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        for i in 0..8u32 {
            v.set(
                format!("k{i}").as_bytes(),
                &[9u8; 256 << 10],
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        // Half of them overwritten: the sealed segments hold dead bytes worth
        // reclaiming AND live records that have to be moved, which is what
        // makes the compaction ask for credit at all.
        for i in (1..8u32).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        let target = list_segments(dir.path()).unwrap()[0];

        // The budget filled window by window: an oversized request would take
        // the lease instead, and leave the budget open.
        let mut all = Vec::new();
        let windows = crate::compaction_budget::COMPACTION_BUDGET_BYTES / COMPACTION_WINDOW_BYTES;
        for _ in 0..windows {
            all.push(
                crate::compaction_budget::take(COMPACTION_WINDOW_BYTES)
                    .await
                    .unwrap(),
            );
        }
        let mut compaction = Box::pin(v.compact_segment(target));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        for _ in 0..8 {
            assert!(
                std::future::Future::poll(compaction.as_mut(), &mut cx).is_pending(),
                "a compaction with no credit must wait, not read ahead"
            );
        }
        assert_eq!(
            crate::compaction_budget::outstanding_bytes(),
            crate::compaction_budget::COMPACTION_BUDGET_BYTES,
            "the parked compaction is holding nothing of its own"
        );
        // The store is not blocked by its own parked maintenance.
        assert_eq!(
            v.get(b"k1").await.unwrap().as_deref(),
            Some(b"small".as_slice()),
            "a parked compaction must not stop the store answering"
        );
        drop(all);
        compaction.await.unwrap();
        assert_eq!(crate::compaction_budget::outstanding_bytes(), 0);
    }

    /// A compaction abandoned halfway gives its credit back and leaves the
    /// store whole: the source is still there, and every key still answers
    /// from wherever its live copy is.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn an_abandoned_compaction_gives_its_credit_back() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 16 << 20)
            .await
            .unwrap();
        for i in 0..96u32 {
            v.set(
                format!("k{i}").as_bytes(),
                &[7u8; 256 << 10],
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        for i in (1..96u32).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        let target = list_segments(dir.path()).unwrap()[0];

        // Abandon it once a relocation has actually been queued: a compaction
        // dropped during its first read would only prove that a read gives its
        // credit back, not that a queued write keeps it.
        // What is RESERVED, not what has landed: a segment's `used` grows when
        // the write is answered, so waiting for it would mean cancelling after
        // the work was already done. A reservation is a write queued and not
        // yet acked - exactly the state whose credit must not come back.
        let queued = |v: &VLog| -> u64 {
            v.inner
                .active
                .borrow()
                .reserved
                .load(std::sync::atomic::Ordering::Acquire)
        };
        {
            let mut compaction = std::pin::pin!(v.compact_segment(target));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            let mut polls = 0;
            while std::future::Future::poll(compaction.as_mut(), &mut cx).is_pending() {
                polls += 1;
                if queued(&v) > 0 {
                    break; // a relocation is written but not yet answered
                }
                assert!(polls < 100_000, "the compaction never queued a relocation");
            }
            assert!(
                queued(&v) > 0,
                "the test has to abandon the compaction while a write is queued"
            );
            assert!(
                crate::compaction_budget::outstanding_bytes() > 0,
                "that queued work is holding credit"
            );
        }
        // The read the compaction had already started outlives the caller
        // that abandoned it: the credit comes back when that buffer dies, not
        // when the caller walks away. What must not happen is that it never
        // comes back.
        let mut waited = 0;
        while crate::compaction_budget::outstanding_bytes() > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            waited += 1;
            assert!(
                waited < 500,
                "credit abandoned with the caller never came back: {} bytes",
                crate::compaction_budget::outstanding_bytes()
            );
        }
        assert!(
            segment_path(dir.path(), target).exists(),
            "an abandoned compaction must not have unlinked its source"
        );
        for i in 0..96u32 {
            assert!(
                v.get(format!("k{i}").as_bytes()).await.unwrap().is_some(),
                "key {i} lost by an abandoned compaction"
            );
        }
    }

    /// The source goes only after its relocations are durable. A source
    /// removed while the copies are in the page cache is one crash away from
    /// losing them, and the unlink is the last irreversible step.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn a_source_survives_a_destination_that_could_not_be_made_durable() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        for i in 0..8u32 {
            v.set(
                format!("k{i}").as_bytes(),
                &[4u8; 256 << 10],
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        for i in (1..8u32).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        let target = list_segments(dir.path()).unwrap()[0];
        let active = v.inner.active.borrow().id;
        let dest = segment_file_of(&v, active);
        crate::failpoint::arm_reclaim_at(
            crate::failpoint::ReclaimFailpoint::DestinationSync,
            crate::failpoint::file_key(&dest),
        );
        let failed = v.compact_segment(target).await;
        crate::failpoint::disarm_reclaim_at(
            crate::failpoint::ReclaimFailpoint::DestinationSync,
            crate::failpoint::file_key(&dest),
        );
        assert!(failed.is_err(), "the destination could not be made durable");
        assert!(
            segment_path(dir.path(), target).exists(),
            "the source was unlinked over relocations that were never durable"
        );
        assert!(
            list_segments(dir.path()).unwrap().contains(&target),
            "the source must stay in the inventory for a later pass"
        );
        assert_eq!(
            crate::compaction_budget::outstanding_bytes(),
            0,
            "the failed run gave its credit back"
        );
        // Every key still answers, from wherever its live copy now is.
        for i in 0..8u32 {
            assert!(v.get(format!("k{i}").as_bytes()).await.unwrap().is_some());
        }
    }

    /// A record wider than the window still moves - alone, charged for what it
    /// is. Refusing it would leave its segment unreclaimable for ever.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn a_record_wider_than_the_window_is_still_moved() {
        let dir = TempDir::new().unwrap();
        let big = vec![6u8; (COMPACTION_WINDOW_BYTES + (1 << 20)) as usize];
        let v = VLog::open_with_max_segment(dir.path(), 32 << 20)
            .await
            .unwrap();
        v.set(b"big", &big, Durability::Relaxed).await.unwrap();
        v.set(b"dead", &[1u8; 1 << 20], Durability::Relaxed)
            .await
            .unwrap();
        // Rotate, then kill the second record so the first segment is worth
        // compacting and the oversized record has to be carried out of it.
        v.set(b"filler", &[2u8; 26 << 20], Durability::Relaxed)
            .await
            .unwrap();
        v.set(b"dead", b"gone", Durability::Relaxed).await.unwrap();
        v.flush().await.unwrap();

        let target = list_segments(dir.path()).unwrap()[0];
        let before = crate::counting_allocator::global_live_bytes();
        crate::counting_allocator::reset_global_peak();
        v.compact_segment(target).await.unwrap();
        let peak = crate::counting_allocator::global_peak_bytes() - before;
        assert_eq!(
            v.get(b"big").await.unwrap().map(|got| got.len()),
            Some(big.len()),
            "the oversized record must survive the compaction that moved it"
        );
        // The stated ceiling for a record too wide for a window: the budget,
        // plus that one record, once - it travels as the single buffer it was
        // read into, and only one such record moves at a time.
        let ceiling =
            isize::try_from(crate::compaction_budget::COMPACTION_BUDGET_BYTES + big.len() as u64)
                .unwrap();
        println!("oversized peak: {peak} against a {} byte record", big.len());
        assert!(
            peak < ceiling,
            "moving a {} byte record peaked {peak}, above the {ceiling} the \
             budget plus one such record allows",
            big.len()
        );
        assert_eq!(crate::compaction_budget::outstanding_bytes(), 0);
    }

    /// Two compactions at once are two borrowers of one budget, not two
    /// budgets. What the host holds is the sum, so the sum is what is bounded.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn two_compactions_at_once_stay_inside_one_budget() {
        let build = async |dir: &std::path::Path| -> (VLog, u16) {
            let v = VLog::open_with_max_segment(dir, 16 << 20).await.unwrap();
            for i in 0..96u32 {
                v.set(
                    format!("k{i}").as_bytes(),
                    &[8u8; 256 << 10],
                    Durability::Relaxed,
                )
                .await
                .unwrap();
            }
            for i in (1..96u32).step_by(2) {
                v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                    .await
                    .unwrap();
            }
            v.flush().await.unwrap();
            let target = list_segments(dir).unwrap()[0];
            (v, target)
        };
        let one_dir = TempDir::new().unwrap();
        let other_dir = TempDir::new().unwrap();
        let (one, one_target) = build(one_dir.path()).await;
        let (other, other_target) = build(other_dir.path()).await;

        let before = crate::counting_allocator::global_live_bytes();
        crate::counting_allocator::reset_global_peak();
        let (a, b) = tokio::join!(
            one.compact_segment(one_target),
            other.compact_segment(other_target)
        );
        let peak = crate::counting_allocator::global_peak_bytes() - before;
        a.unwrap();
        b.unwrap();

        println!("two compactions peak: {peak}");
        let ceiling = isize::try_from(crate::compaction_budget::ceiling_bytes()).unwrap();
        assert!(
            peak < ceiling,
            "two concurrent compactions peaked {peak}, above the {ceiling} the \
             shared budget and the committer's tail allow"
        );
        assert_eq!(crate::compaction_budget::outstanding_bytes(), 0);
    }

    /// A compaction that fails still owes the credit back, and owes it once.
    #[tokio::test]
    #[ignore = "reads the process-wide compaction budget; run serially"]
    async fn a_failed_compaction_returns_its_credit() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        for i in 0..8u32 {
            v.set(
                format!("k{i}").as_bytes(),
                &[5u8; 256 << 10],
                Durability::Relaxed,
            )
            .await
            .unwrap();
        }
        // Half overwritten, so the compaction has records to move and credit
        // to owe back when the unlink refuses.
        for i in (1..8u32).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"small", Durability::Relaxed)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        let target = list_segments(dir.path()).unwrap()[0];
        let file = segment_file_of(&v, target);
        crate::failpoint::arm_reclaim_at(
            crate::failpoint::ReclaimFailpoint::SourceUnlink,
            crate::failpoint::file_key(&file),
        );
        let failed = v.compact_segment(target).await;
        crate::failpoint::disarm_reclaim_at(
            crate::failpoint::ReclaimFailpoint::SourceUnlink,
            crate::failpoint::file_key(&file),
        );
        assert!(
            failed.is_err(),
            "the unlink refused, so the compaction failed"
        );
        assert_eq!(
            crate::compaction_budget::outstanding_bytes(),
            0,
            "a failure that kept its credit would shrink the budget for good"
        );
    }

    #[tokio::test]
    async fn a_re_read_compares_a_timestamp_without_copying_the_value() {
        let value = vec![7u8; 1 << 20];
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"subject", &value, Durability::Relaxed)
            .await
            .unwrap();
        v.flush().await.unwrap();

        let entry = *v.inner.index.borrow().get(b"subject").unwrap();
        let segments = v.inner.read_segments.borrow();
        let mut winners = RecoveryWinners::new(1);

        let before = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        let (ts, kind) = winners.timestamp_of(entry, &segments).unwrap();
        let peak = crate::counting_allocator::peak_bytes() - before;
        assert_eq!(kind, RecordKind::Scalar);
        assert!(ts > 0, "the record carries a timestamp");
        assert_eq!(winners.reads, 1, "the compare did read the record");

        println!("re-read peak: {peak} for a {} byte value", value.len());
        // The record has to be read into a buffer, and that buffer is the
        // honest cost. A second copy of the value would double it.
        let ceiling = isize::try_from(value.len() + (64 << 10)).unwrap();
        assert!(
            peak < ceiling,
            "re-reading a {} byte record to compare its timestamp peaked \
             {peak} bytes, above the {ceiling} one buffer costs",
            value.len()
        );
    }

    /// Which record wins, as a model: the higher timestamp, and the one
    /// already held on a tie.
    fn model_offer(
        model: &mut std::collections::HashMap<Vec<u8>, (u64, bool)>,
        k: &[u8],
        ts: u64,
        dead: bool,
    ) {
        match model.get(k) {
            Some(&(held, _)) if ts <= held => {}
            _ => {
                model.insert(k.to_vec(), (ts, dead));
            }
        }
    }

    /// The comparison of two versions needs the timestamp of the one held, and
    /// the table holds it: no segment is read, whatever order the versions
    /// arrive in and however the timestamps tie.
    #[test]
    fn winners_are_chosen_without_reading_the_log() {
        let mut winners = RecoveryWinners::new(0);
        let mut model = std::collections::HashMap::new();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for n in 0..20_000u64 {
            let key = (next() % 700).to_le_bytes();
            // A narrow timestamp range, so ties are common, and the largest
            // value the table carries beside one it does not.
            let ts = match next() % 50 {
                0 => RECOVERY_CARRIED_TS_LIMIT - 1,
                _ => next() % 40,
            };
            let dead = next() % 5 == 0;
            let kind = if dead {
                RecordKind::Tombstone
            } else {
                RecordKind::Scalar
            };
            let entry = IndexEntry {
                fingerprint: 0,
                segment_id: 0,
                _pad: 0,
                offset: (n * 128) as u32,
                size: 128,
            };
            winners.offer(&key, entry, ts, kind, &[]).unwrap();
            model_offer(&mut model, &key, ts, dead);
        }
        assert_eq!(winners.reads, 0, "a comparison read the log");
        let index = winners.finish(0);
        let live = model.values().filter(|(_, dead)| !dead).count();
        assert_eq!(index.len(), live);
        for (key, (_, dead)) in &model {
            match index.get(key) {
                Some(e) => {
                    assert!(!dead, "a deleted key survived");
                    assert_eq!(
                        e.fingerprint,
                        fingerprint(key),
                        "the fingerprint is the key's"
                    );
                    assert_eq!(e._pad, 0);
                }
                None => assert!(dead, "a live key was lost"),
            }
        }
    }

    /// A timestamp the entry cannot carry is compared by reading the record, and
    /// the winner is still the right one.
    #[tokio::test]
    async fn a_timestamp_beyond_what_the_table_carries_is_compared_by_reading() {
        let dir = TempDir::new().unwrap();
        let big = RECOVERY_CARRIED_TS_LIMIT + 10;
        let v = store_that_falls_back(dir.path(), async |v: &VLog| {
            v.inner.clock.set(big);
            for round in 0..5u64 {
                for key in [b"a".as_slice(), b"b".as_slice()] {
                    v.set(key, &round.to_le_bytes(), Durability::Relaxed)
                        .await
                        .unwrap();
                }
            }
            v.del(b"b", Durability::Relaxed).await.unwrap();
            make_the_tail_untrackable(v).await;
        })
        .await;
        let cost = v.recovery_cost();
        assert!(cost.full_scan, "the fixture must fall back");
        assert!(
            cost.rereads + cost.cache_hits > 0,
            "this timestamp is compared through the record, read or remembered"
        );
        assert_eq!(
            v.get(b"a").await.unwrap().as_deref(),
            Some(&4u64.to_le_bytes()[..])
        );
        assert_eq!(v.get(b"b").await.unwrap(), None);
    }

    /// A full scan over keys written again and again reads the log once, in
    /// order, and not once more per comparison.
    #[tokio::test]
    async fn a_full_scan_of_rewritten_keys_rereads_nothing() {
        let dir = TempDir::new().unwrap();
        let rounds = 500u64;
        let v = store_that_falls_back(dir.path(), async |v: &VLog| {
            v.set(b"a", b"0", Durability::Kernel).await.unwrap();
            v.write_snapshot().await.unwrap();
            for round in 0..rounds {
                for i in 0..20u32 {
                    v.set(
                        format!("k{i}").as_bytes(),
                        &round.to_le_bytes(),
                        Durability::Relaxed,
                    )
                    .await
                    .unwrap();
                }
            }
            make_the_tail_untrackable(v).await;
        })
        .await;
        let cost = v.recovery_cost();
        assert!(cost.full_scan, "the fixture must fall back");
        assert_eq!(cost.rereads, 0);
        assert_eq!(cost.cache_hits, 0);
        for i in 0..20u32 {
            assert_eq!(
                v.get(format!("k{i}").as_bytes()).await.unwrap().as_deref(),
                Some(&(rounds - 1).to_le_bytes()[..])
            );
        }
    }

    #[tokio::test]
    async fn the_metadata_cache_pays_where_a_key_is_revisited_often() {
        // For the timestamps the table does not carry: the others are never
        // compared by reading.
        // Measured on the Linux gate: 601,406 keys, 85,715 re-reads, ZERO cache
        // hits. Not a broken cache - in that store each key is written once
        // after the snapshot and revisited once, so there is never a third
        // visit for the cache to answer. Where a key IS revisited over and
        // over, the cache is what keeps the comparisons off the disk, and this
        // is the shape that shows it.
        let dir = TempDir::new().unwrap();
        let rounds = 2_000u64;
        let v = store_that_falls_back(dir.path(), async |v: &VLog| {
            v.inner.clock.set(RECOVERY_CARRIED_TS_LIMIT);
            v.set(b"a", b"0", Durability::Kernel).await.unwrap();
            v.write_snapshot().await.unwrap();
            for round in 0..rounds {
                for key in [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()] {
                    v.set(key, &round.to_le_bytes(), Durability::Relaxed)
                        .await
                        .unwrap();
                }
            }
            make_the_tail_untrackable(v).await;
        })
        .await;
        let cost = v.recovery_cost();
        assert!(cost.full_scan, "the fixture must fall back");
        // Three keys, 6,000 records: every comparison after the first two per
        // key is a revisit, and the cache answers them.
        assert!(
            cost.cache_hits > rounds,
            "a key revisited {rounds} times produced only {} cache hits",
            cost.cache_hits
        );
        assert!(
            cost.rereads < rounds,
            "with the cache answering, the comparisons should not be reading \
             {} times",
            cost.rereads
        );
    }

    #[tokio::test]
    async fn the_fallback_keeps_every_winner_and_every_deletion() {
        // Many distinct winners beside many deletions: a fallback that dropped
        // tombstones would resurrect keys, and one that dropped winners would
        // answer with a stale version.
        let dir = TempDir::new().unwrap();
        let keys = 2_000u64;
        let v = store_that_falls_back(dir.path(), async |v: &VLog| {
            for i in 0..keys {
                v.set(format!("k{i}").as_bytes(), b"first", Durability::Relaxed)
                    .await
                    .unwrap();
            }
            v.write_snapshot().await.unwrap();
            for i in 0..keys {
                if i % 2 == 0 {
                    v.set(format!("k{i}").as_bytes(), b"second", Durability::Relaxed)
                        .await
                        .unwrap();
                } else {
                    assert!(
                        v.del(format!("k{i}").as_bytes(), Durability::Relaxed)
                            .await
                            .unwrap()
                    );
                }
            }
            make_the_tail_untrackable(v).await;
        })
        .await;
        assert!(v.recovered_from().is_none(), "the fixture must fall back");
        for i in 0..keys {
            let got = v.get(format!("k{i}").as_bytes()).await.unwrap();
            if i % 2 == 0 {
                assert_eq!(got.as_deref(), Some(b"second".as_slice()), "key {i}");
            } else {
                assert_eq!(got, None, "key {i} was deleted");
            }
        }
        assert_eq!(
            v.len(),
            usize::try_from(keys / 2).unwrap() + 1,
            "half the keys plus the untrackable one"
        );
    }

    #[tokio::test]
    async fn the_fallback_prefers_timestamps_over_position_and_drops_a_torn_batch() {
        use crate::record::encode_record;
        use crate::segment::segment_path;
        use skeg_platform::PlatformFile;

        // Three things the fallback must keep doing at once: prefer the higher
        // timestamp wherever the bytes lie, treat a relocated copy (same
        // record, later position) as the same record, and drop an incomplete
        // batch whole.
        let dir = TempDir::new().unwrap();
        let max_segment = (MAX_TRACKED_TAIL_BYTES as u64) + (64 << 20);
        {
            let v = VLog::open_with_max_segment(dir.path(), max_segment)
                .await
                .unwrap();
            v.set(b"subject", b"before", Durability::Kernel)
                .await
                .unwrap();
            v.write_snapshot().await.unwrap();
            let base = v.inner.clock.get();
            // The winner is written FIRST and the loser after it: position says
            // one thing, the timestamps say another.
            v.append_raw(
                b"subject",
                b"winner",
                RecordKind::Scalar,
                base + 2,
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.append_raw(
                b"subject",
                b"loser",
                RecordKind::Scalar,
                base + 1,
                Durability::Kernel,
            )
            .await
            .unwrap();
            // The same record again, relocated: same key, same timestamp.
            v.append_raw(
                b"subject",
                b"winner",
                RecordKind::Scalar,
                base + 2,
                Durability::Kernel,
            )
            .await
            .unwrap();
            make_the_tail_untrackable(&v).await;
            v.flush().await.unwrap();
        }
        // A batch header promising three members, with two on disk - written
        // where the records END, not at the file's end. The segment is
        // preallocated to its full size, so appending puts the bytes past the
        // padding, where the scan stops before ever reaching them: their
        // absence afterwards would prove nothing about the gate.
        let batch = |members: u32| {
            let mut blob =
                encode_record(b"", &members.to_le_bytes(), RecordKind::BatchBegin, 1 << 40);
            blob.extend_from_slice(&encode_record(
                b"torn-x",
                b"1",
                RecordKind::Scalar,
                (1 << 40) + 1,
            ));
            blob.extend_from_slice(&encode_record(
                b"torn-y",
                b"2",
                RecordKind::Scalar,
                (1 << 40) + 2,
            ));
            blob
        };
        let write_where_the_records_end = |blob: &[u8]| {
            let file = PlatformFile::open(&segment_path(dir.path(), 0)).unwrap();
            let end = crate::segment::scan_file(&file, |_, _| {}).unwrap();
            file.write_at_sync(end, blob).unwrap();
        };
        // Three promised, two present.
        write_where_the_records_end(&batch(3));

        let v = VLog::open_with_max_segment(dir.path(), max_segment)
            .await
            .unwrap();
        assert!(v.recovered_from().is_none(), "the fixture must fall back");
        assert_eq!(
            v.get(b"subject").await.unwrap().as_deref(),
            Some(b"winner".as_slice()),
            "the highest timestamp wins, wherever its bytes lie"
        );
        assert_eq!(v.get(b"torn-x").await.unwrap(), None, "torn batch member");
        assert_eq!(v.get(b"torn-y").await.unwrap(), None, "torn batch member");
        drop(v);

        // The positive control: the same two members under a header that
        // promises exactly them are a COMPLETE batch, and recovery applies it.
        // Without this, a scan that never reached those bytes would look
        // exactly like a gate that refused them.
        write_where_the_records_end(&batch(2));
        let v = VLog::open_with_max_segment(dir.path(), max_segment)
            .await
            .unwrap();
        assert_eq!(
            v.get(b"torn-x").await.unwrap().as_deref(),
            Some(b"1".as_slice()),
            "a complete batch must be applied"
        );
        assert_eq!(
            v.get(b"torn-y").await.unwrap().as_deref(),
            Some(b"2".as_slice()),
            "a complete batch must be applied"
        );
    }

    /// The shared committer's half of the cancellation contract.
    ///
    /// Cancelling an append can also cancel the ROTATION it triggered, after
    /// the new segment's file exists and before anything points at it. The
    /// next rotation picks the same id, and creating it must not fail with
    /// EEXIST: that would be a healthy store refusing every further write.
    ///
    /// Serial by nature, like every case that moves the process-wide model.
    #[tokio::test]
    #[ignore = "forces the process-wide durability model; run serially"]
    async fn a_cancelled_rotation_does_not_strand_the_segment_it_created() {
        use skeg_platform::durability::{self, DurabilityModel};
        use std::future::Future;
        let _model = crate::failpoint::DURABILITY_MODEL_LOCK.write().await;
        durability::set_durability_model_for_tests(DurabilityModel::DeviceGlobal);
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                durability::reset_durability_model_cache_for_tests();
            }
        }
        let _restore = Restore;

        let dir = TempDir::new().unwrap();
        let cap = 4096u64;
        let value = [7u8; 1600];
        {
            let vlog = VLog::open_with_max_segment(dir.path(), cap).await.unwrap();
            for key in [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()] {
                let mut pending = Box::pin(vlog.set(key, &value, Durability::Power));
                let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                assert!(pending.as_mut().poll(&mut cx).is_pending());
                // Queued, then abandoned: the bytes are still on their way.
                drop(pending);
            }
            vlog.set(b"kept", b"confirmed", Durability::Power)
                .await
                .unwrap();
            vlog.flush().await.unwrap();
        }
        for id in list_segments(dir.path()).unwrap() {
            let file = PlatformFile::open(&segment_path(dir.path(), id)).unwrap();
            let used = crate::segment::scan_file(&file, |_, _| {}).unwrap();
            assert!(
                used <= cap,
                "a cancelled caller's queued write overfilled segment {id}: {used} > {cap}"
            );
        }
        let reopened = VLog::open_with_max_segment(dir.path(), cap).await.unwrap();
        assert_eq!(
            reopened.get(b"kept").await.unwrap().as_deref(),
            Some(b"confirmed".as_slice()),
            "the write that was acknowledged must survive"
        );
    }

    /// An append that has been answered is no longer in flight, so its room
    /// is no longer reserved. Held past the ack instead, the caller's next
    /// append adds its own bytes to room the previous one had already used,
    /// crosses the cap, and rotates a segment that was not full - which makes
    /// the layout depend on how fast the committer's task is scheduled.
    #[tokio::test]
    async fn an_answered_append_leaves_nothing_reserved() {
        let dir = TempDir::new().unwrap();
        let vlog = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        let reserved = Arc::clone(&vlog.inner.active.borrow().reserved);
        for i in 0..8u32 {
            vlog.set(format!("k{i}").as_bytes(), &[3u8; 96], Durability::Kernel)
                .await
                .unwrap();
            assert_eq!(
                reserved.load(std::sync::atomic::Ordering::Acquire),
                0,
                "append {i} was answered with its own room still reserved"
            );
        }
        vlog.set_many(
            &[(b"b0".as_slice(), [4u8; 96].as_slice())],
            Durability::Kernel,
        )
        .await
        .unwrap();
        assert_eq!(
            reserved.load(std::sync::atomic::Ordering::Acquire),
            0,
            "an answered batch was left holding its room"
        );
    }

    #[tokio::test]
    async fn a_reservation_releases_its_own_bytes_and_no_one_elses() {
        // Settling the TOTAL would be wrong: one caller's error, or its
        // completion, would wipe out room another append was still holding, and
        // the segment would then look shorter than the record that followed.
        let dir = TempDir::new().unwrap();
        let vlog = VLog::open_with_max_segment(dir.path(), 1 << 20)
            .await
            .unwrap();
        let counter = Arc::clone(&vlog.inner.active.borrow().reserved);
        let outstanding = || counter.load(std::sync::atomic::Ordering::Acquire);
        let reserve = |bytes: u64| {
            counter.fetch_add(bytes, std::sync::atomic::Ordering::AcqRel);
            Reservation {
                counter: Arc::clone(&counter),
                bytes,
            }
        };
        let first = reserve(1024);
        let second = reserve(2048);
        assert_eq!(outstanding(), 3072);
        drop(first);
        assert_eq!(
            outstanding(),
            2048,
            "releasing one reservation must leave the other standing"
        );
        drop(second);
        assert_eq!(outstanding(), 0);
    }

    #[test]
    fn occupancy_cannot_pair_an_old_frontier_with_a_released_reservation() {
        use std::sync::atomic::Ordering;
        let frontier = AtomicU64::new(0);
        let reserved = AtomicU64::new(128);
        let occupied = occupied_bytes(&reserved, || {
            let observed = frontier.load(Ordering::Acquire);
            // Force the publisher's transition immediately after the reader
            // observes the old frontier, before the reader can continue.
            frontier.store(128, Ordering::Release);
            reserved.fetch_sub(128, Ordering::Release);
            observed
        });
        assert!(
            occupied >= 128,
            "128 occupied bytes disappeared: {occupied}"
        );
        assert_eq!(
            occupied_bytes(&reserved, || frontier.load(Ordering::Acquire)),
            128
        );
    }

    #[tokio::test]
    async fn concurrent_reservations_cannot_overfill_a_segment() {
        // What the reservation exists for, beside recovery: two appends that
        // each fit on their own must not both be admitted into room only one
        // of them has. The check reads the committer's frontier PLUS what is
        // still owed, so the second sees the first's bytes even though the
        // first has not been written yet.
        let dir = TempDir::new().unwrap();
        let segment = 4096u64;
        let vlog = VLog::open_with_max_segment(dir.path(), segment)
            .await
            .unwrap();
        // Each value is a bit under half the segment: two fit, three do not.
        let value = vec![b'v'; 1600];
        let first = vlog.set(b"a", &value, Durability::Relaxed);
        let second = vlog.set(b"b", &value, Durability::Relaxed);
        let third = vlog.set(b"c", &value, Durability::Relaxed);
        let (one, two, three) = tokio::join!(first, second, third);
        one.unwrap();
        two.unwrap();
        three.unwrap();
        vlog.flush().await.unwrap();

        // Whatever order they took, no segment holds more than it may.
        let segments = list_segments(dir.path()).unwrap();
        for id in &segments {
            let file = PlatformFile::open(&segment_path(dir.path(), *id)).unwrap();
            let used = crate::segment::scan_file(&file, |_, _| {}).unwrap();
            assert!(
                used <= segment,
                "segment {id} holds {used} bytes of a {segment}-byte cap"
            );
        }
        for key in [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()] {
            assert_eq!(
                vlog.get(key).await.unwrap().as_deref(),
                Some(value.as_slice()),
                "every write that was acknowledged must be readable"
            );
        }
    }

    #[tokio::test]
    async fn a_winning_tombstone_survives_an_older_value_met_later() {
        // The reason tombstones stay in the builder's table until the scan
        // ends. A delete wins the key, and an older value for that key lies
        // AFTER it in the log: dropping the tombstone when it is met would let
        // that record take the key back.
        let dir = TempDir::new().unwrap();
        let max_segment = (MAX_TRACKED_TAIL_BYTES as u64) + (64 << 20);
        {
            let v = VLog::open_with_max_segment(dir.path(), max_segment)
                .await
                .unwrap();
            v.set(b"grave", b"old", Durability::Kernel).await.unwrap();
            v.write_snapshot().await.unwrap();
            let base = v.inner.clock.get();
            // The delete is the newest record by timestamp...
            v.append_raw(
                b"grave",
                b"",
                RecordKind::Tombstone,
                base + 9,
                Durability::Kernel,
            )
            .await
            .unwrap();
            // ...and an older value for the same key comes after it on disk.
            v.append_raw(
                b"grave",
                b"older",
                RecordKind::Scalar,
                base + 2,
                Durability::Kernel,
            )
            .await
            .unwrap();
            make_the_tail_untrackable(&v).await;
            v.flush().await.unwrap();
        }
        let v = VLog::open_with_max_segment(dir.path(), max_segment)
            .await
            .unwrap();
        assert!(v.recovered_from().is_none(), "the fixture must fall back");
        assert_eq!(
            v.get(b"grave").await.unwrap(),
            None,
            "an older record met after the winning tombstone took the key back"
        );
    }

    // A synchronous window keeps every measured allocation on this thread.
    // Building the winners is outside it: resizing during the scan is a
    // separate cost from handing the completed table to the serving index.
    fn assert_recovery_handoff_allocates_no_second_table(dead_stride: usize) {
        const KEYS: usize = 20_000;
        let mut builder = RecoveryWinners::new(RECOVERY_META_SLOTS);
        for id in 0..KEYS {
            let key = (id as u128).to_le_bytes();
            let kind = if dead_stride != 0 && id % dead_stride == 0 {
                RecordKind::Tombstone
            } else {
                RecordKind::Scalar
            };
            let entry = IndexEntry {
                fingerprint: fingerprint(&key),
                segment_id: 0,
                _pad: 0,
                offset: (id * 128) as u32,
                size: 128,
            };
            builder.offer(&key, entry, id as u64, kind, &[]).unwrap();
        }
        let before = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        let index = std::hint::black_box(builder).finish(0);
        let peak = crate::counting_allocator::peak_bytes();
        let after = crate::counting_allocator::live_bytes();
        assert_eq!(
            peak, before,
            "handoff allocated above its starting live set: before={before}, peak={peak}, after={after}"
        );
        assert!(after <= before, "handoff retained additional storage");
        let expected = if dead_stride == 0 {
            KEYS
        } else {
            KEYS - KEYS.div_ceil(dead_stride)
        };
        assert_eq!(index.len(), expected);
        for id in 0..KEYS {
            let key = (id as u128).to_le_bytes();
            let found = index.get(&key);
            if dead_stride != 0 && id % dead_stride == 0 {
                assert!(found.is_none(), "deleted key {id} survived handoff");
            } else {
                let entry = found.expect("live winner survives handoff");
                assert_eq!(entry.offset, (id * 128) as u32);
                assert_eq!(entry._pad, 0, "recovery-only state escaped");
            }
        }
    }

    #[test]
    fn recovery_handoff_moves_an_all_live_table_without_a_second_allocation() {
        assert_recovery_handoff_allocates_no_second_table(0);
    }

    #[test]
    fn recovery_handoff_removes_tombstones_without_a_second_allocation() {
        assert_recovery_handoff_allocates_no_second_table(2);
    }

    #[test]
    fn recovery_handoff_of_an_all_deleted_table_allocates_nothing() {
        // Empty logical state does not promise zero resident capacity: retain
        // can leave the original buckets allocated. This test makes no RSS claim.
        assert_recovery_handoff_allocates_no_second_table(1);
    }

    #[tokio::test]
    async fn the_metadata_cache_changes_nothing_but_the_reads() {
        // The cache is an accelerator: disabled, tiny enough that every
        // position collides, or large enough to hold them all, the winners are
        // the same. Driven directly, because what varies is a size the public
        // path does not take.
        // Timestamps the table does not carry, so every comparison reads.
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.inner.clock.set(RECOVERY_CARRIED_TS_LIMIT);
        for round in 0..8u64 {
            for key in [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()] {
                v.set(key, &round.to_le_bytes(), Durability::Kernel)
                    .await
                    .unwrap();
            }
        }
        v.flush().await.unwrap();
        let borrowed = v.inner.read_segments.borrow();
        let segments: &[ReadSegment] = &borrowed;

        let mut answers = Vec::new();
        for slots in [0usize, 1, 4, 1 << 12] {
            let mut winners = RecoveryWinners::new(slots);
            for seg in segments {
                let id = seg.id;
                crate::segment::scan_file(&seg.file, |offset, rec| {
                    let entry = IndexEntry {
                        fingerprint: fingerprint(&rec.key),
                        segment_id: id,
                        _pad: 0,
                        offset: offset as u32,
                        size: padded_record_size(rec.key.len(), rec.value.len()) as u32,
                    };
                    winners
                        .offer(&rec.key, entry, rec.ts, rec.kind, segments)
                        .expect("every record is readable");
                })
                .unwrap();
            }
            let (reads, hits) = (winners.reads, winners.hits);
            let index = winners.finish(0);
            let mut keys: Vec<(Vec<u8>, IndexEntry)> = index
                .iter()
                .map(|(key, entry)| (key.to_vec(), *entry))
                .collect();
            keys.sort_by(|a, b| a.0.cmp(&b.0));
            answers.push((slots, reads, hits, keys));
        }
        let (_, _, _, expected) = &answers[0];
        for (slots, reads, hits, got) in &answers {
            assert_eq!(got, expected, "cache of {slots} slots changed the winners");
            assert_eq!(got.len(), 3, "three keys survive");
            if *slots == 0 {
                assert_eq!(*hits, 0, "a disabled cache cannot answer anything");
                assert!(
                    *reads > 0,
                    "without a cache every comparison has to read the record"
                );
            }
        }
        // And it has to earn its name: the cache that holds every position
        // answers the comparisons the disabled one had to read for.
        assert!(
            answers[3].1 < answers[0].1,
            "a cache that saves no read is not an accelerator: {} reads against {}",
            answers[3].1,
            answers[0].1
        );
    }

    #[tokio::test]
    async fn a_winner_that_cannot_be_reread_fails_the_open() {
        // The re-read is how two versions are compared. If it cannot be done,
        // recovery does not know which record wins - and an open that guessed
        // would publish the wrong one. It must fail instead, and never turn the
        // failure into "no record".
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"k", b"1", Durability::Kernel).await.unwrap();
        v.flush().await.unwrap();
        let borrowed = v.inner.read_segments.borrow();
        let segments: &[ReadSegment] = &borrowed;
        let mut winners = RecoveryWinners::new(0);
        let entry = IndexEntry {
            fingerprint: fingerprint(b"k"),
            segment_id: 0,
            _pad: 0,
            offset: 0,
            size: 128,
        };
        let beyond = RECOVERY_CARRIED_TS_LIMIT;
        winners
            .offer(b"k", entry, beyond + 10, RecordKind::Scalar, segments)
            .unwrap();
        // A second version of the same key, whose comparison needs the first
        // one back - from a segment that is not there.
        let elsewhere = IndexEntry {
            segment_id: 4242,
            ..entry
        };
        let mut winners_missing = RecoveryWinners::new(0);
        winners_missing
            .offer(b"k", elsewhere, beyond + 10, RecordKind::Scalar, segments)
            .unwrap();
        let outcome = winners_missing.offer(b"k", entry, beyond + 11, RecordKind::Scalar, segments);
        assert!(
            matches!(outcome, Err(Error::InvalidRecord { .. })),
            "a missing segment must be an error, not an absent record: {outcome:?}"
        );
    }

    #[tokio::test]
    async fn every_key_deleted_recovers_as_empty_through_the_fallback() {
        // Many keys, all deleted: the table holds a tombstone for each until
        // the end, and the index that comes out of it holds none of them.
        let dir = TempDir::new().unwrap();
        let keys = 5_000u64;
        let v = store_that_falls_back(dir.path(), async |v: &VLog| {
            for i in 0..keys {
                v.set(format!("k{i}").as_bytes(), b"v", Durability::Relaxed)
                    .await
                    .unwrap();
            }
            v.write_snapshot().await.unwrap();
            for i in 0..keys {
                assert!(
                    v.del(format!("k{i}").as_bytes(), Durability::Relaxed)
                        .await
                        .unwrap()
                );
            }
            make_the_tail_untrackable(v).await;
        })
        .await;
        assert!(v.recovered_from().is_none(), "the fixture must fall back");
        assert_eq!(v.len(), 1, "only the untrackable key is left");
        for i in (0..keys).step_by(97) {
            assert_eq!(
                v.get(format!("k{i}").as_bytes()).await.unwrap(),
                None,
                "key {i} must stay deleted"
            );
        }
    }

    #[tokio::test]
    async fn an_untrackable_snapshot_tail_falls_back_without_losing_timestamp_order() {
        // Timestamp ordering is a recovery invariant, not merely metadata for
        // reusing a derived cache. Crossing the tail-key tracking ceiling may
        // disable `RecoveredFrom`, but it must not make physical record order
        // authoritative again.
        let dir = TempDir::new().unwrap();
        let max_segment = (MAX_TRACKED_TAIL_BYTES as u64) + (16 << 20);
        {
            let v = VLog::open_with_max_segment(dir.path(), max_segment)
                .await
                .unwrap();
            v.set(b"subject", b"before", Durability::Kernel)
                .await
                .unwrap();
            v.write_snapshot().await.unwrap();

            let base = v.inner.clock.get();
            v.append_raw(
                b"subject",
                b"winner",
                RecordKind::Scalar,
                base + 2,
                Durability::Kernel,
            )
            .await
            .unwrap();

            // One unrelated key is enough to cross the bounded tail-key
            // budget. Its contents are deliberately repetitive so the test
            // allocates only the storage needed to exercise the real limit.
            let untrackable = vec![b'x'; MAX_TRACKED_TAIL_BYTES + 1];
            v.append_raw(
                &untrackable,
                b"",
                RecordKind::Scalar,
                base + 3,
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.append_raw(
                b"subject",
                b"loser",
                RecordKind::Scalar,
                base + 1,
                Durability::Kernel,
            )
            .await
            .unwrap();
            v.flush().await.unwrap();
        }

        let recovered = VLog::open_with_max_segment(dir.path(), max_segment)
            .await
            .unwrap();
        assert!(
            recovered.recovered_from().is_none(),
            "the tail is over the bound, so derived cache reuse must be disabled"
        );
        assert_eq!(
            recovered.get(b"subject").await.unwrap().as_deref(),
            Some(b"winner".as_slice()),
            "exceeding the tracking bound must fall back safely, not replay by position"
        );
    }

    #[tokio::test]
    async fn snapshot_does_not_cover_a_concurrent_set_before_it_reaches_the_index() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
            let (set, snapshot) = tokio::join!(
                v.set(b"subject", b"new-value", Durability::Kernel),
                v.write_snapshot(),
            );
            set.unwrap();
            snapshot.unwrap();
            v.flush().await.unwrap();
            assert_eq!(
                v.get(b"subject").await.unwrap().as_deref(),
                Some(b"new-value".as_slice()),
                "the acknowledged set must be visible before the simulated crash"
            );
        }

        let recovered = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        assert!(
            recovered.recovered_from().is_some(),
            "the fixture must exercise snapshot recovery"
        );
        assert_eq!(
            recovered.get(b"subject").await.unwrap().as_deref(),
            Some(b"new-value".as_slice()),
            "a snapshot must not skip a concurrent write absent from its index entries"
        );
    }

    /// An offset past the end of the segment must be clamped, never trusted:
    /// skipping past real records would silently drop keys.
    #[tokio::test]
    async fn snapshot_offset_past_end_does_not_drop_keys() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            for i in 0..200u32 {
                v.set(format!("k{i}").as_bytes(), b"v", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.write_snapshot().await.unwrap();
            v.flush().await.unwrap();
        }
        // Rewrite the snapshot with an absurd offset, keeping it otherwise valid.
        let snap = crate::snapshot::read(dir.path()).unwrap();
        crate::snapshot::write(dir.path(), snap.hwm, u64::MAX, snap.max_ts, &snap.entries).unwrap();

        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0..200u32 {
            assert!(
                v.get(format!("k{i}").as_bytes()).await.unwrap().is_some(),
                "k{i} lost: a bogus offset must be clamped, not obeyed"
            );
        }
    }

    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn test_get_not_found() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        assert!(v.get(b"missing").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_set_get_roundtrip() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"hello", b"world", Durability::Kernel).await.unwrap();
        assert_eq!(
            v.get(b"hello").await.unwrap().as_deref(),
            Some(b"world".as_slice())
        );
    }

    #[tokio::test]
    async fn test_overwrite_returns_latest() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"k", b"v1", Durability::Kernel).await.unwrap();
        v.set(b"k", b"v2", Durability::Kernel).await.unwrap();
        assert_eq!(
            v.get(b"k").await.unwrap().as_deref(),
            Some(b"v2".as_slice())
        );
    }

    #[tokio::test]
    async fn test_del_not_found_returns_false() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        assert!(!v.del(b"ghost", Durability::Kernel).await.unwrap());
    }

    #[tokio::test]
    async fn test_mget_mixed() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"a", b"1", Durability::Kernel).await.unwrap();
        v.set(b"b", b"2", Durability::Kernel).await.unwrap();
        let res = v
            .mget(&[b"a".as_slice(), b"missing", b"b".as_slice()])
            .await
            .unwrap();
        assert_eq!(res[0].as_deref(), Some(b"1".as_slice()));
        assert!(res[1].is_none());
        assert_eq!(res[2].as_deref(), Some(b"2".as_slice()));
    }

    // ── TenantView per-tenant cache attribution ───────────────────────────────

    #[tokio::test]
    async fn test_tenant_view_set_charges_tenant() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.tenant(7)
            .set(b"k", b"val", Durability::Kernel)
            .await
            .unwrap();
        assert!(
            v.tenant_cache_bytes(7) > 0,
            "write-through must charge tenant 7"
        );
        assert_eq!(v.tenant_cache_bytes(0), 0, "tenant 0 must hold nothing");
    }

    #[tokio::test]
    async fn test_bare_set_charges_tenant_zero() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"k", b"v", Durability::Kernel).await.unwrap();
        assert!(v.tenant_cache_bytes(0) > 0, "bare set charges tenant 0");
        assert_eq!(v.tenant_cache_bytes(7), 0);
    }

    #[tokio::test]
    async fn test_tenant_view_two_tenants_isolated_accounting() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.tenant(7)
            .set(b"a", b"x", Durability::Kernel)
            .await
            .unwrap();
        v.tenant(9)
            .set(b"b", b"yy", Durability::Kernel)
            .await
            .unwrap();
        let b7 = v.tenant_cache_bytes(7);
        let b9 = v.tenant_cache_bytes(9);
        assert!(b7 > 0 && b9 > 0);
        assert!(b9 > b7, "tenant 9 wrote a larger value, charged more");
        assert_eq!(v.tenant_cache_bytes(0), 0);
    }

    #[tokio::test]
    async fn test_tenant_view_del_releases_tenant() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.tenant(7)
            .set(b"k", b"v", Durability::Kernel)
            .await
            .unwrap();
        assert!(v.tenant_cache_bytes(7) > 0);
        assert!(v.tenant(7).del(b"k", Durability::Kernel).await.unwrap());
        assert_eq!(
            v.tenant_cache_bytes(7),
            0,
            "del releases the tenant's bytes"
        );
    }

    #[tokio::test]
    async fn test_tenant_view_read_path_charges_tenant() {
        // After reopen the cache is cold; a get must charge the read value to the
        // querying tenant, not tenant 0.
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.tenant(7)
                .set(b"k", b"val", Durability::Kernel)
                .await
                .unwrap();
            v.write_snapshot().await.unwrap();
            v.flush().await.unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(v.tenant_cache_bytes(7), 0, "cold cache after reopen");
        assert_eq!(
            v.tenant(7).get(b"k").await.unwrap().as_deref(),
            Some(b"val".as_slice())
        );
        assert!(
            v.tenant_cache_bytes(7) > 0,
            "read-path cache insert must charge the querying tenant"
        );
        assert_eq!(v.tenant_cache_bytes(0), 0);
    }

    // ── Per-tenant disk_bytes tracking ────────────────────────────────────────

    /// A scoped key: tenant id (16B LE) prefix + raw key, matching how the
    /// RESP3 handler scopes keys. `tenant_from_key` recovers the tenant.
    fn scoped(tenant: u128, raw: &[u8]) -> Vec<u8> {
        let mut k = tenant.to_le_bytes().to_vec();
        k.extend_from_slice(raw);
        k
    }

    #[tokio::test]
    async fn test_disk_set_tracks_per_tenant() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        let k = scoped(7, b"a");
        v.set(&k, b"val", Durability::Kernel).await.unwrap();
        assert_eq!(
            v.tenant_disk_bytes(7),
            padded_record_size(k.len(), 3) as u64
        );
        assert_eq!(v.tenant_disk_bytes(9), 0, "other tenant uncharged");
    }

    #[tokio::test]
    async fn test_disk_overwrite_replaces_not_adds() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        let k = scoped(7, b"a");
        v.set(&k, b"x", Durability::Kernel).await.unwrap();
        let small = v.tenant_disk_bytes(7);
        let big = vec![0u8; 200];
        v.set(&k, &big, Durability::Kernel).await.unwrap();
        assert_eq!(
            v.tenant_disk_bytes(7),
            padded_record_size(k.len(), 200) as u64,
            "overwrite replaces the charge, not adds"
        );
        assert!(v.tenant_disk_bytes(7) > small);
    }

    #[tokio::test]
    async fn test_disk_del_releases() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        let k = scoped(7, b"a");
        v.set(&k, b"v", Durability::Kernel).await.unwrap();
        assert!(v.tenant_disk_bytes(7) > 0);
        assert!(v.del(&k, Durability::Kernel).await.unwrap());
        assert_eq!(v.tenant_disk_bytes(7), 0, "del releases disk bytes");
    }

    /// One writer's `set_scoped`: check the limit, apply the delta, both
    /// under the SAME reservation.
    async fn write_one(v: &VLog, tenant: u128, limit: u64, id: u8, size: usize) -> Result<()> {
        let key = scoped(tenant, &[id]);
        v.tenant(tenant)
            .with_disk_limit(Some(limit))
            .set(&key, &vec![0u8; size], Durability::Kernel)
            .await
    }

    /// The race this guards against: if `set_scoped` read
    /// `tenant_disk_bytes`, evaluated the projected total, and only
    /// afterwards - past an `.await` on the actual write - applied it to the
    /// counter, two concurrent writers of the SAME tenant (different keys, so
    /// neither's `old_disk` masks the other) could each read the total BEFORE
    /// either had written, each pass their own check, and both proceed: 8
    /// concurrent 4 KiB writes against a 1.5-unit budget, 8/8 admitted, final
    /// total 5.3x the limit.
    ///
    /// The check and the counter update are one atomic step (no
    /// `.await` between them, under the `tenant_disk` mutex), so this bound is
    /// exact, not a margin: nothing concurrent can ever push the tenant's
    /// live bytes past its limit, full stop - not "limit plus one in-flight
    /// blob".
    #[tokio::test]
    async fn n_concurrent_writers_of_one_tenant_never_land_the_counter_past_the_limit() {
        const T: u128 = 0x2A2A;
        const N: u8 = 8;
        const UNIT_PAYLOAD: usize = 4096;
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();

        // Probe: what does one write of this size cost, exactly? Then undo
        // it, so the concurrent run below starts from a clean, known
        // baseline instead of guessing padding.
        let probe_key = scoped(T, &[255]);
        v.set(&probe_key, &vec![0u8; UNIT_PAYLOAD], Durability::Kernel)
            .await
            .unwrap();
        let unit = v.tenant_disk_bytes(T);
        assert!(v.del(&probe_key, Durability::Kernel).await.unwrap());
        assert_eq!(v.tenant_disk_bytes(T), 0);

        // Room for 1.5 units: at most one of the N concurrent writers can
        // land, ever.
        let limit = unit + unit / 2;

        let futs: Vec<_> = (0..N)
            .map(|id| write_one(&v, T, limit, id, UNIT_PAYLOAD))
            .collect();
        let results = futures_util::future::join_all(futs).await;

        let admitted = results.iter().filter(|r| r.is_ok()).count();
        let refused = results.iter().filter(|r| r.is_err()).count();
        assert_eq!(admitted + refused, N as usize);
        assert!(
            admitted <= 1,
            "a 1.5-unit budget must admit at most ONE {unit}-byte writer, \
             admitted {admitted} of {N}"
        );

        let total = v.tenant_disk_bytes(T);
        assert!(
            total <= limit,
            "the tenant's live bytes ({total}) must never exceed its own \
             limit ({limit}) no matter how many writers race for it"
        );
        assert_eq!(
            total,
            admitted as u64 * unit,
            "the counter must equal exactly what was actually admitted - no \
             drift from refused writers, no double counting from the race"
        );
    }

    #[tokio::test]
    async fn test_disk_recovered_on_reopen() {
        let dir = TempDir::new().unwrap();
        let k1 = scoped(7, b"a");
        let k2 = scoped(7, b"b");
        let total;
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(&k1, b"xx", Durability::Kernel).await.unwrap();
            v.set(&k2, b"yyyy", Durability::Kernel).await.unwrap();
            total = v.tenant_disk_bytes(7);
            v.write_snapshot().await.unwrap();
            v.flush().await.unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        assert!(total > 0);
        assert_eq!(
            v.tenant_disk_bytes(7),
            total,
            "per-tenant disk rebuilt from the recovered index"
        );
    }

    #[tokio::test]
    async fn test_len_and_is_empty() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        assert!(v.is_empty());
        v.set(b"k1", b"v1", Durability::Kernel).await.unwrap();
        v.set(b"k2", b"v2", Durability::Kernel).await.unwrap();
        assert_eq!(v.len(), 2);
        v.del(b"k1", Durability::Kernel).await.unwrap();
        assert_eq!(v.len(), 1);
    }

    #[tokio::test]
    async fn write_seq_advances_on_writes_only_and_survives_reopen() {
        let dir = TempDir::new().unwrap();
        let after_del;
        {
            let v = VLog::open(dir.path()).await.unwrap();
            let s0 = v.write_seq();
            v.set(b"k1", b"v1", Durability::Kernel).await.unwrap();
            let s1 = v.write_seq();
            assert!(s1 > s0, "SET must advance write_seq");
            // A read leaves it untouched.
            v.get(b"k1").await.unwrap();
            assert_eq!(v.write_seq(), s1, "a read must not advance write_seq");
            v.del(b"k1", Durability::Kernel).await.unwrap();
            after_del = v.write_seq();
            assert!(after_del > s1, "DEL must advance write_seq");
            v.write_snapshot().await.unwrap();
            v.flush().await.unwrap();
        }
        // Reopen: the sequence resumes past the last write, never resets to 0.
        let v = VLog::open(dir.path()).await.unwrap();
        assert!(
            v.write_seq() >= after_del,
            "write_seq must not reset across reopen"
        );
    }

    #[tokio::test]
    async fn write_seq_counts_effective_writes_exactly() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        let base = v.write_seq();
        // N distinct SETs advance by exactly N.
        for i in 0u32..5 {
            v.set(format!("k{i}").as_bytes(), b"v", Durability::Kernel)
                .await
                .unwrap();
        }
        assert_eq!(v.write_seq(), base + 5, "5 SETs advance by exactly 5");
        // Overwriting an existing key is still a write.
        v.set(b"k0", b"v2", Durability::Kernel).await.unwrap();
        assert_eq!(v.write_seq(), base + 6, "overwrite advances");
        // DEL of a missing key is a no-op: it must not advance.
        let before = v.write_seq();
        assert!(!v.del(b"absent", Durability::Kernel).await.unwrap());
        assert_eq!(
            v.write_seq(),
            before,
            "DEL of a missing key must not advance"
        );
        // DEL of a present key advances by exactly one.
        assert!(v.del(b"k0", Durability::Kernel).await.unwrap());
        assert_eq!(
            v.write_seq(),
            before + 1,
            "DEL of a present key advances by one"
        );
    }

    #[tokio::test]
    async fn keys_lists_every_live_key_and_no_dead_ones() {
        use std::collections::BTreeSet;
        let dir = TempDir::new().unwrap();
        let after_reopen;
        {
            let v = VLog::open(dir.path()).await.unwrap();
            assert!(v.keys().is_empty(), "empty store has no keys");
            v.set(b"a", b"1", Durability::Kernel).await.unwrap();
            v.set(b"b", b"2", Durability::Kernel).await.unwrap();
            v.set(b"c", b"3", Durability::Kernel).await.unwrap();
            // Overwrite must not duplicate the key.
            v.set(b"a", b"1b", Durability::Kernel).await.unwrap();
            // Delete must drop the key from the listing.
            v.del(b"b", Durability::Kernel).await.unwrap();

            let got: BTreeSet<Vec<u8>> = v.keys().into_iter().collect();
            let want: BTreeSet<Vec<u8>> = [b"a".to_vec(), b"c".to_vec()].into_iter().collect();
            assert_eq!(got, want, "keys = live set, order-agnostic");
            assert_eq!(v.keys().len(), v.len(), "keys count matches len()");
            assert_eq!(v.keys().len(), 2);

            v.write_snapshot().await.unwrap();
            v.flush().await.unwrap();
            after_reopen = got;
        }
        // Keys survive a reopen (recovered from the index).
        let v = VLog::open(dir.path()).await.unwrap();
        let got: std::collections::BTreeSet<Vec<u8>> = v.keys().into_iter().collect();
        assert_eq!(got, after_reopen, "keys recovered on reopen");
    }

    /// Windows resumed at their `next` visit every live key once, whatever
    /// the window's records, bytes and reads, across segments, with dead
    /// records and tombstones among them.
    #[tokio::test]
    async fn key_windows_walk_the_live_set_once() {
        use std::collections::BTreeSet;
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        let empty = v
            .key_window(KeyCursor::START, 4, 1 << 10, 1 << 10, |_| panic!("no keys"))
            .unwrap();
        assert_eq!((empty.next, empty.need), (None, None));
        for i in 0u32..37 {
            v.set(format!("key-{i:03}").as_bytes(), b"v", Durability::Kernel)
                .await
                .unwrap();
        }
        for i in (0u32..37).step_by(5) {
            v.set(
                format!("key-{i:03}").as_bytes(),
                b"again",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        v.del(b"key-001", Durability::Kernel).await.unwrap();
        assert!(
            v.inner.read_segments.borrow().len() > 1,
            "the walk crosses segments"
        );
        let live: BTreeSet<Vec<u8>> = v.keys().into_iter().collect();
        for (records, bytes, read) in [
            (1, 1 << 10, 1 << 10),
            (4, 1 << 10, 128),
            (36, 1 << 10, 1 << 20),
            (100, 1 << 10, 4096),
            (100, 7, 1 << 10),
            (100, 16, 200),
            (3, 15, 128),
        ] {
            let (mut at, mut seen, mut revision) = (KeyCursor::START, Vec::new(), None);
            loop {
                let w = v
                    .key_window(at, records, bytes, read, |k| seen.push(k.to_vec()))
                    .unwrap();
                assert!(
                    revision.is_none_or(|r| r == w.revision),
                    "one revision for one walk"
                );
                revision = Some(w.revision);
                let Some(next) = w.next else { break };
                assert!(
                    next >= at,
                    "({records}, {bytes}, {read}): back from {at:?} to {next:?}"
                );
                assert!(
                    w.need.is_none() && next > at,
                    "({records}, {bytes}, {read}): no progress short of the end: {w:?}"
                );
                at = next;
            }
            assert_eq!(
                seen.len(),
                live.len(),
                "({records}, {bytes}, {read}): each key once"
            );
            assert_eq!(
                seen.into_iter().collect::<BTreeSet<_>>(),
                live,
                "({records}, {bytes}, {read})"
            );
        }
        // A key wider than the window's bytes, a record wider than the read:
        // nothing taken short of the end, and what it needs. Records no key
        // points to before it are passed.
        let w = v
            .key_window(KeyCursor::START, 10, 3, 1 << 10, |_| {
                panic!("a key over the window's bytes")
            })
            .unwrap();
        assert!(w.next.is_some() && w.need == Some(7), "{w:?}");
        let w = v
            .key_window(KeyCursor::START, 10, 1 << 10, 20, |_| {
                panic!("a record over the read")
            })
            .unwrap();
        assert!(
            w.next == Some(KeyCursor::START) && w.need.is_some_and(|n| n > 20),
            "{w:?}"
        );
        // A write moves the revision: the walk it began is not continued.
        let before = v
            .key_window(KeyCursor::START, 1, 1 << 10, 1 << 10, |_| {})
            .unwrap()
            .revision;
        v.set(b"another", b"v", Durability::Kernel).await.unwrap();
        assert_ne!(
            v.key_window(KeyCursor::START, 1, 1 << 10, 1 << 10, |_| {})
                .unwrap()
                .revision,
            before
        );
    }

    /// A record the walk cannot read - a checksum, a kind, a length, a file
    /// cut short, a record zeroed whole - is an error, not the end of its
    /// segment: the live keys after it are never silently left out, and one
    /// after the last live key is not taken for the end either. The zeros
    /// past the last record, the segment's preallocation, end it.
    #[tokio::test]
    async fn a_record_the_key_walk_cannot_read_is_an_error() {
        use std::os::unix::fs::FileExt as _;
        // `[dead, last, gone]`: a dead record before live keys, the last live
        // key's, and a dead record after it.
        async fn store(dir: &std::path::Path) -> (VLog, std::path::PathBuf, [u64; 3]) {
            let v = VLog::open(dir).await.unwrap();
            v.set(b"before", b"v", Durability::Kernel).await.unwrap();
            v.set(b"dead", b"first", Durability::Kernel).await.unwrap();
            let dead = v
                .inner
                .index
                .borrow()
                .get(b"dead")
                .map(|e| (e.segment_id, u64::from(e.offset)))
                .unwrap();
            v.set(b"dead", b"second", Durability::Kernel).await.unwrap();
            for i in 0..5 {
                v.set(format!("after-{i}").as_bytes(), b"v", Durability::Kernel)
                    .await
                    .unwrap();
            }
            let last = v
                .inner
                .index
                .borrow()
                .get(b"after-4")
                .map(|e| u64::from(e.offset))
                .unwrap();
            v.set(b"gone", b"v", Durability::Kernel).await.unwrap();
            let gone = v
                .inner
                .index
                .borrow()
                .get(b"gone")
                .map(|e| u64::from(e.offset))
                .unwrap();
            v.del(b"gone", Durability::Kernel).await.unwrap();
            v.flush().await.unwrap();
            assert!(
                v.inner
                    .read_segments
                    .borrow()
                    .iter()
                    .all(|s| s.id == dead.0),
                "one segment"
            );
            (
                v,
                crate::segment::segment_path(dir, dead.0),
                [dead.1, last, gone],
            )
        }
        fn walk(v: &VLog) -> std::io::Result<Vec<Vec<u8>>> {
            let (mut at, mut seen) = (KeyCursor::START, Vec::new());
            loop {
                let w = v.key_window(at, 2, 1 << 10, 1 << 10, |k| seen.push(k.to_vec()))?;
                let Some(next) = w.next else { return Ok(seen) };
                at = next;
            }
        }
        type Fault = fn(&std::fs::File, [u64; 3]);
        let faults: [(&str, Fault); 6] = [
            ("crc", |f, [dead, ..]| {
                f.write_all_at(b"X", dead + crate::record::HEADER_SIZE as u64 + 4)
                    .unwrap()
            }),
            // Zeroed whole, it reads as the preallocation: the keys after it
            // are what the walk is short of.
            ("zeroed", |f, [dead, ..]| {
                f.write_all_at(&[0; 128], dead).unwrap()
            }),
            ("kind", |f, [dead, ..]| {
                f.write_all_at(&[0xee], dead + 20).unwrap()
            }),
            ("length", |f, [dead, ..]| {
                f.write_all_at(&u32::MAX.to_le_bytes(), dead + 12).unwrap()
            }),
            ("cut", |f, [_, last, _]| {
                f.set_len(last + crate::record::HEADER_SIZE as u64 + 2)
                    .unwrap()
            }),
            // No live key after it: nothing is short, the record is unreadable.
            ("crc-after-the-last-key", |f, [.., gone]| {
                f.write_all_at(b"X", gone + crate::record::HEADER_SIZE as u64 + 4)
                    .unwrap()
            }),
        ];
        for (what, fault) in faults {
            let dir = TempDir::new().unwrap();
            let (v, path, at) = store(dir.path()).await;
            assert_eq!(
                walk(&v).unwrap().len(),
                7,
                "{what}: the walk before the fault"
            );
            fault(
                &std::fs::OpenOptions::new().write(true).open(&path).unwrap(),
                at,
            );
            match walk(&v) {
                Err(_) => {}
                Ok(seen) => panic!(
                    "{what}: a walk ended clean past a record it could not read, {} keys: {seen:?}",
                    seen.len()
                ),
            }
        }
        // Zeros past the last record end the walk, however many.
        let dir = TempDir::new().unwrap();
        let (v, path, _) = store(dir.path()).await;
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(f.metadata().unwrap().len() + (3 << 20)).unwrap();
        assert_eq!(walk(&v).unwrap().len(), 7, "the zeros past the last record");
    }

    /// The cost of a whole walk in windows of 256 at 1× and 10× the keys:
    /// the records read, against the keys. A walk reads each record once.
    #[tokio::test]
    #[ignore = "cost measure of a walk in key windows: cargo test -p skeg-core --lib vlog::tests::key_window_walk_cost -- --exact --include-ignored --nocapture"]
    async fn key_window_walk_cost() {
        let mut runs = Vec::new();
        for keys in [20_000u32, 200_000] {
            let dir = TempDir::new().unwrap();
            let v = VLog::open(dir.path()).await.unwrap();
            for i in 0..keys {
                v.set(format!("key-{i:08}").as_bytes(), b"v", Durability::Kernel)
                    .await
                    .unwrap();
            }
            let records = v.inner.index.borrow().len() as u64;
            let (mut at, mut windows, mut scanned, mut seen) = (KeyCursor::START, 0u64, 0u64, 0u64);
            let started = std::time::Instant::now();
            loop {
                let w = v
                    .key_window(at, 256, 1 << 20, 256 << 10, |_| seen += 1)
                    .unwrap();
                windows += 1;
                scanned += w.scanned;
                let Some(next) = w.next else { break };
                at = next;
            }
            println!(
                "KEY-WINDOW-COST keys={keys} windows={windows} visits={scanned} records={records} elapsed_ms={}",
                started.elapsed().as_millis()
            );
            assert_eq!(seen, u64::from(keys));
            runs.push(scanned);
        }
        assert_eq!(runs, [20_000, 200_000], "a walk reads each record once");
    }

    #[test]
    fn a_window_takes_within_its_records_and_bytes() {
        assert_eq!(window_take(0, 0, 5, 1, 5), Some(5));
        assert_eq!(window_take(1, 5, 1, 1, 100), None, "records full");
        assert_eq!(window_take(0, 0, 6, 1, 5), None, "bytes over");
        assert_eq!(
            window_take(2, 10, 0, 3, 10),
            Some(10),
            "an empty key at the edge"
        );
        assert_eq!(
            window_take(0, usize::MAX, 1, 3, usize::MAX),
            None,
            "overflow"
        );
    }

    #[tokio::test]
    async fn for_each_key_streams_the_same_live_set_as_keys() {
        use std::collections::BTreeSet;
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        // Empty store: f is never called.
        let mut calls = 0usize;
        v.for_each_key(|_| calls += 1);
        assert_eq!(calls, 0, "no keys, no calls");

        for i in 0u32..20 {
            v.set(format!("k{i}").as_bytes(), b"v", Durability::Kernel)
                .await
                .unwrap();
        }
        v.del(b"k0", Durability::Kernel).await.unwrap();

        // for_each_key visits exactly the live set, once each.
        let mut streamed: Vec<Vec<u8>> = Vec::new();
        v.for_each_key(|k| streamed.push(k.to_vec()));
        assert_eq!(streamed.len(), v.len(), "one call per live key");
        let streamed: BTreeSet<Vec<u8>> = streamed.into_iter().collect();
        let via_keys: BTreeSet<Vec<u8>> = v.keys().into_iter().collect();
        assert_eq!(
            streamed, via_keys,
            "for_each_key sees the same set as keys()"
        );
        assert!(
            !streamed.contains(b"k0".as_slice()),
            "deleted key not streamed"
        );
    }

    #[tokio::test]
    async fn test_crash_recovery_full_scan() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            for i in 0u64..10 {
                v.set(
                    format!("k{i}").as_bytes(),
                    format!("v{i}").as_bytes(),
                    Durability::Kernel,
                )
                .await
                .unwrap();
            }
        }
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0u64..10 {
            let val = v.get(format!("k{i}").as_bytes()).await.unwrap();
            assert_eq!(val.as_deref(), Some(format!("v{i}").as_bytes()));
        }
    }

    #[tokio::test]
    async fn test_tombstone_hides_key() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(b"k", b"v", Durability::Kernel).await.unwrap();
            v.del(b"k", Durability::Kernel).await.unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(v.get(b"k").await.unwrap(), None);
    }

    #[tokio::test]
    async fn test_crash_mid_record() {
        use std::io::Write as _;
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(b"good", b"data", Durability::Kernel).await.unwrap();
            v.flush().await.unwrap();
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(crate::segment::segment_path(dir.path(), 0))
                .unwrap();
            f.write_all(&[0xDE, 0xAD]).unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(
            v.get(b"good").await.unwrap().as_deref(),
            Some(b"data".as_slice())
        );
        assert_eq!(v.len(), 1);
    }

    /// Concatenate every segment `.seg` file's raw bytes - what a verbatim
    /// backup of the data dir would capture.
    fn raw_disk_bytes(dir: &std::path::Path) -> Vec<u8> {
        let mut all = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "seg") {
                all.extend(std::fs::read(&path).unwrap());
            }
        }
        all
    }

    #[tokio::test]
    async fn append_creates_accumulates_and_survives_reopen() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            // Absent key: append creates it, returns its length.
            assert_eq!(v.append(b"k", b"ab", Durability::Kernel).await.unwrap(), 2);
            assert_eq!(
                v.get(b"k").await.unwrap().as_deref(),
                Some(b"ab".as_slice())
            );
            // Subsequent appends accumulate; the return is the new length.
            assert_eq!(v.append(b"k", b"cd", Durability::Kernel).await.unwrap(), 4);
            assert_eq!(v.append(b"k", b"e", Durability::Kernel).await.unwrap(), 5);
            assert_eq!(
                v.get(b"k").await.unwrap().as_deref(),
                Some(b"abcde".as_slice())
            );
            v.flush().await.unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(
            v.get(b"k").await.unwrap().as_deref(),
            Some(b"abcde".as_slice())
        );
    }

    #[tokio::test]
    async fn concurrent_same_key_appends_lose_nothing() {
        // Without the key's stripe, interleaved read-modify-write would drop
        // deltas. Fire many single-byte appends at one key concurrently and
        // assert every byte lands (order-agnostic).
        let dir = TempDir::new().unwrap();
        let v = std::rc::Rc::new(VLog::open(dir.path()).await.unwrap());
        let n = 200u32;
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let mut handles = Vec::new();
                for _ in 0..n {
                    let v = v.clone();
                    handles.push(tokio::task::spawn_local(async move {
                        v.append(b"log", b"x", Durability::Relaxed).await.unwrap();
                    }));
                }
                for h in handles {
                    h.await.unwrap();
                }
            })
            .await;
        let got = v.get(b"log").await.unwrap().unwrap();
        assert_eq!(got.len(), n as usize, "every concurrent append survived");
        assert!(got.iter().all(|&b| b == b'x'));
    }

    #[tokio::test]
    async fn set_many_writes_all_pairs_and_survives_reopen() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(b"pre", b"0", Durability::Kernel).await.unwrap();
            v.set_many(
                &[
                    (b"a".as_slice(), b"1".as_slice()),
                    (b"b", b"2"),
                    (b"c", b"3"),
                    // Duplicate key in the batch: last write wins.
                    (b"a", b"1b"),
                ],
                Durability::Kernel,
            )
            .await
            .unwrap();
            assert_eq!(v.len(), 4, "pre + a,b,c (a deduped)");
            assert_eq!(
                v.get(b"a").await.unwrap().as_deref(),
                Some(b"1b".as_slice())
            );
            assert_eq!(v.get(b"b").await.unwrap().as_deref(), Some(b"2".as_slice()));
            v.flush().await.unwrap();
        }
        // A complete batch is fully present after a reopen (recovery applies it).
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(v.len(), 4);
        assert_eq!(
            v.get(b"pre").await.unwrap().as_deref(),
            Some(b"0".as_slice())
        );
        assert_eq!(
            v.get(b"a").await.unwrap().as_deref(),
            Some(b"1b".as_slice())
        );
        assert_eq!(v.get(b"b").await.unwrap().as_deref(), Some(b"2".as_slice()));
        assert_eq!(v.get(b"c").await.unwrap().as_deref(), Some(b"3".as_slice()));
    }

    // ── MSET disk quota ──────

    /// A batch whose SUM would cross the tenant's limit writes NONE of its
    /// members - `set_many`'s own all-or-nothing contract, extended to the
    /// disk quota rather than stopped short of it.
    #[tokio::test]
    async fn set_many_all_or_nothing_when_the_batch_would_exceed_the_limit() {
        const T: u128 = 0x2222;
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();

        // Probe: what does ONE of these pairs cost? Then undo it.
        let ka = scoped(T, b"a");
        v.set(&ka, b"xxxx", Durability::Kernel).await.unwrap();
        let unit = v.tenant_disk_bytes(T);
        assert!(v.del(&ka, Durability::Kernel).await.unwrap());
        assert_eq!(v.tenant_disk_bytes(T), 0);

        // Room for 1.5 units; the batch below asks for 2.
        let limit = unit + unit / 2;
        let kb = scoped(T, b"b");
        let err = v
            .set_many_with_disk_limit(
                &[(ka.as_slice(), b"xxxx"), (kb.as_slice(), b"xxxx")],
                Durability::Kernel,
                T,
                Some(limit),
            )
            .await
            .expect_err("a batch whose sum exceeds the limit must be refused");
        assert!(matches!(err, Error::DiskQuota));

        assert_eq!(
            v.tenant_disk_bytes(T),
            0,
            "a refused batch must not move the counter"
        );
        assert_eq!(v.get(&ka).await.unwrap(), None, "neither key was written");
        assert_eq!(v.get(&kb).await.unwrap(), None, "neither key was written");
    }

    /// A batch that fits is admitted whole, and the counter equals exactly
    /// the sum of what it wrote.
    #[tokio::test]
    async fn set_many_admits_and_charges_a_batch_that_fits() {
        const T: u128 = 0x2223;
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        let ka = scoped(T, b"a");
        let kb = scoped(T, b"b");

        v.set_many_with_disk_limit(
            &[(ka.as_slice(), b"xxxx"), (kb.as_slice(), b"xxxx")],
            Durability::Kernel,
            T,
            Some(1 << 20),
        )
        .await
        .unwrap();

        assert_eq!(
            v.get(&ka).await.unwrap().as_deref(),
            Some(b"xxxx".as_slice())
        );
        assert_eq!(
            v.get(&kb).await.unwrap().as_deref(),
            Some(b"xxxx".as_slice())
        );
        let total = v.tenant_disk_bytes(T);
        assert!(total > 0);

        // Charged exactly: deleting both keys releases the whole total.
        assert!(v.del(&ka, Durability::Kernel).await.unwrap());
        assert!(v.del(&kb, Durability::Kernel).await.unwrap());
        assert_eq!(v.tenant_disk_bytes(T), 0);
        let _ = total;
    }

    /// The reservation the batch's sum takes is refunded exactly if the
    /// physical write then fails - here, a batch built to exceed the (tiny)
    /// segment size, which fails AFTER the reservation and BEFORE anything
    /// is durable.
    #[tokio::test]
    async fn set_many_refunds_its_reservation_when_the_write_itself_fails() {
        const T: u128 = 0x2224;
        let dir = TempDir::new().unwrap();
        // A segment far too small for the batch below: the reservation
        // passes (the limit is generous), but `set_many` itself refuses the
        // batch as "exceeds one segment" before writing anything.
        let v = VLog::open_with_max_segment(dir.path(), 128).await.unwrap();
        let ka = scoped(T, b"a");
        let kb = scoped(T, b"b");
        let big = vec![0u8; 200];

        let before = v.tenant_disk_bytes(T);
        let err = v
            .set_many_with_disk_limit(
                &[
                    (ka.as_slice(), big.as_slice()),
                    (kb.as_slice(), big.as_slice()),
                ],
                Durability::Kernel,
                T,
                Some(1 << 20),
            )
            .await
            .expect_err("a batch bigger than one segment must be refused");
        assert!(matches!(err, Error::InvalidRecord { .. }));
        assert_eq!(
            v.tenant_disk_bytes(T),
            before,
            "a batch whose reservation passed but whose write then failed \
             must refund exactly what it reserved"
        );
    }

    /// The reservation is atomic with `set_scoped`'s: both go through the
    /// same `tenant_disk` critical section, so a plain `SET` racing an `MSET`
    /// batch for the same tenant's headroom cannot see stale room either.
    #[tokio::test]
    async fn set_many_and_set_scoped_reserve_against_the_same_atomic_counter() {
        const T: u128 = 0x2225;
        const N: u8 = 8;
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();

        let probe = scoped(T, &[254]);
        v.set(&probe, b"xxxx", Durability::Kernel).await.unwrap();
        let unit = v.tenant_disk_bytes(T);
        assert!(v.del(&probe, Durability::Kernel).await.unwrap());
        assert_eq!(v.tenant_disk_bytes(T), 0);

        let limit = unit + unit / 2; // room for 1.5 units
        let futs: Vec<_> = (0..N)
            .map(|id| {
                let key = scoped(T, &[id]);
                let v = v.clone();
                async move {
                    v.set_many_with_disk_limit(
                        &[(key.as_slice(), b"xxxx")],
                        Durability::Kernel,
                        T,
                        Some(limit),
                    )
                    .await
                }
            })
            .collect();
        let results = futures_util::future::join_all(futs).await;
        let admitted = results.iter().filter(|r| r.is_ok()).count();
        assert!(
            admitted <= 1,
            "a 1.5-unit budget must admit at most one {unit}-byte batch, admitted {admitted}"
        );
        assert!(v.tenant_disk_bytes(T) <= limit);
        assert_eq!(v.tenant_disk_bytes(T), admitted as u64 * unit);
    }

    #[tokio::test]
    async fn torn_batch_is_dropped_whole_on_recovery() {
        use crate::record::encode_record;
        use crate::segment::segment_path;

        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(b"survivor", b"ok", Durability::Kernel).await.unwrap();
            v.flush().await.unwrap();
        }
        // Simulate a crash mid-`set_many`: a `BatchBegin(3)` header but only two
        // members reach disk before the tear. Append them raw to the segment.
        {
            let mut blob = encode_record(b"", &3u32.to_le_bytes(), RecordKind::BatchBegin, 100);
            blob.extend_from_slice(&encode_record(b"x", b"1", RecordKind::Scalar, 101));
            blob.extend_from_slice(&encode_record(b"y", b"2", RecordKind::Scalar, 102));
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(segment_path(dir.path(), 0))
                .unwrap();
            f.write_all(&blob).unwrap();
            f.sync_all().unwrap();
        }
        // Recovery must drop the incomplete batch WHOLE: neither member appears,
        // and the pre-batch survivor is untouched.
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(
            v.get(b"survivor").await.unwrap().as_deref(),
            Some(b"ok".as_slice())
        );
        assert_eq!(
            v.get(b"x").await.unwrap(),
            None,
            "torn batch member x must not survive"
        );
        assert_eq!(
            v.get(b"y").await.unwrap(),
            None,
            "torn batch member y must not survive"
        );
        assert_eq!(v.len(), 1, "only the survivor");
    }

    /// Segment ids currently open, for a test that has to name one.
    fn segment_ids(v: &VLog) -> Vec<u16> {
        let mut ids: Vec<u16> = v
            .inner
            .read_segments
            .borrow()
            .iter()
            .map(|s| s.id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// The open file of segment `id`, so a test can arm a failpoint keyed on
    /// it.
    fn segment_file_of(v: &VLog, id: u16) -> Arc<PlatformFile> {
        let segs = v.inner.read_segments.borrow();
        segment_at(&segs, id)
            .map(|s| s.file.clone())
            .expect("segment is open")
    }

    /// The sealed segments holding something a reclaim can give back: a
    /// record that is no longer the live copy of its key, or a tombstone
    /// whose key has come back to life. A tombstone still needed is carried
    /// forward byte for byte, so it is not something to give back.
    fn segments_a_reclaim_rewrites(v: &VLog) -> Vec<u16> {
        let active = v.inner.active.borrow().id;
        let sealed: Vec<u16> = {
            let segs = v.inner.read_segments.borrow();
            let mut ids: Vec<u16> = segs
                .iter()
                .filter(|s| s.id != active && s.used.get() > 0)
                .map(|s| s.id)
                .collect();
            ids.sort_unstable();
            ids
        };
        sealed
            .into_iter()
            .filter(|&id| {
                let file = segment_file_of(v, id);
                let mut recoverable = false;
                scan_file(&file, |off, rec| {
                    let gives_back = if rec.kind == RecordKind::Tombstone {
                        v.inner.index.borrow().get(&rec.key).is_some()
                    } else {
                        !v.index_points_at(&rec.key, id, off)
                    };
                    recoverable |= gives_back;
                })
                .expect("scan");
                recoverable
            })
            .collect()
    }

    /// A store of two-record segments: each one holds a key that stays live
    /// and a key that does not, so a reclaim of it has both something to
    /// give back and something to write out again. Returns the store and the
    /// segments the reclaim will rewrite.
    async fn segments_with_live_and_dead(dir: &std::path::Path) -> (VLog, Vec<u16>) {
        // Two records per segment: a record of this size pads to 128 bytes.
        let v = VLog::open_with_max_segment(dir, 256).await.unwrap();
        let value = b"a-value-of-known-length";
        for i in 0..4u32 {
            v.set(format!("keep{i}").as_bytes(), value, Durability::Kernel)
                .await
                .unwrap();
            v.set(format!("drop{i}").as_bytes(), value, Durability::Kernel)
                .await
                .unwrap();
        }
        // Overwrite the `drop` keys: their first copies are dead bytes
        // sitting beside live ones.
        for i in 0..4u32 {
            v.set(
                format!("drop{i}").as_bytes(),
                b"a-longer-replacement-value",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        v.flush().await.unwrap();
        let targets = segments_a_reclaim_rewrites(&v);
        (v, targets)
    }

    #[tokio::test]
    async fn reclaim_reports_the_physical_work_it_did() {
        // The bytes freed are not the cost: the work is reading segments that
        // hold a dead record and writing their live records out again. The
        // receipt names what was read, what was written, and what came back.
        let dir = TempDir::new().unwrap();
        let (v, targets) = segments_with_live_and_dead(dir.path()).await;
        assert!(!targets.is_empty(), "something is reclaimable");

        let stats = v.reclaim_all_dead_stats().await.unwrap();

        assert_eq!(stats.completed_segments, targets.len());
        // The bytes read are the records the segments held, not the length of
        // their files: a segment is preallocated to the rotation cap, so the
        // cap is what its length reports whatever it holds.
        assert!(
            stats.source_bytes > 0 && stats.source_bytes < 4096,
            "read what the segments held, not their preallocated length: {stats:?}"
        );
        // Live records were written out again, dead ones were not: freed is
        // exactly the difference, which is what makes a carried tombstone
        // count as written rather than as given back.
        assert!(stats.destination_bytes > 0, "{stats:?}");
        assert_eq!(
            stats.reclaimed_bytes,
            stats.source_bytes - stats.destination_bytes,
            "{stats:?}"
        );

        // Nothing is left to reclaim, and a second pass says so: the same
        // bytes are never handed back twice.
        let again = v.reclaim_all_dead_stats().await.unwrap();
        assert_eq!(again, ReclaimStats::default(), "{again:?}");

        // The sources are gone and every survivor is byte-identical.
        let after = segment_ids(&v);
        for id in &targets {
            assert!(!after.contains(id), "source {id} survived: {after:?}");
        }
        for i in 0..4u32 {
            assert_eq!(
                v.get(format!("keep{i}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(&b"a-value-of-known-length"[..])
            );
            assert_eq!(
                v.get(format!("drop{i}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(&b"a-longer-replacement-value"[..])
            );
        }
    }

    /// How a store recovered, for the fixtures below.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Recovery {
        /// No restart at all.
        Live,
        /// Reopened with no snapshot, so recovery reads every segment.
        FullScan,
        /// Reopened from a snapshot, so recovery reads only the tail.
        FromSnapshot,
    }

    /// Build the two-record fixture in `dir`, bring it up the given way, and
    /// return what a reclaim of it reports.
    async fn receipt_after(dir: &std::path::Path, how: Recovery) -> ReclaimStats {
        let (v, targets) = segments_with_live_and_dead(dir).await;
        assert!(!targets.is_empty(), "the fixture has dead bytes");
        if how == Recovery::FromSnapshot {
            v.write_snapshot().await.unwrap();
        }
        let v = if how == Recovery::Live {
            v
        } else {
            drop(v);
            VLog::open_with_max_segment(dir, 256).await.unwrap()
        };
        // That the snapshot file decodes is not the same as the store having
        // used it: a snapshot refused at the door would turn this case into
        // the full-scan one and the test would prove nothing.
        assert_eq!(
            v.recovered_from().is_some(),
            how == Recovery::FromSnapshot,
            "the fixture must recover the way the case says it does"
        );
        v.reclaim_all_dead_stats().await.unwrap()
    }

    #[tokio::test]
    async fn a_restart_does_not_lose_what_a_segment_holds() {
        // A segment's file is preallocated to the rotation cap, so what it
        // holds is not on disk anywhere except in its records. A store that
        // came up without counting them sees every segment as empty, and an
        // empty segment is never worth reclaiming: the dead bytes written
        // before the restart would stay on disk for ever, and an erasure
        // would report success having freed nothing.
        let live = TempDir::new().unwrap();
        let scanned = TempDir::new().unwrap();
        let snapshotted = TempDir::new().unwrap();

        let before = receipt_after(live.path(), Recovery::Live).await;
        let after_scan = receipt_after(scanned.path(), Recovery::FullScan).await;
        let after_snapshot = receipt_after(snapshotted.path(), Recovery::FromSnapshot).await;

        // What was given back is the same however the store came up. What was
        // READ is not: a snapshot lets recovery skip segments, and the first
        // reclaim is where that reading gets done.
        let given_back = |r: ReclaimStats| {
            (
                r.completed_segments,
                r.source_bytes,
                r.destination_bytes,
                r.reclaimed_bytes,
            )
        };
        assert!(before.reclaimed_bytes > 0, "{before:?}");
        assert_eq!(
            given_back(after_scan),
            given_back(before),
            "a full-scan recovery must reclaim exactly what the store would have \
             reclaimed without the restart"
        );
        assert_eq!(
            given_back(after_snapshot),
            given_back(before),
            "a store that came up from a snapshot must reclaim the same bytes: \
             the segments it skipped at recovery are read here instead"
        );
        assert_eq!(
            after_scan.scanned_bytes, before.scanned_bytes,
            "a full scan at recovery leaves the reclaim nothing extra to read"
        );
        assert!(
            after_snapshot.scanned_bytes > before.scanned_bytes,
            "the snapshot deferred those reads to here, and they are reported: \
             {after_snapshot:?} against {before:?}"
        );
    }

    #[tokio::test]
    async fn the_compactor_reaches_the_segments_a_snapshot_let_recovery_skip() {
        // Recovery from a snapshot reads none of the segments below the mark,
        // so nothing is known about what they hold. If "not known" meant "not
        // a candidate", the periodic compactor would never look at an old
        // segment again after a restart, and the store would only ever heal on
        // an explicit erasure.
        let dir = TempDir::new().unwrap();
        let (v, targets) = segments_with_live_and_dead(dir.path()).await;
        assert!(!targets.is_empty(), "the fixture has dead bytes");
        v.write_snapshot().await.unwrap();
        drop(v);

        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        assert!(v.recovered_from().is_some(), "the snapshot was used");
        assert!(
            v.pick_compaction_candidate(COMPACTION_LIVE_RATIO).is_some(),
            "an unread segment is offered when no ratio can be measured"
        );

        // A tick at a time, as the background loop runs it: within a few, the
        // segments that held dead bytes are gone.
        let mut compacted = 0usize;
        for _ in 0..targets.len() * 2 + 4 {
            if v.maybe_compact().await.unwrap().is_some() {
                compacted += 1;
            }
        }
        assert!(compacted > 0, "the compactor found work without a reclaim");
        let left = segment_ids(&v);
        for id in &targets {
            assert!(
                !left.contains(id),
                "segment {id} held dead bytes and was never reached: {left:?}"
            );
        }
    }

    #[test]
    fn the_ledger_keeps_the_highest_timestamp_whatever_order_it_hears_them() {
        // Recovery keeps the highest-timestamped record of a key, and a
        // compaction moves a record without changing its timestamp, so the
        // order the pass meets two tombstones in says nothing about which one
        // buries the values between them.
        let mut tally = ReclaimTally::reclaim();
        tally.note_tombstone(b"subject", 40, 3, 128);
        tally.note_tombstone(b"subject", 10, 7, 0);
        assert!(
            tally.is_kept_tombstone(b"subject", 40, 3, 128),
            "the highest is kept"
        );
        assert!(
            !tally.is_kept_tombstone(b"subject", 10, 7, 0),
            "the lower one buries nothing the higher one does not"
        );
        assert!(
            tally.superseded_segments().contains(&7),
            "the segment holding the lower one has bytes to give back"
        );

        // Same two, heard the other way round: the answer cannot depend on the
        // order, because the order is physical and the question is not.
        let mut tally = ReclaimTally::reclaim();
        tally.note_tombstone(b"subject", 10, 7, 0);
        tally.note_tombstone(b"subject", 40, 3, 128);
        assert!(tally.is_kept_tombstone(b"subject", 40, 3, 128));
        assert!(!tally.is_kept_tombstone(b"subject", 10, 7, 0));
        assert!(tally.superseded_segments().contains(&7));

        // The same record, copied by two compactions that raced: a relocation
        // preserves the timestamp, so the copies are interchangeable and
        // exactly one of them has to go.
        let mut tally = ReclaimTally::reclaim();
        tally.note_tombstone(b"subject", 40, 3, 0);
        tally.note_tombstone(b"subject", 40, 9, 0);
        assert!(tally.is_kept_tombstone(b"subject", 40, 9, 0));
        assert!(
            !tally.is_kept_tombstone(b"subject", 40, 3, 0),
            "equal timestamps mean one copy too many, not two needed records"
        );
        assert!(tally.superseded_segments().contains(&3));
    }

    #[test]
    fn ledger_memory_bound_covers_owned_storage_for_long_keys() {
        assert_ledger_storage_bound(1024);
    }

    #[test]
    fn ledger_memory_bound_covers_owned_storage_for_short_keys() {
        assert_ledger_storage_bound(16);
    }

    fn assert_ledger_storage_bound(key_len: usize) {
        let mut tally = ReclaimTally::reclaim();
        let mut key = vec![b'k'; key_len];
        for i in 0..MAX_TOMBSTONE_LEDGER_BYTES {
            key[..8].copy_from_slice(&(i as u64).to_le_bytes());
            tally.note_tombstone(&key, i as u64, 1, 0);
            if tally.stats().ledger_capped {
                break;
            }
        }
        let stats = tally.stats();
        assert!(
            stats.ledger_capped,
            "the fixture must reach admission refusal"
        );
        // Capacity excludes some bucket slack and control bytes; key capacity
        // excludes allocator metadata. This is a lower bound, not an RSS estimate.
        let table_floor =
            tally.newest_tombstone.capacity() * std::mem::size_of::<(Vec<u8>, (u64, u16, u64))>();
        let keys_floor: usize = tally.newest_tombstone.keys().map(Vec::capacity).sum();
        let owned_floor = table_floor + keys_floor;
        assert!(
            owned_floor <= MAX_TOMBSTONE_LEDGER_BYTES,
            "owned storage already exceeds the ceiling: key_len={key_len}, entries={}, \
             capacity={}, reported={}, owned_floor={owned_floor}, ceiling={MAX_TOMBSTONE_LEDGER_BYTES}",
            tally.newest_tombstone.len(),
            tally.newest_tombstone.capacity(),
            stats.ledger_bytes,
        );
    }

    /// What the ledger really asks the allocator for, measured rather than
    /// modelled.
    ///
    /// The admission check works from the tables' capacity and a slot cost. A
    /// test that re-derived the same numbers would only restate the formula, so
    /// this one counts what the allocator handed out while the ledger filled -
    /// key buffers, table growth and the copies a rehash makes on the way - and
    /// holds THAT against the declared ceiling.
    fn assert_allocator_agrees_with_the_ceiling(key_len: usize) {
        // The fixture's own buffers are allocated before the window opens: an
        // empty tally and one key buffer are the test's, not the ledger's.
        let mut tally = ReclaimTally::reclaim();
        let mut key = vec![b'k'; key_len];
        let before = crate::counting_allocator::live_bytes();
        for i in 0..MAX_TOMBSTONE_LEDGER_BYTES {
            key[..8].copy_from_slice(&(i as u64).to_le_bytes());
            tally.note_tombstone(&key, i as u64, 1, 0);
            if tally.ledger_capped {
                break;
            }
        }
        assert!(
            tally.ledger_capped,
            "the fixture must reach admission refusal"
        );
        let owned = crate::counting_allocator::live_bytes() - before;
        let owned = usize::try_from(owned).expect("the ledger cannot own negative bytes");
        assert!(
            owned <= MAX_TOMBSTONE_LEDGER_BYTES,
            "the allocator handed the ledger {owned} bytes for keys of {key_len}, \
             over the declared {MAX_TOMBSTONE_LEDGER_BYTES}; it reported {}",
            tally.ledger_bytes()
        );
        // And the receipt must not flatter the ledger either: what it reports
        // has to cover what the allocator actually gave out.
        assert!(
            tally.ledger_bytes() >= owned,
            "the receipt reports {} bytes while the allocator gave out {owned}",
            tally.ledger_bytes()
        );
    }

    #[test]
    fn the_allocator_agrees_with_the_ledger_ceiling_for_long_keys() {
        assert_allocator_agrees_with_the_ceiling(1024);
    }

    #[test]
    fn the_allocator_agrees_with_the_ledger_ceiling_for_short_keys() {
        assert_allocator_agrees_with_the_ceiling(16);
    }

    #[test]
    fn a_reclaim_reports_what_its_ledger_cost_and_whether_it_filled_up() {
        // The ceiling is declared in a constant; what a pass actually spent is
        // a measurement, and a pass that stopped admitting keys gives back
        // LESS space than one that did not - duplicate tombstones of a key it
        // could not record are all carried forward. Both belong on the
        // receipt: the second is the reason the first matters.
        let mut tally = ReclaimTally::reclaim();
        tally.note_tombstone(b"first", 1, 0, 0);
        tally.note_tombstone(b"second", 2, 0, 8);
        let stats = tally.stats();
        let table = table_bytes(
            allocated_slots(tally.newest_tombstone.capacity()),
            LEDGER_SLOT_BYTES,
        ) + table_bytes(
            allocated_slots(tally.superseded_in.capacity()),
            LEDGER_SET_SLOT_BYTES,
        );
        assert_eq!(
            stats.ledger_bytes,
            table + b"first".len() + b"second".len(),
            "the receipt must carry the key buffers AND the slots the tables \
             allocated for them"
        );
        assert!(!stats.ledger_capped, "nothing was refused: {stats:?}");

        // Filled to the ceiling by its keys, not by a field written from the
        // outside: the accounting has no field to write any more.
        let key = vec![b'k'; 4096];
        let mut filler = vec![b'f'; 4096];
        for i in 0..MAX_TOMBSTONE_LEDGER_BYTES / 4096 {
            filler[..8].copy_from_slice(&(i as u64).to_le_bytes());
            tally.note_tombstone(&filler, 4, 2, i as u64);
            if tally.stats().ledger_capped {
                break;
            }
        }
        tally.note_tombstone(&key, 3, 1, 0);
        let stats = tally.stats();
        assert!(
            stats.ledger_capped,
            "a key the ledger could not admit must be visible on the receipt"
        );
        assert!(
            stats.ledger_bytes <= MAX_TOMBSTONE_LEDGER_BYTES,
            "{} over the ceiling",
            stats.ledger_bytes
        );
    }

    #[test]
    fn the_tombstone_ledger_never_crosses_its_declared_ceiling() {
        // The admission check has to include the entry being considered. A
        // check of the current total alone admits one final key whose bytes
        // cross the ceiling; on the wire a key may be much larger than the
        // remaining allowance.
        let mut tally = ReclaimTally::reclaim();
        let key = vec![b'k'; 1024];
        let mut filler = vec![b'f'; 1024];
        for i in 0..MAX_TOMBSTONE_LEDGER_BYTES {
            filler[..8].copy_from_slice(&(i as u64).to_le_bytes());
            tally.note_tombstone(&filler, 1, 0, i as u64);
            if tally.stats().ledger_capped {
                break;
            }
        }
        let entries_before = tally.newest_tombstone.len();

        tally.note_tombstone(&key, 9, 0, 0);
        assert!(
            tally.ledger_bytes() <= MAX_TOMBSTONE_LEDGER_BYTES,
            "the declared 16 MiB ceiling was crossed: {}",
            tally.ledger_bytes()
        );
        assert_eq!(
            tally.newest_tombstone.len(),
            entries_before,
            "a key that does not fit must not be retained in the ledger"
        );
        assert!(
            tally.is_kept_tombstone(&key, 9, 0, 0),
            "an entry that does not fit is kept, not deduplicated"
        );
        assert!(
            tally.is_kept_tombstone(&key, 1, 5, 64),
            "an unrecorded key must stay in the safe keep direction, whatever \
             the timestamp offered"
        );
    }

    #[tokio::test]
    async fn a_batch_write_is_counted_like_the_writes_it_replaces() {
        // A batch writes one header and then its members. The header is not
        // the live copy of anything: a compaction rewrites the members one by
        // one and drops it, so those bytes are reclaimable. Counting only the
        // members makes a segment whose members all stay live look like it
        // holds exactly what is live, and a segment like that is never read
        // again. The receipt has to be the same across a restart too, which
        // is where a count that lives only in memory shows up.
        let dir = TempDir::new().unwrap();
        let reopened = TempDir::new().unwrap();

        // A batch has to fit in one segment: the cap holds a header and two
        // records, so each batch gets a segment of its own.
        const CAP: u64 = 512;
        async fn batch_receipt(dir: &std::path::Path, restart: bool) -> ReclaimStats {
            let v = VLog::open_with_max_segment(dir, CAP).await.unwrap();
            let value = b"a-value-of-known-length";
            for chunk in 0..4u32 {
                let keys: Vec<String> = (0..2).map(|i| format!("b{chunk}-{i}")).collect();
                let pairs: Vec<(&[u8], &[u8])> = keys
                    .iter()
                    .map(|k| (k.as_bytes(), value.as_slice()))
                    .collect();
                v.set_many(&pairs, Durability::Kernel).await.unwrap();
            }
            // Every member stays live on purpose: the only thing a reclaim
            // can give back here is the batch headers.
            v.flush().await.unwrap();
            if !restart {
                return v.reclaim_all_dead_stats().await.unwrap();
            }
            v.write_snapshot().await.unwrap();
            drop(v);
            let v = VLog::open_with_max_segment(dir, CAP).await.unwrap();
            assert!(
                v.recovered_from().is_some(),
                "the case is about recovering FROM the snapshot"
            );
            v.reclaim_all_dead_stats().await.unwrap()
        }

        let before = batch_receipt(dir.path(), false).await;
        let after = batch_receipt(reopened.path(), true).await;
        assert!(
            before.reclaimed_bytes > 0,
            "a batch header is reclaimable once its members are rewritten: {before:?}"
        );
        // What was given back, not what was read: coming up from a snapshot
        // means reading the segments the open skipped, which is a cost, not a
        // different answer.
        assert_eq!(
            (
                after.completed_segments,
                after.source_bytes,
                after.destination_bytes,
                after.reclaimed_bytes
            ),
            (
                before.completed_segments,
                before.source_bytes,
                before.destination_bytes,
                before.reclaimed_bytes
            ),
            "a batch's header is part of what its segment holds, before and \
             after a restart"
        );
    }

    #[tokio::test]
    async fn a_restart_does_not_hide_a_tombstone_nobody_needs_any_more() {
        // Write, delete, write again, close before any reclaim. The tombstone
        // in the middle is garbage, and nothing on disk says so: the index
        // holds the key, not the history. A store that trusted its counts
        // alone after an open would keep that segment for ever.
        let dir = TempDir::new().unwrap();
        let value = b"a-value-of-known-length";
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        for i in 0..4u32 {
            v.set(format!("k{i}").as_bytes(), value, Durability::Kernel)
                .await
                .unwrap();
        }
        for i in 0..4u32 {
            v.del(format!("k{i}").as_bytes(), Durability::Kernel)
                .await
                .unwrap();
        }
        for i in 0..4u32 {
            v.set(format!("k{i}").as_bytes(), value, Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        drop(v);

        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        // Named, not counted: the overwritten values alone would make "some
        // bytes came back" true while the obsolete tombstones stayed. The
        // list comes from reading the files and consulting the index, not
        // from the counts under test.
        let sealed = segments_a_reclaim_rewrites(&v);
        assert!(!sealed.is_empty(), "there is something sealed to reclaim");

        let after = v.reclaim_all_dead_stats().await.unwrap();
        assert!(
            after.reclaimed_bytes > 0,
            "the first reclaim after an open has to find the obsolete \
             tombstones: {after:?}"
        );
        let left = segment_ids(&v);
        for id in &sealed {
            assert!(
                !left.contains(id),
                "segment {id} survived with nothing anyone needs in it: {left:?}"
            );
        }
        // And nothing comes back twice: the pass after it gives back nothing.
        let settled = v.reclaim_all_dead_stats().await.unwrap();
        assert_eq!(settled.reclaimed_bytes, 0, "{settled:?}");
        assert_eq!(settled.completed_segments, 0, "{settled:?}");
        for i in 0..4u32 {
            assert_eq!(
                v.get(format!("k{i}").as_bytes()).await.unwrap().as_deref(),
                Some(&value[..]),
                "a reclaim must not resurrect or lose a key"
            );
        }
    }

    #[tokio::test]
    async fn a_tombstone_stops_being_kept_once_a_batch_brings_its_key_back() {
        // `set_many` writes its batch itself instead of going through the
        // single-write path, so it has to notice a key with no entry itself
        // too. A batch that misses it leaves the tombstones of every key it
        // revived on disk for ever.
        tombstones_come_back_when_the_key_does(true).await;
    }

    #[tokio::test]
    async fn a_tombstone_stops_being_kept_once_its_key_comes_back() {
        tombstones_come_back_when_the_key_does(false).await;
    }

    #[tokio::test]
    async fn reclaim_does_not_carry_two_tombstones_for_the_same_deleted_key() {
        // Only the newest tombstone is needed to keep the preceding values
        // deleted during recovery.  Carrying every historical tombstone for
        // an absent key leaves known-dead records behind after a command whose
        // contract is to reclaim every dead byte.
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 512).await.unwrap();
        v.set(b"subject", b"first", Durability::Kernel)
            .await
            .unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.set(b"subject", b"second", Durability::Kernel)
            .await
            .unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.flush().await.unwrap();

        let stats = v.reclaim_rewrite_phase_stats().await.unwrap();
        assert!(stats.reclaimed_bytes > 0, "fixture must reclaim: {stats:?}");

        let mut tombstones = 0usize;
        for id in segment_ids(&v) {
            let file = segment_file_of(&v, id);
            scan_file(&file, |_off, rec| {
                if rec.kind == RecordKind::Tombstone && rec.key == b"subject" {
                    tombstones += 1;
                }
            })
            .unwrap();
        }
        assert_eq!(
            tombstones, 1,
            "reclaim retained an obsolete tombstone for the same deleted key"
        );
    }

    #[tokio::test]
    async fn reclaim_deduplicates_equal_timestamp_tombstones_from_a_compaction_race() {
        // Two compactions may race on one source. Both are allowed to finish:
        // the second unlink sees ENOENT, while each relocation has already
        // copied the same tombstone, with the same preserved timestamp, into a
        // different destination. Equality therefore means duplicate, not two
        // independently necessary tombstones.
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        let value = b"a-value-of-known-length";
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.set(b"filler", value, Durability::Kernel).await.unwrap();
        v.flush().await.unwrap();

        let active = v.inner.active.borrow().id;
        let source = segment_ids(&v)
            .into_iter()
            .find(|&id| id != active && !tombstones_for_segment(&v, id, b"subject").is_empty())
            .expect("sealed tombstone source");
        let (left, right) = tokio::join!(v.compact_segment(source), v.compact_segment(source));
        left.unwrap();
        right.unwrap();

        let raced = tombstones_for(&v, b"subject");
        assert_eq!(
            raced.len(),
            2,
            "both racing compactions copied the tombstone"
        );
        assert_eq!(
            raced[0], raced[1],
            "a relocation preserves the source timestamp"
        );

        v.reclaim_rewrite_phase_stats().await.unwrap();
        assert_eq!(
            tombstones_for(&v, b"subject").len(),
            1,
            "equal timestamps are duplicate physical copies, so a reclaim must converge"
        );
        drop(v);
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        assert_eq!(v.get(b"subject").await.unwrap(), None);
    }

    /// The timestamps of the tombstones for `key` still on disk, over every
    /// open segment, in scan order.
    fn tombstones_for(v: &VLog, key: &[u8]) -> Vec<u64> {
        timestamps_for(v, key, RecordKind::Tombstone)
    }

    fn timestamps_for(v: &VLog, key: &[u8], kind: RecordKind) -> Vec<u64> {
        let mut found = Vec::new();
        for id in segment_ids(v) {
            let file = segment_file_of(v, id);
            scan_file(&file, |_off, rec| {
                if rec.kind == kind && rec.key == key {
                    found.push(rec.ts);
                }
            })
            .expect("scan");
        }
        found
    }

    fn tombstones_for_segment(v: &VLog, id: u16, key: &[u8]) -> Vec<u64> {
        let mut found = Vec::new();
        let file = segment_file_of(v, id);
        scan_file(&file, |_off, rec| {
            if rec.kind == RecordKind::Tombstone && rec.key == key {
                found.push(rec.ts);
            }
        })
        .expect("scan");
        found
    }

    #[tokio::test]
    async fn only_the_newest_tombstone_survives_inside_one_segment() {
        // Both tombstones for the key in the same segment. The newest is the
        // one to keep even here, where nothing had to be compared across
        // segments: keeping the older one would leave the store describing
        // the deletion with a timestamp it has already moved past.
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        let value = b"a-value-of-known-length";
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.flush().await.unwrap();
        assert_eq!(
            segment_ids(&v),
            vec![0],
            "the fixture needs everything in one segment"
        );
        let both = tombstones_for(&v, b"subject");
        assert_eq!(both.len(), 2, "both tombstones are in it");
        let newest = *both.iter().max().expect("two tombstones");

        v.reclaim_rewrite_phase_stats().await.unwrap();
        assert_eq!(
            tombstones_for(&v, b"subject"),
            vec![newest],
            "the older tombstone buries nothing and must not be the survivor"
        );
        drop(v);
        let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        assert_eq!(
            v.get(b"subject").await.unwrap(),
            None,
            "dropping a tombstone must never bring a key back"
        );
    }

    #[tokio::test]
    async fn only_the_newest_tombstone_survives_across_segments() {
        // Two tombstones for one key, in two different segments. Which of
        // them is redundant cannot be seen from either segment alone, so the
        // pass walks its targets newest first and keeps the first tombstone it
        // meets for a key. What must not change is the answer: the key stays
        // deleted, including after a restart that replays what is left.
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        let value = b"a-value-of-known-length";
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        // Filler, enough to roll the segment so the second tombstone cannot
        // land beside the first.
        for i in 0..4u32 {
            v.set(format!("filler{i}").as_bytes(), value, Durability::Kernel)
                .await
                .unwrap();
        }
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.flush().await.unwrap();
        let both = tombstones_for(&v, b"subject");
        assert_eq!(both.len(), 2, "the fixture needs both tombstones on disk");
        let newest = *both.iter().max().expect("two tombstones");
        let spread: Vec<u16> = segment_ids(&v)
            .into_iter()
            .filter(|&id| {
                let file = segment_file_of(&v, id);
                let mut found = false;
                scan_file(&file, |_off, rec| {
                    found |= rec.kind == RecordKind::Tombstone && rec.key == b"subject";
                })
                .expect("scan");
                found
            })
            .collect();
        assert_eq!(
            spread.len(),
            2,
            "the two tombstones must be in two segments"
        );

        v.reclaim_rewrite_phase_stats().await.unwrap();
        assert_eq!(
            tombstones_for(&v, b"subject"),
            vec![newest],
            "the one kept is the newest: the older one buries nothing, and \
             keeping the older one instead would leave the store describing \
             the deletion with a stale timestamp"
        );
        assert_eq!(v.get(b"subject").await.unwrap(), None);

        // The one that was kept is the one that does the burying: a restart
        // replays what is on disk, and the key must still be gone.
        drop(v);
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        assert_eq!(
            v.get(b"subject").await.unwrap(),
            None,
            "dropping a tombstone must never bring a key back"
        );
        for i in 0..4u32 {
            assert_eq!(
                v.get(format!("filler{i}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(&value[..])
            );
        }
    }

    #[tokio::test]
    async fn separate_compactions_do_not_settle_duplicate_tombstones() {
        // `compact_segment` and the periodic compactor each own a fresh
        // one-segment ledger.  Compacting two source segments separately must
        // not relocate and settle both tombstones so that the later full
        // reclaim no longer considers either segment a target.
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        let value = b"a-value-of-known-length";
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        // Rotate both tombstone-bearing segments out of the active position.
        v.set(b"filler", value, Durability::Kernel).await.unwrap();
        v.flush().await.unwrap();

        let active = v.inner.active.borrow().id;
        let tomb_segments: Vec<u16> = segment_ids(&v)
            .into_iter()
            .filter(|&id| {
                let file = segment_file_of(&v, id);
                let mut found = false;
                scan_file(&file, |_off, rec| {
                    found |= rec.kind == RecordKind::Tombstone && rec.key == b"subject";
                })
                .expect("scan");
                found
            })
            .collect();
        assert_eq!(tomb_segments.len(), 2, "fixture has two tombstones");
        assert!(
            tomb_segments.iter().all(|&id| id != active),
            "both source segments must be compactable"
        );

        for id in tomb_segments {
            v.compact_segment(id).await.unwrap();
        }
        assert_eq!(
            tombstones_for(&v, b"subject").len(),
            2,
            "the separate compactions each carried their local tombstone"
        );

        v.reclaim_rewrite_phase_stats().await.unwrap();
        assert_eq!(
            tombstones_for(&v, b"subject").len(),
            1,
            "a full reclaim left two already-settled tombstones behind"
        );
        drop(v);
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        assert_eq!(v.get(b"subject").await.unwrap(), None);
        assert_eq!(v.get(b"filler").await.unwrap().as_deref(), Some(&value[..]));
    }

    #[tokio::test]
    async fn a_failed_reclaim_cannot_resurrect_a_value_between_two_tombstones() {
        // Recovery chooses by timestamp because compaction preserves a
        // record's timestamp while moving it into a physically newer segment.
        // Relocate the newer tombstone first and the older one second: segment
        // id and offset now say the opposite of logical recency. Then stop the
        // full reclaim when it reaches the value between those tombstones. If
        // it trusted physical order, it already discarded the newer tombstone
        // and the still-present value wins on reopen.
        use crate::failpoint::{
            ReclaimFailpoint, arm_reclaim_at, disarm_reclaim_at, file_key, fired_reclaim_at,
        };

        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        let value = b"a-value-of-known-length";
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        v.set(b"pad-0", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.set(b"pad-1", value, Durability::Kernel).await.unwrap();
        v.set(b"subject", value, Durability::Kernel).await.unwrap();
        v.set(b"pad-2", value, Durability::Kernel).await.unwrap();
        assert!(v.del(b"subject", Durability::Kernel).await.unwrap());
        v.set(b"pad-3", value, Durability::Kernel).await.unwrap();
        // Make the companion record in each tombstone segment stale so an
        // individual compaction actually relocates the tombstone instead of
        // correctly leaving an all-unrecoverable segment alone.
        v.set(b"pad-1", b"replacement", Durability::Kernel)
            .await
            .unwrap();
        v.set(b"pad-3", b"replacement", Durability::Kernel)
            .await
            .unwrap();
        v.set(b"tail", value, Durability::Kernel).await.unwrap();
        v.flush().await.unwrap();

        let mut tomb_segments: Vec<(u64, u16)> = segment_ids(&v)
            .into_iter()
            .filter_map(|id| {
                let file = segment_file_of(&v, id);
                let mut timestamp = None;
                scan_file(&file, |_off, rec| {
                    if rec.kind == RecordKind::Tombstone && rec.key == b"subject" {
                        timestamp = Some(rec.ts);
                    }
                })
                .expect("scan");
                timestamp.map(|ts| (ts, id))
            })
            .collect();
        assert_eq!(tomb_segments.len(), 2, "fixture has two tombstones");
        let oldest_tombstone = tomb_segments.iter().map(|(ts, _)| *ts).min().unwrap();
        let newest_tombstone = tomb_segments.iter().map(|(ts, _)| *ts).max().unwrap();
        let intervening_value_segment = segment_ids(&v)
            .into_iter()
            .find(|&id| {
                let file = segment_file_of(&v, id);
                let mut found = false;
                scan_file(&file, |_off, rec| {
                    found |= rec.kind == RecordKind::Scalar
                        && rec.key == b"subject"
                        && rec.ts > oldest_tombstone
                        && rec.ts < newest_tombstone;
                })
                .expect("scan");
                found
            })
            .expect("the value between the deletes has its own source segment");

        // Newest logical record first, oldest last: the last relocation is at
        // the newest physical position.
        tomb_segments.sort_unstable_by_key(|&(ts, _)| std::cmp::Reverse(ts));
        for (_, id) in tomb_segments {
            v.compact_segment(id).await.unwrap();
        }
        assert_eq!(
            tombstones_for(&v, b"subject").len(),
            2,
            "the separate compactions each carried their local tombstone"
        );
        let stopped_file = segment_file_of(&v, intervening_value_segment);
        let key = file_key(&stopped_file);
        arm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
        let failed = v.reclaim_all_dead_stats().await;
        disarm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
        assert!(failed.is_err(), "the failpoint must stop the reclaim");
        assert!(fired_reclaim_at(ReclaimFailpoint::SourceUnlink, key));
        let surviving_tombstones = tombstones_for(&v, b"subject");
        drop(v);
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        assert_eq!(
            v.get(b"subject").await.unwrap(),
            None,
            "keeping the older tombstone resurrected the intervening value"
        );
        assert_eq!(
            surviving_tombstones,
            vec![newest_tombstone],
            "even a failed pass must not replace timestamp order with physical order"
        );
    }

    async fn tombstones_come_back_when_the_key_does(as_batch: bool) {
        // Room for a header and two records when the comeback is a batch,
        // two records when it is not: a batch has to fit in one segment.
        let cap = if as_batch { 512 } else { 256 };
        // A tombstone is unrecoverable while the key stays deleted, and a
        // segment holding nothing else is therefore not worth reading. The
        // moment the key is written again that tombstone is garbage, and
        // nothing points at it: the index drops a deleted key, so its
        // location is unreachable. A store that only trusted its per-segment
        // counts would never look at that segment again.
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), cap).await.unwrap();
        let value = b"a-value-of-known-length";
        for i in 0..4u32 {
            v.set(format!("k{i}").as_bytes(), value, Durability::Kernel)
                .await
                .unwrap();
        }
        for i in 0..4u32 {
            v.del(format!("k{i}").as_bytes(), Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        // Everything reclaimable is given back; what is left is tombstones
        // the index still needs.
        v.reclaim_rewrite_phase_stats().await.unwrap();
        let settled = v.reclaim_rewrite_phase_stats().await.unwrap();
        assert_eq!(settled.reclaimed_bytes, 0, "{settled:?}");
        assert_eq!(settled.completed_segments, 0, "{settled:?}");
        assert!(
            settled.scanned_bytes > 0,
            "a segment holding a tombstone is read to find out whether it is \
             still the newest one for its key: {settled:?}"
        );
        // Exactly the segments that hold nothing but those tombstones: every
        // sealed one, because everything else has been given back already.
        let active = v.inner.active.borrow().id;
        let holding_tombstones: Vec<u16> = segment_ids(&v)
            .into_iter()
            .filter(|&id| id != active)
            .collect();
        assert!(!holding_tombstones.is_empty(), "the tombstones are on disk");

        // The keys come back. Their tombstones are now garbage.
        if as_batch {
            // Two at a time: a batch has to fit in one segment, and these
            // segments hold two records.
            for pair in 0..2u32 {
                let keys: Vec<String> = (0..2u32).map(|i| format!("k{}", pair * 2 + i)).collect();
                let pairs: Vec<(&[u8], &[u8])> =
                    keys.iter().map(|k| (k.as_bytes(), &value[..])).collect();
                v.set_many(&pairs, Durability::Kernel).await.unwrap();
            }
        } else {
            for i in 0..4u32 {
                v.set(format!("k{i}").as_bytes(), value, Durability::Kernel)
                    .await
                    .unwrap();
            }
        }
        v.flush().await.unwrap();
        assert!(
            !v.reclaim_targets().is_empty(),
            "the segments holding the now-obsolete tombstones are candidates again"
        );
        let after = v.reclaim_rewrite_phase_stats().await.unwrap();
        assert!(
            after.reclaimed_bytes > 0,
            "the obsolete tombstones must come back: {after:?}"
        );
        // Named, not just counted: a batch's own header is reclaimable too,
        // so "some bytes came back" would pass without the tombstones ever
        // being read.
        let left = segment_ids(&v);
        for id in &holding_tombstones {
            assert!(
                !left.contains(id),
                "segment {id} still holds tombstones nobody needs: {left:?}"
            );
        }
        // And once given back, nothing comes back a second time.
        let settled = v.reclaim_rewrite_phase_stats().await.unwrap();
        assert_eq!(settled.reclaimed_bytes, 0, "{settled:?}");
        assert_eq!(settled.completed_segments, 0, "{settled:?}");
        for i in 0..4u32 {
            assert_eq!(
                v.get(format!("k{i}").as_bytes()).await.unwrap().as_deref(),
                Some(&value[..]),
                "a reclaim must not resurrect or lose a key"
            );
        }
    }

    #[tokio::test]
    async fn the_compactor_gets_past_a_segment_with_nothing_to_recover() {
        // A segment that rotated out half empty reports the rotation cap as
        // its file length for ever. Judging it by that length made a segment
        // holding nothing but live records look mostly dead, so the compactor
        // picked it, found nothing to recover, left it, and picked it again on
        // the next tick - never reaching the segments behind it. Judged by
        // what it holds, it is skipped and the reclaimable one is reached.
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 4096).await.unwrap();
        // One all-live segment, sealed early by a big incoming record rather
        // than by filling up: exactly the half-empty case.
        v.set(b"alive", b"a-value-of-known-length", Durability::Kernel)
            .await
            .unwrap();
        v.maybe_rotate(4096).await.unwrap();
        let half_empty = segment_ids(&v)[0];
        // Then a segment that is mostly dead: three records overwritten
        // later, one that stays, so its live ratio is under the threshold.
        for i in 0..3u32 {
            v.set(
                format!("dead{i}").as_bytes(),
                b"a-value-of-known-length",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        v.set(b"stays", b"a-value-of-known-length", Durability::Kernel)
            .await
            .unwrap();
        v.maybe_rotate(4096).await.unwrap();
        for i in 0..3u32 {
            v.set(
                format!("dead{i}").as_bytes(),
                b"a-longer-replacement-value",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        v.flush().await.unwrap();
        let reclaimable = *segment_ids(&v)
            .iter()
            .find(|&&id| id != half_empty && id != v.inner.active.borrow().id)
            .expect("a second sealed segment");

        // Bounded: the reclaimable segment must be reached in as many ticks
        // as there are segments, not eventually and not never.
        let mut compacted = Vec::new();
        for _ in 0..segment_ids(&v).len() {
            match v.maybe_compact().await.unwrap() {
                Some(id) => compacted.push(id),
                None => break,
            }
        }
        assert!(
            compacted.contains(&reclaimable),
            "the reclaimable segment was reached: {compacted:?}"
        );
        assert!(
            !compacted.contains(&half_empty),
            "the segment with nothing to recover was not reported as compacted: {compacted:?}"
        );
        assert!(
            segment_ids(&v).contains(&half_empty),
            "and it is still there, holding its live record"
        );
        assert_eq!(
            v.get(b"alive").await.unwrap().as_deref(),
            Some(&b"a-value-of-known-length"[..])
        );
        for i in 0..3u32 {
            assert_eq!(
                v.get(format!("dead{i}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(&b"a-longer-replacement-value"[..])
            );
        }
        assert_eq!(
            v.get(b"stays").await.unwrap().as_deref(),
            Some(&b"a-value-of-known-length"[..])
        );
    }

    #[tokio::test]
    async fn a_deleted_key_is_given_back_once_and_not_again() {
        // A tombstone has to be carried forward while the key stays deleted,
        // so it is written again, not given back. Counting it as freed would
        // hand the same bytes back on every pass and on every restart.
        //
        // The receipt is what is asserted here, not the telemetry: the
        // counters are process-global, so a delta is only trustworthy in the
        // binary that reclaims alone.
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        for i in 0..4u32 {
            v.set(
                format!("k{i}").as_bytes(),
                b"a-value-of-known-length",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        for i in 0..4u32 {
            v.del(format!("k{i}").as_bytes(), Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();

        let first = v.reclaim_rewrite_phase_stats().await.unwrap();
        assert!(first.reclaimed_bytes > 0, "{first:?}");

        let second = v.reclaim_rewrite_phase_stats().await.unwrap();
        assert_eq!(second.reclaimed_bytes, 0, "{second:?}");
        assert_eq!(second.completed_segments, 0, "{second:?}");

        // Nor across a restart: the tombstones are still needed, and still
        // not something to give back. Reading them to find that out is work,
        // and is reported as work.
        drop(v);
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        let reopened = v.reclaim_rewrite_phase_stats().await.unwrap();
        assert_eq!(reopened.reclaimed_bytes, 0, "{reopened:?}");
        assert_eq!(reopened.completed_segments, 0, "{reopened:?}");
        assert!(
            reopened.scanned_bytes > 0,
            "the verification read is work and is reported: {reopened:?}"
        );
        for i in 0..4u32 {
            assert_eq!(v.get(format!("k{i}").as_bytes()).await.unwrap(), None);
        }
    }

    #[tokio::test]
    async fn a_reclaim_that_fails_part_way_reports_no_success() {
        // A receipt is for work that finished. When one segment cannot be
        // finished the call is an error, not an `Ok` describing the segments
        // before it - and those stay finished, because they really were.
        use crate::failpoint::{
            ReclaimFailpoint, arm_reclaim_at, disarm_reclaim_at, fired_reclaim_at,
        };
        let dir = TempDir::new().unwrap();
        let (v, targets) = segments_with_live_and_dead(dir.path()).await;
        assert!(targets.len() >= 2, "{targets:?}");
        // The order comes from the store, not from an assumption about it: the
        // first segment the pass reaches finishes, and the next one is stopped.
        let plan = v.reclaim_plan();
        let (first, stopped) = (plan[0].0, plan[1].0);
        let key = crate::failpoint::file_key(&plan[1].1);
        arm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);

        let failed = v.reclaim_all_dead_stats().await;
        // Disarmed before the assertions: the key is an `Arc` address, and
        // leaving it armed would stop a reclaim in another test once the
        // allocator reuses it.
        disarm_reclaim_at(ReclaimFailpoint::SourceUnlink, key);
        assert!(failed.is_err(), "{failed:?}");
        assert!(fired_reclaim_at(ReclaimFailpoint::SourceUnlink, key));
        // The segment that finished is gone from disk and from the
        // inventory; the one whose unlink failed is still in both, so a
        // later pass tries it again rather than passing over a file that is
        // still there.
        assert!(
            !segment_path(dir.path(), first).exists(),
            "the segment that finished stays finished"
        );
        assert!(
            segment_path(dir.path(), stopped).exists() && segment_ids(&v).contains(&stopped),
            "the segment whose unlink failed is still on disk and still known, \
             so a later pass tries it again"
        );
        // What the counters were credited with is asserted in
        // `tests/reclaim_counters.rs`, which has a process to itself: they
        // are process-global, and every other test in this binary moves
        // them.
    }

    /// The store directory as the sync log names it.
    fn dir_id(dir: &std::path::Path) -> (u64, u64) {
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::metadata(dir).unwrap();
        (m.dev(), m.ino())
    }

    /// A store whose first segment holds only overwritten records: its
    /// compaction moves nothing, so it rotates nothing, and every directory
    /// sync it makes is the one for the removal.
    async fn a_segment_with_only_dead_records(dir: &std::path::Path) -> (VLog, u16) {
        let v = VLog::open_with_max_segment(dir, 256).await.unwrap();
        let value = b"a-value-of-known-length";
        for key in [b"a", b"b"] {
            v.set(key, value, Durability::Kernel).await.unwrap();
        }
        for key in [b"a", b"b"] {
            v.set(key, b"a-longer-replacement-value", Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        let first = segment_ids(&v)[0];
        assert!(segment_ids(&v).len() > 1, "the overwrites rotated");
        (v, first)
    }

    #[tokio::test]
    async fn a_compacted_segment_is_removed_durably() {
        let dir = TempDir::new().unwrap();
        let (v, first) = a_segment_with_only_dead_records(dir.path()).await;
        let segments = segment_ids(&v).len();
        let mark = skeg_platform::sync_log::mark();
        v.compact_segment(first).await.unwrap();
        assert_eq!(
            segment_ids(&v).len(),
            segments - 1,
            "nothing was moved, nothing rotated"
        );
        assert!(!segment_path(dir.path(), first).exists());
        assert!(
            !skeg_platform::sync_log::since(mark, &[dir_id(dir.path())]).is_empty(),
            "the unlink is only in the page cache until the directory is synced"
        );
    }

    #[tokio::test]
    async fn a_removal_whose_sync_fails_is_tried_again() {
        use crate::failpoint::{
            ReclaimFailpoint, arm_reclaim_at, disarm_reclaim_at, fired_reclaim_at,
        };
        let dir = TempDir::new().unwrap();
        let (v, first) = a_segment_with_only_dead_records(dir.path()).await;
        let key = crate::failpoint::file_key(&segment_file_of(&v, first));
        arm_reclaim_at(ReclaimFailpoint::SourceRemovalSync, key);
        let failed = v.compact_segment(first).await;
        disarm_reclaim_at(ReclaimFailpoint::SourceRemovalSync, key);
        assert!(failed.is_err(), "{failed:?}");
        assert!(fired_reclaim_at(ReclaimFailpoint::SourceRemovalSync, key));
        // The sync comes after the unlink, and its failure keeps the segment
        // known: the name is gone, the removal is not yet durable.
        assert!(
            !segment_path(dir.path(), first).exists(),
            "the unlink came first"
        );
        assert!(
            segment_ids(&v).contains(&first),
            "a later pass has to finish it"
        );
        assert_eq!(
            v.get(b"a").await.unwrap().as_deref(),
            Some(&b"a-longer-replacement-value"[..])
        );

        let mark = skeg_platform::sync_log::mark();
        v.compact_segment(first).await.unwrap();
        assert!(!segment_ids(&v).contains(&first));
        assert!(!skeg_platform::sync_log::since(mark, &[dir_id(dir.path())]).is_empty());
    }

    #[tokio::test]
    async fn a_snapshot_that_cannot_be_removed_stops_the_compaction() {
        // A snapshot written before the compaction names the keys the source
        // held; one that stays on disk keeps them there.
        let dir = TempDir::new().unwrap();
        let (v, first) = a_segment_with_only_dead_records(dir.path()).await;
        let blocker = crate::snapshot::snapshot_path(dir.path());
        std::fs::create_dir(&blocker).unwrap();
        std::fs::write(blocker.join("held"), b"x").unwrap();
        let failed = v.compact_segment(first).await;
        assert!(failed.is_err(), "{failed:?}");
        assert!(
            segment_ids(&v).contains(&first),
            "a later pass has to finish it"
        );

        std::fs::remove_dir_all(&blocker).unwrap();
        v.compact_segment(first).await.unwrap();
        assert!(!segment_ids(&v).contains(&first));
        assert!(!segment_path(dir.path(), first).exists());
    }

    #[tokio::test]
    async fn a_snapshot_never_lands_naming_a_segment_a_compaction_removed() {
        // The capture names the source's live records; the compaction moves
        // them, unlinks the source and removes the old snapshot while this
        // one is between its capture and its write. What lands must not
        // name the source: its keys would stay on disk past the erasure.
        let dir = TempDir::new().unwrap();
        let (v, targets) = segments_with_live_and_dead(dir.path()).await;
        let source = targets[0];
        assert!(
            v.inner
                .index
                .borrow()
                .iter()
                .any(|(_, e)| e.segment_id == source),
            "the capture must name the source"
        );
        use crate::failpoint::snapshot_gate::{Point, close, entered};
        let gate = close(dir.path(), Point::BeforeLock);
        let parked = entered(dir.path(), Point::BeforeLock);
        let (written, ()) = tokio::join!(v.write_snapshot(), async {
            while entered(dir.path(), Point::BeforeLock) == parked {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
            v.compact_segment(source).await.unwrap();
            assert!(!segment_path(dir.path(), source).exists());
            drop(gate);
        });
        written.unwrap();
        let landed = crate::snapshot::read(dir.path()).expect("a snapshot landed");
        let ids = segment_ids(&v);
        let stale: Vec<_> = landed
            .entries
            .iter()
            .filter(|(_, e)| !ids.contains(&e.segment_id))
            .map(|(k, e)| (String::from_utf8_lossy(k).into_owned(), e.segment_id))
            .collect();
        assert!(
            stale.is_empty(),
            "the snapshot names removed segments: {stale:?}"
        );
    }

    #[tokio::test]
    async fn a_compaction_does_not_remove_the_snapshot_under_a_write_in_flight() {
        // The write has passed its check and holds the snapshot lock. The
        // compaction can unlink its source, but not remove the old snapshot
        // until the write has landed - or the write would land after the
        // removal, naming the source.
        let dir = TempDir::new().unwrap();
        let (v, targets) = segments_with_live_and_dead(dir.path()).await;
        let source = targets[0];
        use crate::failpoint::snapshot_gate::{Point, close, entered};
        let gate = close(dir.path(), Point::Holding);
        let parked = entered(dir.path(), Point::Holding);
        let (written, ()) = tokio::join!(v.write_snapshot(), async {
            while entered(dir.path(), Point::Holding) == parked {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
            let compaction = v.compact_segment(source);
            tokio::pin!(compaction);
            // Bounded only so a compaction that never waits is given every
            // chance to finish first; one that waits for the lock cannot.
            let finished_first =
                tokio::time::timeout(std::time::Duration::from_millis(200), &mut compaction)
                    .await
                    .is_ok();
            drop(gate);
            if !finished_first {
                compaction.await.unwrap();
            }
        });
        written.unwrap();
        let ids = segment_ids(&v);
        assert!(!ids.contains(&source));
        if let Some(landed) = crate::snapshot::read(dir.path()) {
            let stale: Vec<_> = landed
                .entries
                .iter()
                .filter(|(_, e)| !ids.contains(&e.segment_id))
                .map(|(_, e)| e.segment_id)
                .collect();
            assert!(
                stale.is_empty(),
                "the snapshot names removed segments: {stale:?}"
            );
        }
    }

    /// `segment_at` over a hand-built inventory: holes (ids present but not
    /// contiguous), the two extremes (first and last id), a missing id
    /// (never issued, and one issued then removed), and an empty inventory.
    /// The rest of the module trusts this function to be correct wherever
    /// the real inventory is sorted; this is where that trust is earned.
    #[test]
    fn segment_at_holes_extremes_and_absence() {
        let scratch = TempDir::new().unwrap();
        let seg = |id: u16| ReadSegment {
            id,
            file: Arc::new(
                PlatformFile::create(&scratch.path().join(format!("{id}.tmp"))).unwrap(),
            ),
            live: Cell::new(0),
            used: Cell::new(0),
            tombs: Cell::new(0),
            verified: Cell::new(false),
            _credit: None,
        };
        let segs = vec![seg(0), seg(1), seg(3), seg(7), seg(65_535)];
        assert!(segment_at(&[], 0).is_none(), "empty inventory");
        assert_eq!(segment_at(&segs, 0).map(|s| s.id), Some(0), "first id");
        assert_eq!(
            segment_at(&segs, 65_535).map(|s| s.id),
            Some(65_535),
            "last id, the u16 extreme"
        );
        assert_eq!(
            segment_at(&segs, 3).map(|s| s.id),
            Some(3),
            "an id after a hole"
        );
        for missing in [2u16, 4, 5, 6, 8, 65_534] {
            assert!(
                segment_at(&segs, missing).is_none(),
                "id {missing} sits in a hole and must not be found"
            );
        }
    }

    /// The real inventory, not a hand-built one: rotate into several small
    /// segments, remove a MIDDLE one by compaction (not the first, not the
    /// last), and confirm every lookup path - reads on both sides of the
    /// hole, the segment list, and the same reads again after a reopen -
    /// still finds exactly what is still there and nothing that is not.
    #[tokio::test]
    async fn a_removed_middle_segment_leaves_a_hole_every_lookup_survives() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 512).await.unwrap();
        for i in 0u32..60 {
            v.set(
                format!("k{i:04}").as_bytes(),
                b"some-value-bytes",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        let ids = segment_ids(&v);
        assert!(ids.len() >= 3, "need at least a first, a middle and a last");

        // Keys 0..20 and 40..60 stay live; 20..40 all die, so only the
        // segments that hold nothing but middle keys become fully dead and
        // reclaimable, leaving the first and last segments untouched: a hole
        // with survivors on both sides, not a collapse to nothing.
        for i in 20u32..40 {
            v.del(format!("k{i:04}").as_bytes(), Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        v.reclaim_all_dead().await.unwrap();
        v.flush().await.unwrap();

        // A real hole: some surviving id is followed by a surviving id more
        // than one past it. Proves the surviving ids are not contiguous,
        // which is the shape `segment_at` has to handle - not that reclaim
        // shrank the count, which churn from the deletes themselves (their
        // own tombstones rotate segments too) makes a noisy comparison.
        let remaining = segment_ids(&v);
        assert!(
            remaining.windows(2).any(|w| w[1] > w[0] + 1),
            "no gap in the surviving ids: {remaining:?} (before: {ids:?})"
        );
        for i in 0u32..20 {
            assert_eq!(
                v.get(format!("k{i:04}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(b"some-value-bytes".as_slice()),
                "key {i}, before the hole"
            );
        }
        for i in 40u32..60 {
            assert_eq!(
                v.get(format!("k{i:04}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(b"some-value-bytes".as_slice()),
                "key {i}, after the hole"
            );
        }

        // Fresh data, spread by the same rotation, so there is something to
        // read on both sides of whatever hole the reclaim left.
        for i in 0u32..60 {
            v.set(
                format!("j{i:04}").as_bytes(),
                b"after-the-hole",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        for i in 0u32..60 {
            assert_eq!(
                v.get(format!("j{i:04}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(b"after-the-hole".as_slice()),
                "key {i} unreadable with a hole in the segment inventory"
            );
        }
        drop(v);
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0u32..60 {
            assert_eq!(
                v.get(format!("j{i:04}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(b"after-the-hole".as_slice()),
                "key {i} unreadable after reopening with a hole in the inventory"
            );
        }
    }

    /// `segment_at`'s binary search against the linear scan it replaced, at
    /// 1 and a few segments (where a scan was already fast, so the question
    /// is whether the search costs anything there) up to many (where the
    /// scan was the thing this exists to fix). Every id in the inventory is
    /// looked up once per round, in a fixed pseudo-random order so no branch
    /// predictor gets to memorise a pattern; the target rotates too, hits
    /// and misses both counted.
    ///
    /// `cargo test --release --locked -p skeg-core --lib
    /// segment_lookup_cost_by_inventory_size -- --ignored --nocapture`
    #[test]
    #[ignore = "release timing diagnostic; run explicitly"]
    fn segment_lookup_cost_by_inventory_size() {
        fn linear_scan(segs: &[ReadSegment], id: u16) -> Option<&ReadSegment> {
            segs.iter().find(|s| s.id == id)
        }
        let scratch = TempDir::new().unwrap();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        println!("inventory size, ns/lookup, binary search vs linear scan");
        println!("  {:>8} {:>12} {:>12}", "n", "binary", "linear");
        for n in [1usize, 4, 16, 64, 256, 1024, 4096] {
            // Ids spread out (id = index * 3) so most lookups in between are
            // real misses, not just "the array has a hole at every other
            // slot" - a shape a branch predictor could learn.
            let segs: Vec<ReadSegment> = (0..n)
                .map(|i| {
                    let id = u16::try_from(i * 3).unwrap_or(u16::MAX);
                    ReadSegment {
                        id,
                        file: Arc::new(
                            PlatformFile::create(&scratch.path().join(format!("{i}-{n}.tmp")))
                                .unwrap(),
                        ),
                        live: Cell::new(0),
                        used: Cell::new(0),
                        tombs: Cell::new(0),
                        verified: Cell::new(false),
                        _credit: None,
                    }
                })
                .collect();
            let targets: Vec<u16> = (0..20_000)
                .map(|_| (next() % (n as u64 * 3 + 3)) as u16)
                .collect();

            let at = std::time::Instant::now();
            let mut sink = 0usize;
            for &id in &targets {
                sink += usize::from(segment_at(&segs, id).is_some());
            }
            let binary_ns = at.elapsed().as_nanos() as f64 / targets.len() as f64;

            let at = std::time::Instant::now();
            for &id in &targets {
                sink += usize::from(linear_scan(&segs, id).is_some());
            }
            let linear_ns = at.elapsed().as_nanos() as f64 / targets.len() as f64;

            std::hint::black_box(sink);
            println!("  {n:>8} {binary_ns:>12.1} {linear_ns:>12.1}");
        }
    }

    #[tokio::test]
    async fn reclaim_all_dead_spans_many_segments() {
        let dir = TempDir::new().unwrap();
        // Small segments so a few hundred keys spread over many sealed segments;
        // deleting half leaves dead bytes in most of them, so reclaim must
        // compact many segments in one pass (the multi-segment path).
        let v = VLog::open_with_max_segment(dir.path(), 512).await.unwrap();
        for i in 0u32..400 {
            v.set(
                format!("k{i:04}").as_bytes(),
                b"some-value-bytes",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        assert!(v.segment_count() > 5, "expected many segments");
        // Delete every even key: dead bytes scattered across most segments.
        for i in (0u32..400).step_by(2) {
            v.del(format!("k{i:04}").as_bytes(), Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();

        let freed = v.reclaim_all_dead().await.unwrap();
        assert!(freed > 0, "reclaimed bytes across segments");
        v.flush().await.unwrap();

        // Survivors (odd keys) intact, deleted (even) gone.
        for i in 0u32..400 {
            let got = v.get(format!("k{i:04}").as_bytes()).await.unwrap();
            if i % 2 == 0 {
                assert_eq!(got, None, "even key {i} should be gone");
            } else {
                assert_eq!(
                    got.as_deref(),
                    Some(b"some-value-bytes".as_slice()),
                    "odd key {i}"
                );
            }
        }
        // Reopen: the compacted layout is consistent on disk.
        drop(v);
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(
            v.get(b"k0001").await.unwrap().as_deref(),
            Some(b"some-value-bytes".as_slice())
        );
        assert_eq!(v.get(b"k0000").await.unwrap(), None);
    }

    #[tokio::test]
    async fn reclaim_races_the_background_compactor_without_erroring() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 512).await.unwrap();
        for i in 0u32..400 {
            v.set(
                format!("k{i:04}").as_bytes(),
                b"some-value-bytes",
                Durability::Kernel,
            )
            .await
            .unwrap();
        }
        // Delete 3 of every 4 so segments are well past the 50% dead the
        // background `maybe_compact` needs, and it targets the same segments
        // `reclaim_all_dead` does.
        for i in 0u32..400 {
            if i % 4 != 0 {
                v.del(format!("k{i:04}").as_bytes(), Durability::Kernel)
                    .await
                    .unwrap();
            }
        }
        v.flush().await.unwrap();

        // join! polls both on this one task, interleaving them at every await -
        // the exact contention the shard's background loop creates against a
        // reclaim. Neither must error on a segment the other already unlinked.
        let (reclaimed, compacted) = tokio::join!(v.reclaim_all_dead(), v.maybe_compact());
        reclaimed.expect("reclaim tolerates a concurrent compaction");
        compacted.expect("compaction tolerates a concurrent reclaim");
        v.flush().await.unwrap();

        for i in 0u32..400 {
            let got = v.get(format!("k{i:04}").as_bytes()).await.unwrap();
            if i % 4 == 0 {
                assert_eq!(
                    got.as_deref(),
                    Some(b"some-value-bytes".as_slice()),
                    "survivor {i}"
                );
            } else {
                assert_eq!(got, None, "deleted {i}");
            }
        }
    }

    #[tokio::test]
    async fn reclaim_all_dead_physically_removes_deleted_values() {
        let needle = b"SECRET-PII-Rossi-Mario";
        let dir = TempDir::new().unwrap();
        // Small segments so the deleted value lands in a sealed segment that
        // later rotations leave behind, i.e. the realistic case.
        let v = VLog::open_with_max_segment(dir.path(), 256).await.unwrap();
        v.set(b"subject", needle, Durability::Kernel).await.unwrap();
        // Write past a rotation so the secret's segment is sealed, not active.
        for i in 0u64..20 {
            v.set(format!("filler{i}").as_bytes(), b"x", Durability::Kernel)
                .await
                .unwrap();
        }
        v.del(b"subject", Durability::Kernel).await.unwrap();
        v.flush().await.unwrap();

        // Gone logically at once...
        assert_eq!(v.get(b"subject").await.unwrap(), None);
        // ...but the raw value bytes are still on disk (tombstone only).
        let before = raw_disk_bytes(dir.path());
        assert!(
            before.windows(needle.len()).any(|w| w == needle),
            "precondition: deleted value should still be on disk before reclaim"
        );

        let freed = v.reclaim_all_dead().await.unwrap();
        v.flush().await.unwrap();
        assert!(freed > 0, "reclaim reported bytes freed");

        // Now the bytes are physically gone, and survivors are intact.
        let after = raw_disk_bytes(dir.path());
        assert!(
            !after.windows(needle.len()).any(|w| w == needle),
            "deleted value must not survive reclaim on disk"
        );
        assert_eq!(v.get(b"subject").await.unwrap(), None, "still deleted");
        for i in 0u64..20 {
            assert_eq!(
                v.get(format!("filler{i}").as_bytes())
                    .await
                    .unwrap()
                    .as_deref(),
                Some(b"x".as_slice()),
                "reclaim kept live survivors"
            );
        }
        // Survives a reopen: reclaim rewrote the segments, it did not just hide.
        drop(v);
        let v = VLog::open(dir.path()).await.unwrap();
        assert!(
            !raw_disk_bytes(dir.path())
                .windows(needle.len())
                .any(|w| w == needle),
            "value stays gone after reopen"
        );
        assert_eq!(v.get(b"subject").await.unwrap(), None);
    }

    #[tokio::test]
    async fn test_segment_rotation() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 512).await.unwrap();
        for i in 0u64..20 {
            v.set(format!("rk{i}").as_bytes(), b"value", Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        assert!(v.segment_count() >= 2, "expected rotation");
        for i in 0u64..20 {
            let got = v.get(format!("rk{i}").as_bytes()).await.unwrap();
            assert_eq!(got.as_deref(), Some(b"value".as_slice()));
        }
    }

    #[tokio::test]
    async fn test_rotation_survives_recovery() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 512).await.unwrap();
            for i in 0u64..20 {
                v.set(format!("rk{i}").as_bytes(), b"value", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.flush().await.unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0u64..20 {
            let got = v.get(format!("rk{i}").as_bytes()).await.unwrap();
            assert_eq!(got.as_deref(), Some(b"value".as_slice()));
        }
    }

    #[tokio::test]
    async fn test_cache_hit_after_set() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"k", b"v", Durability::Kernel).await.unwrap();
        let reads_before = v.disk_reads();
        let got = v.get(b"k").await.unwrap();
        assert_eq!(got.as_deref(), Some(b"v".as_slice()));
        assert_eq!(
            v.disk_reads(),
            reads_before,
            "cache hit must not touch disk"
        );
    }

    #[tokio::test]
    async fn test_cache_miss_triggers_disk_read() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(b"k", b"v", Durability::Kernel).await.unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(v.disk_reads(), 0);
        let got = v.get(b"k").await.unwrap();
        assert_eq!(got.as_deref(), Some(b"v".as_slice()));
        assert_eq!(v.disk_reads(), 1, "cold miss must read the disk once");
        let got2 = v.get(b"k").await.unwrap();
        assert_eq!(got2.as_deref(), Some(b"v".as_slice()));
        assert_eq!(v.disk_reads(), 1, "warm hit must not touch disk");
    }

    /// A bulk scan must not evict the hot keys it does not care about.
    ///
    /// Warming a vindex's payload index reads every stored blob once. Doing it
    /// through the normal `get` put all 471.918 of them in the hot-key cache
    /// (97 MB on that corpus), which is both a copy of data the caller is about
    /// to hold in its own index and, past the byte budget, an eviction of
    /// whatever was actually hot.
    #[tokio::test]
    async fn uncached_get_reads_without_populating_the_cache() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            for i in 0..8u32 {
                v.set(format!("k{i}").as_bytes(), b"v", Durability::Kernel)
                    .await
                    .unwrap();
            }
        }
        let v = VLog::open(dir.path()).await.unwrap();
        let hot = b"k0";
        assert_eq!(v.get(hot).await.unwrap().as_deref(), Some(b"v".as_slice()));
        let after_hot = v.disk_reads();

        for i in 1..8u32 {
            let got = v.get_uncached(format!("k{i}").as_bytes()).await.unwrap();
            assert_eq!(
                got.as_deref(),
                Some(b"v".as_slice()),
                "the scan must still read values"
            );
        }
        assert_eq!(
            v.disk_reads() - after_hot,
            7,
            "each scanned key is read once"
        );

        // Re-reading a scanned key still costs a disk read: it was never cached.
        let before = v.disk_reads();
        assert_eq!(
            v.get_uncached(b"k1").await.unwrap().as_deref(),
            Some(b"v".as_slice())
        );
        assert_eq!(
            v.disk_reads() - before,
            1,
            "the scan must leave nothing behind"
        );

        // The key that was hot before the scan is still cached.
        let before = v.disk_reads();
        assert_eq!(v.get(hot).await.unwrap().as_deref(), Some(b"v".as_slice()));
        assert_eq!(v.disk_reads(), before, "the scan must not evict a hot key");
    }

    /// A bulk write must not evict the working set to cache what it wrote.
    ///
    /// `set_many` is the batch primitive: nobody writes 2000 keys expecting to
    /// read them back immediately, but the cache has a byte budget, and
    /// inserting the batch pushes out whatever was genuinely hot. Loading
    /// 669.405 keys into a real store filled the 256 MB budget and evicted
    /// 150.760 entries.
    ///
    /// Skipping the insert is not enough on its own: a key already in the cache
    /// would keep its old value and be served stale. The entry has to go.
    #[tokio::test]
    async fn set_many_cache_invalidation_does_not_accumulate_fifo_keys() {
        // `set_many` invalidates each key it overwrites, and a read caches it
        // again. Nothing here pushes the cache near its budget, so no eviction
        // ever runs: if invalidation left its token behind, the queues would
        // grow for as long as the store is written to.
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        // A small cache, so the ceiling on stale queue storage is a kilobyte
        // and these rounds cross it many times over. With the shipped budget
        // the same proof would need half a million writes.
        v.shrink_cache_for_test(64 * 1024);
        // One key that stays cached throughout. Without it the cache empties on
        // every invalidation, and an empty cache drops its queues whole - which
        // would leave the bound this test is about untested.
        v.set(b"resident", b"stays", Durability::Relaxed)
            .await
            .unwrap();
        assert!(v.get(b"resident").await.unwrap().is_some());
        for round in 0..2_000u32 {
            let value = round.to_le_bytes();
            v.set_many(&[(b"subject", &value[..])], Durability::Relaxed)
                .await
                .unwrap();
            assert_eq!(
                v.get(b"subject").await.unwrap().as_deref(),
                Some(&value[..]),
                "round {round} must read back what it wrote"
            );
            if round % 100 == 0 {
                assert!(
                    v.get(b"resident").await.unwrap().is_some(),
                    "the resident key must stay cached, or the queues empty"
                );
                let (tokens, bytes, stale, ceiling) = v.cache_queue_state();
                assert!(
                    stale <= ceiling,
                    "round {round}: stale {stale} over the ceiling {ceiling}"
                );
                assert!(
                    bytes <= ceiling + 4096,
                    "round {round}: the queues hold {bytes} bytes in {tokens} tokens"
                );
            }
        }
    }

    #[tokio::test]
    async fn delete_and_reinsert_cache_churn_stays_bounded() {
        // set, get, del, over and over on one key. The delete path invalidates
        // the cache entry too, so this is the same churn from the other side -
        // and the tenant counters must come back to zero when the last delete
        // leaves nothing cached.
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        // Small, and with a resident key, for the same two reasons as the test
        // above.
        v.shrink_cache_for_test(64 * 1024);
        v.set(b"resident", b"stays", Durability::Relaxed)
            .await
            .unwrap();
        assert!(v.get(b"resident").await.unwrap().is_some());
        // Both keys are short, so both are charged to the unscoped tenant: what
        // the churn must not change is this figure.
        let charged_for_the_resident = v.tenant_cache_bytes(tenant_from_key(b"resident"));
        assert!(charged_for_the_resident > 0);
        for round in 0..2_000u32 {
            let value = round.to_le_bytes();
            v.set(b"subject", &value, Durability::Relaxed)
                .await
                .unwrap();
            assert_eq!(
                v.get(b"subject").await.unwrap().as_deref(),
                Some(&value[..])
            );
            assert!(v.del(b"subject", Durability::Relaxed).await.unwrap());
            if round % 100 == 0 {
                assert!(
                    v.get(b"resident").await.unwrap().is_some(),
                    "the resident key must stay cached, or the queues empty"
                );
                let (_, bytes, stale, ceiling) = v.cache_queue_state();
                assert!(
                    stale <= ceiling,
                    "round {round}: stale {stale} over the ceiling {ceiling}"
                );
                assert!(
                    bytes <= ceiling + 4096,
                    "round {round}: the queues hold {bytes} bytes"
                );
            }
        }
        assert_eq!(v.get(b"subject").await.unwrap(), None);
        assert_eq!(
            v.tenant_cache_bytes(tenant_from_key(b"resident")),
            charged_for_the_resident,
            "two thousand rounds of set/get/del must leave the charge exactly \
             where it started: the resident entry and nothing else"
        );
    }

    #[tokio::test]
    async fn a_batch_write_evicts_its_keys_from_the_cache_instead_of_filling_it() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();

        // A hot key, read so it is cached, then overwritten by a batch.
        v.set(b"hot", b"old", Durability::Kernel).await.unwrap();
        assert_eq!(
            v.get(b"hot").await.unwrap().as_deref(),
            Some(b"old".as_slice())
        );
        let reads_before = v.disk_reads();
        assert_eq!(
            v.get(b"hot").await.unwrap().as_deref(),
            Some(b"old".as_slice())
        );
        assert_eq!(
            v.disk_reads(),
            reads_before,
            "the key must be cached to start with"
        );

        let pairs: Vec<(&[u8], &[u8])> = vec![(b"hot", b"new"), (b"bulk1", b"a"), (b"bulk2", b"b")];
        v.set_many(&pairs, Durability::Kernel).await.unwrap();

        // Correctness first: the overwrite must be what a reader sees.
        assert_eq!(
            v.get(b"hot").await.unwrap().as_deref(),
            Some(b"new".as_slice()),
            "the batch overwrote the key and a cached copy served the old value"
        );

        // And the batch must not have left its own keys behind.
        let before = v.disk_reads();
        assert_eq!(
            v.get_uncached(b"bulk2").await.unwrap().as_deref(),
            Some(b"b".as_slice())
        );
        assert_eq!(
            v.disk_reads() - before,
            1,
            "the batch cached a key nobody had asked for"
        );
    }

    // ── compaction ───────────────────────────────────────────────────────────

    /// Fill segment 0 with `n` keys, then rotate so segment 0 is sealed.
    async fn fill_and_rotate(v: &VLog, n: u64, prefix: &str) {
        for i in 0..n {
            v.set(format!("{prefix}{i}").as_bytes(), b"x", Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
    }

    #[tokio::test]
    async fn test_live_ratio_estimator() {
        let dir = TempDir::new().unwrap();
        // Small segments so a handful of keys seal segment 0.
        let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
        fill_and_rotate(&v, 30, "k").await;
        // No candidate yet: segment 0 is all live.
        assert_eq!(v.pick_compaction_candidate(COMPACTION_LIVE_RATIO), None);
        // Overwrite every key; the new records land in later segments, so
        // segment 0's live bytes collapse.
        for i in 0u64..30 {
            v.set(format!("k{i}").as_bytes(), b"y", Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        assert_eq!(
            v.pick_compaction_candidate(COMPACTION_LIVE_RATIO),
            Some(0),
            "segment 0 is now mostly dead and must be a candidate",
        );
    }

    #[tokio::test]
    async fn test_compaction_removes_dead() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
        fill_and_rotate(&v, 30, "k").await;
        for i in 0u64..30 {
            v.set(format!("k{i}").as_bytes(), b"y", Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();

        let segs_before = v.segment_count();
        let moved = v.compact_segment(0).await.unwrap();
        // Every record in segment 0 was superseded: nothing live to relocate.
        assert_eq!(moved, 0, "all of segment 0 was dead");
        assert_eq!(v.segment_count(), segs_before - 1, "source segment removed");
        // Data is still intact.
        for i in 0u64..30 {
            let got = v.get(format!("k{i}").as_bytes()).await.unwrap();
            assert_eq!(got.as_deref(), Some(b"y".as_slice()));
        }
    }

    #[tokio::test]
    async fn test_compaction_relocates_live() {
        let dir = TempDir::new().unwrap();
        // 1024-byte segments hold 8 fixed-128-byte records each: segment 0 ends
        // up holding exactly k0..k7.
        let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
        for i in 0u64..16 {
            v.set(format!("k{i}").as_bytes(), b"x", Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();
        // Overwrite k0..k3: those four records in segment 0 become dead, k4..k7
        // stay live there.
        for i in 0u64..4 {
            v.set(format!("k{i}").as_bytes(), b"new", Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();

        let moved = v.compact_segment(0).await.unwrap();
        assert_eq!(
            moved, 4,
            "the 4 still-live keys of segment 0 must be relocated"
        );
        // All keys readable, with the right values.
        for i in 0u64..16 {
            let got = v.get(format!("k{i}").as_bytes()).await.unwrap();
            let expect: &[u8] = if i < 4 { b"new" } else { b"x" };
            assert_eq!(got.as_deref(), Some(expect), "key k{i}");
        }
    }

    #[tokio::test]
    async fn test_compaction_index_consistency_after_recovery() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
            fill_and_rotate(&v, 20, "k").await;
            for i in 0u64..10 {
                v.set(format!("k{i}").as_bytes(), b"new", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.flush().await.unwrap();
            v.compact_segment(0).await.unwrap();
            v.flush().await.unwrap();
        }
        // Re-open: the relocated records must win over the (now deleted) originals.
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0u64..20 {
            let got = v.get(format!("k{i}").as_bytes()).await.unwrap();
            let expect: &[u8] = if i < 10 { b"new" } else { b"x" };
            assert_eq!(got.as_deref(), Some(expect), "key k{i} after recovery");
        }
    }

    #[tokio::test]
    async fn test_compaction_concurrent_set() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
        fill_and_rotate(&v, 20, "k").await;

        // Compact segment 0 while concurrently overwriting one of its live keys.
        // The recheck-CAS must ensure the concurrent SET wins, never the
        // relocated stale copy.
        let (compact_res, set_res) = tokio::join!(
            v.compact_segment(0),
            v.set(b"k5", b"WINNER", Durability::Kernel),
        );
        compact_res.unwrap();
        set_res.unwrap();

        assert_eq!(
            v.get(b"k5").await.unwrap().as_deref(),
            Some(b"WINNER".as_slice())
        );

        // And it survives recovery.
        v.flush().await.unwrap();
        drop(v);
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(
            v.get(b"k5").await.unwrap().as_deref(),
            Some(b"WINNER".as_slice())
        );
    }

    #[tokio::test]
    async fn test_compaction_preserves_tombstone() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
            v.set(b"doomed", b"v", Durability::Kernel).await.unwrap();
            fill_and_rotate(&v, 20, "k").await; // seal segment 0 with `doomed` in it
            v.del(b"doomed", Durability::Kernel).await.unwrap(); // tombstone in a later segment
            v.flush().await.unwrap();
            // Compact segment 0: it still holds the original `doomed` record.
            v.compact_segment(0).await.unwrap();
            v.flush().await.unwrap();
        }
        // After recovery the key must stay deleted: the tombstone outranks the
        // relocated original by timestamp.
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(
            v.get(b"doomed").await.unwrap(),
            None,
            "deleted key must stay deleted"
        );
    }

    #[tokio::test]
    async fn test_maybe_compact_picks_and_runs() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
        fill_and_rotate(&v, 30, "k").await;
        // Overwrite every key, so all of the early sealed segments go dead.
        for i in 0u64..30 {
            v.set(format!("k{i}").as_bytes(), b"y", Durability::Kernel)
                .await
                .unwrap();
        }
        v.flush().await.unwrap();

        // The first call must pick the oldest dead segment.
        assert_eq!(v.maybe_compact().await.unwrap(), Some(0));

        // Draining all candidates eventually leaves nothing to compact.
        let mut guard = 0;
        while v.maybe_compact().await.unwrap().is_some() {
            guard += 1;
            assert!(guard < 100, "compaction did not converge");
        }
        // All data is intact afterwards.
        for i in 0u64..30 {
            let got = v.get(format!("k{i}").as_bytes()).await.unwrap();
            assert_eq!(got.as_deref(), Some(b"y".as_slice()), "key k{i}");
        }
    }

    // ── index snapshot ────────────────────────────────────────────────────────

    #[tokio::test]
    async fn test_snapshot_fast_recovery() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            for i in 0u64..50 {
                v.set(
                    format!("k{i}").as_bytes(),
                    format!("v{i}").as_bytes(),
                    Durability::Kernel,
                )
                .await
                .unwrap();
            }
            v.flush().await.unwrap();
            v.write_snapshot().await.unwrap();
        }
        assert!(
            crate::snapshot::read(dir.path()).is_some(),
            "snapshot file must exist"
        );
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(v.len(), 50);
        for i in 0u64..50 {
            let got = v.get(format!("k{i}").as_bytes()).await.unwrap();
            assert_eq!(got.as_deref(), Some(format!("v{i}").as_bytes()));
        }
    }

    #[tokio::test]
    async fn test_snapshot_post_writes_recovered() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            for i in 0u64..20 {
                v.set(format!("k{i}").as_bytes(), b"old", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.flush().await.unwrap();
            v.write_snapshot().await.unwrap();
            // Writes after the snapshot: new keys, an overwrite, a delete.
            for i in 20u64..30 {
                v.set(format!("k{i}").as_bytes(), b"new", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.set(b"k5", b"changed", Durability::Kernel).await.unwrap();
            v.del(b"k7", Durability::Kernel).await.unwrap();
            v.flush().await.unwrap();
        }
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(
            v.get(b"k0").await.unwrap().as_deref(),
            Some(b"old".as_slice())
        );
        assert_eq!(
            v.get(b"k5").await.unwrap().as_deref(),
            Some(b"changed".as_slice())
        );
        assert_eq!(
            v.get(b"k7").await.unwrap(),
            None,
            "post-snapshot delete must persist"
        );
        assert_eq!(
            v.get(b"k25").await.unwrap().as_deref(),
            Some(b"new".as_slice())
        );
    }

    /// A store killed after a compaction removed its snapshot and before a new
    /// one was written opens by reading every segment, and it opens to what
    /// the live store held: overwrites across segments, deletions, and records
    /// the compaction moved to a later segment with their old timestamps.
    ///
    /// The kill is modelled as the death of the process, not a loss of power:
    /// `flush` has synced everything written, every call of the store has been
    /// awaited to its end and the store starts no task of its own, so nothing
    /// moves while the files are copied. The copy is what the process leaves
    /// behind; it says nothing about bytes that were never synced.
    #[tokio::test]
    async fn a_kill_after_a_retirement_and_before_the_new_snapshot_recovers_the_same_state() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
        for i in 0u64..30 {
            v.set(format!("k{i}").as_bytes(), b"first", Durability::Kernel)
                .await
                .unwrap();
        }
        v.write_snapshot().await.unwrap();
        for i in (0u64..30).step_by(2) {
            v.set(format!("k{i}").as_bytes(), b"second", Durability::Kernel)
                .await
                .unwrap();
        }
        for i in (0u64..30).step_by(5) {
            assert!(
                v.del(format!("k{i}").as_bytes(), Durability::Kernel)
                    .await
                    .unwrap()
            );
        }
        v.flush().await.unwrap();
        v.compact_segment(0).await.unwrap();
        assert!(
            crate::snapshot::read(dir.path()).is_none(),
            "the retirement removed the snapshot and nothing wrote another"
        );

        let killed = TempDir::new().unwrap();
        for entry in std::fs::read_dir(dir.path()).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), killed.path().join(entry.file_name())).unwrap();
            }
        }
        let reopened = VLog::open_with_max_segment(killed.path(), 1024)
            .await
            .unwrap();
        assert!(
            reopened.recovery_cost().full_scan,
            "no snapshot, so a full scan"
        );
        assert_eq!(reopened.len(), v.len());
        for i in 0u64..30 {
            let key = format!("k{i}");
            assert_eq!(
                reopened.get(key.as_bytes()).await.unwrap(),
                v.get(key.as_bytes()).await.unwrap(),
                "{key} recovered differently"
            );
        }
        for i in (0u64..30).step_by(5) {
            assert_eq!(
                reopened.get(format!("k{i}").as_bytes()).await.unwrap(),
                None
            );
        }
    }

    #[tokio::test]
    async fn test_snapshot_invalidated_by_compaction() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open_with_max_segment(dir.path(), 1024).await.unwrap();
            for i in 0u64..30 {
                v.set(format!("k{i}").as_bytes(), b"x", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.flush().await.unwrap();
            v.write_snapshot().await.unwrap();
            assert!(crate::snapshot::read(dir.path()).is_some());
            for i in 0u64..30 {
                v.set(format!("k{i}").as_bytes(), b"y", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.flush().await.unwrap();
            v.compact_segment(0).await.unwrap();
            assert!(
                crate::snapshot::read(dir.path()).is_none(),
                "compaction must drop the snapshot"
            );
        }
        // Recovery falls back to a full scan and is still correct.
        let v = VLog::open(dir.path()).await.unwrap();
        for i in 0u64..30 {
            assert_eq!(
                v.get(format!("k{i}").as_bytes()).await.unwrap().as_deref(),
                Some(b"y".as_slice()),
            );
        }
    }

    #[tokio::test]
    async fn test_snapshot_corrupt_falls_back_to_scan() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            for i in 0u64..20 {
                v.set(format!("k{i}").as_bytes(), b"v", Durability::Kernel)
                    .await
                    .unwrap();
            }
            v.flush().await.unwrap();
        }
        std::fs::write(
            crate::snapshot::snapshot_path(dir.path()),
            b"not a real snapshot",
        )
        .unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(v.len(), 20);
        assert_eq!(
            v.get(b"k3").await.unwrap().as_deref(),
            Some(b"v".as_slice())
        );
    }

    // ── the size the index already knows, and a read bounded by it ────────

    /// The length a read costs is available BEFORE the read: from the index,
    /// in a hashmap lookup, with no segment touched. That is what makes an
    /// egress reservation possible at all - a caller that has to fetch the
    /// value to learn how big it is has already paid for it.
    #[tokio::test]
    async fn the_record_size_comes_from_the_index_without_reading_anything() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"k", &vec![7u8; 4096], Durability::Kernel)
            .await
            .unwrap();

        let before = v.disk_reads();
        let size = v.record_size(b"k").expect("a live key has a size");
        assert_eq!(
            v.disk_reads(),
            before,
            "the size must come from the index, not from a read"
        );
        assert!(
            size as usize >= 4096,
            "the padded record must cover the value it holds: {size}"
        );
        assert_eq!(v.record_size(b"absent"), None);
    }

    /// A caller reserves for the size it measured; if the record is larger
    /// when the read happens, nothing is read and the caller is told the real
    /// size.
    #[tokio::test]
    async fn a_record_over_its_bound_is_refused_without_being_read() {
        let dir = TempDir::new().unwrap();
        {
            let v = VLog::open(dir.path()).await.unwrap();
            v.set(b"k", &vec![7u8; 64 * 1024], Durability::Kernel)
                .await
                .unwrap();
        }
        // Reopened, so the value is on disk and not in the write-through
        // cache: this test is about the read that would allocate.
        let v = VLog::open(dir.path()).await.unwrap();
        let size = v.record_size(b"k").expect("a live key has a size");

        let before = v.disk_reads();
        match v.get_bounded(b"k", size - 1).await.unwrap() {
            BoundedGet::Oversize { record_bytes } => assert_eq!(record_bytes, size),
            other => panic!("a record past its bound must be refused: {other:?}"),
        }
        assert_eq!(
            v.disk_reads(),
            before,
            "a refused read must not have read anything"
        );

        // And at its measured size it comes back whole.
        match v.get_bounded(b"k", size).await.unwrap() {
            BoundedGet::Found(value) => assert_eq!(value.len(), 64 * 1024),
            other => panic!("a record within its bound must be read: {other:?}"),
        }
    }

    /// The window the guard closes: the size is measured, ANOTHER writer
    /// overwrites the key with a larger value, and only then does the read
    /// run. The read must not allocate for the new, larger record.
    #[tokio::test]
    async fn a_value_that_grew_after_the_measurement_is_not_fetched() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        v.set(b"k", &vec![1u8; 1024], Durability::Kernel)
            .await
            .unwrap();
        let measured = v.record_size(b"k").expect("a live key has a size");

        // The concurrent write, in the window between the measurement and
        // the read.
        v.set(b"k", &vec![2u8; 512 * 1024], Durability::Kernel)
            .await
            .unwrap();

        match v.get_bounded(b"k", measured).await.unwrap() {
            BoundedGet::Oversize { record_bytes } => assert!(
                record_bytes > measured,
                "the refusal must report the size that outgrew the bound: \
                 {record_bytes} vs {measured}"
            ),
            other => panic!(
                "a value that grew past the reservation must be refused, not \
                 materialised: {other:?}"
            ),
        }
    }

    /// An absent key costs nothing and says so, rather than being reported as
    /// a zero-byte value a caller would then reserve for.
    #[tokio::test]
    async fn a_bounded_get_of_an_absent_key_is_missing_not_empty() {
        let dir = TempDir::new().unwrap();
        let v = VLog::open(dir.path()).await.unwrap();
        assert_eq!(
            v.get_bounded(b"nope", 4096).await.unwrap(),
            BoundedGet::Missing
        );
    }
}
