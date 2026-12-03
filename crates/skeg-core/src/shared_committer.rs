// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]

//! Cross-shard group committer for `DurabilityModel::DeviceGlobal`
//! platforms.
//!
//! On a platform where `sync_durable` is a device-wide barrier (Apple
//! Silicon `F_FULLFSYNC` is the reference case), letting every shard
//! own its own committer means N concurrent fsync calls all hit the
//! same hardware barrier and serialize. Benchmarking measured a
//! regression going from 1 to 4 shards because of exactly this.
//!
//! [`SharedCommitter`] is a single background task that:
//! 1. Accepts append requests from every shard on the device.
//! 2. Buckets them by file id, builds one combined write per file.
//! 3. Issues a single `sync_durable` covering every write in the
//!    batch (one barrier amortised across every shard).
//! 4. Acks each pending request with the offset + size assigned by
//!    the committer.
//!
//! The owning façade in `group_commit.rs` decides whether to use this
//! or a per-shard `PerFileCommitter` based on
//! [`skeg_platform::resolve_durability_model`].

use std::collections::HashMap;
use std::io;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use skeg_platform::PlatformFile;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio::time::{Duration, Instant, sleep_until};

use crate::commit_trigger::{WriteNow, write_now};
use crate::failpoint::{self, CommitFailpoint};
use crate::group_commit::{Durability, FlushKind, count_failure};

/// Inbox cap. Matches the design doc `SharedCommitter` budget; full
/// inbox makes `send().await` block, propagating backpressure up to
/// the connection handler (same pattern as the shard inbox). Each attached
/// file keeps one slot for its detach.
const BATCH_INBOX_CAP: usize = 8192;
/// Files attached at once, at most. Past it an attach waits for a detach,
/// holding no slot of the inbox: what is left of it stays with the writes,
/// flushes and detaches of the files admitted, however many there are.
const MAX_ATTACHED_FILES: usize = 4096;
const _: () = assert!(MAX_ATTACHED_FILES < BATCH_INBOX_CAP);
/// Soft deadline from the arrival of the first entry to the flush of
/// the batch. Picked to match the per-file committer so the
/// observable latency profile stays comparable.
const TIMER_MICROS: u64 = 200;

/// Per-process unique handle for a registered file.
type FileId = u64;
/// Reply channel handed back to the caller of `append`.
type AppendReply = oneshot::Sender<io::Result<(u64, u32)>>;
/// One entry materialised into the per-file accumulator: the bytes to
/// write and where to ack the result.
type PendingItem = (Vec<u8>, AppendReply);
/// One ack target: the assigned offset, padded size, and the reply
/// channel that owes the caller a result.
type AckSlot = (u64, u32, AppendReply);

static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(1);

enum Msg {
    Attach {
        file_id: FileId,
        file: Arc<PlatformFile>,
        initial_offset: u64,
        /// Shared with the handle, so what the loop reaches can be read
        /// without asking the loop.
        frontier: Arc<std::sync::atomic::AtomicU64>,
        reply: oneshot::Sender<()>,
        /// Kept by the file's state, dropped when the state is removed.
        hold: Option<Box<dyn Send>>,
        /// Kept by the file's state, for its room in the table.
        room: Option<Box<dyn Send>>,
    },
    Detach {
        file_id: FileId,
    },
    Append {
        file_id: FileId,
        data: Vec<u8>,
        durability: Durability,
        reply: oneshot::Sender<io::Result<(u64, u32)>>,
        /// Kept alive until this write is done with, whatever becomes of the
        /// caller: a cancelled future still leaves its queued bytes to be
        /// written, and whatever it reserved for them must outlive it.
        hold: Option<Box<dyn Send>>,
    },
    /// Flush the entire pending batch. `file_id` is dropped on the
    /// floor: a flush is a synchronisation point for *all* shards on
    /// this device, not just the caller's file, which matches what a
    /// user expects when they ask for durability on a `DeviceGlobal`
    /// platform.
    Flush {
        reply: oneshot::Sender<io::Result<()>>,
    },
}

/// Process-wide handle. Cheap to clone, every clone shares the same
/// background task. Today a single global instance; the design
/// leaves a hook for a per-device variant when skeg gains
/// multi-disk support.
#[derive(Clone)]
pub struct SharedCommitter {
    tx: mpsc::Sender<Msg>,
    /// One permit per file attached: the admission, outside the inbox.
    files: Arc<Semaphore>,
}

impl SharedCommitter {
    /// Get (or lazily create) the process-wide singleton. The
    /// background task is spawned on the calling tokio runtime, so the
    /// first call must happen from inside a runtime context.
    pub fn global() -> Self {
        static SHARED: OnceLock<SharedCommitter> = OnceLock::new();
        SHARED.get_or_init(Self::new).clone()
    }

    fn new() -> Self {
        let (tx, rx) = mpsc::channel(BATCH_INBOX_CAP);
        // The bg task lives on a dedicated OS thread with its own
        // `current_thread` tokio runtime, not on the caller's runtime.
        // Tests construct (and drop) a fresh tokio runtime per
        // `#[tokio::test]` invocation; if the bg task lived on the
        // caller's runtime, the very first test to call `global()`
        // would leave a dangling singleton with a dead receiver for
        // every subsequent test (manifested as "file detached during
        // batch" once the new test attached its own files).
        //
        // Running the loop on a dedicated thread + runtime means the
        // bg task survives for the entire process lifetime and every
        // caller's runtime can talk to it through the channel. The
        // tokio mpsc Sender is runtime-agnostic, and async file ops
        // inside the loop use `spawn_blocking` against tokio's global
        // blocking pool, so neither side cares about the runtime
        // boundary.
        std::thread::Builder::new()
            .name("skeg-shared-committer".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .thread_name("skeg-committer-io")
                    .enable_all()
                    .build()
                    .expect("shared committer runtime build");
                rt.block_on(committer_loop(rx));
            })
            .expect("shared committer thread spawn");
        Self {
            tx,
            files: Arc::new(Semaphore::new(MAX_ATTACHED_FILES)),
        }
    }

    /// Register `file` with the committer; appends through the returned
    /// entry are routed to it.
    ///
    /// Awaited so the caller can pair the registration with the next
    /// append without a race window. The bg task acknowledges
    /// registration immediately (no IO).
    #[cfg(test)]
    pub async fn attach(
        &self,
        file: Arc<PlatformFile>,
        initial_offset: u64,
    ) -> SharedCommitterEntry {
        self.attach_held(file, initial_offset, None, None).await
    }

    /// [`Self::attach`], `hold` kept by the file's state in the committer
    /// and dropped when that state is removed, however late that is; `room`,
    /// for the file's room in the table ([`FILE_ROOM`]), with it, once the
    /// table has shrunk without it.
    pub async fn attach_held(
        &self,
        file: Arc<PlatformFile>,
        initial_offset: u64,
        hold: Option<Box<dyn Send>>,
        room: Option<Box<dyn Send>>,
    ) -> SharedCommitterEntry {
        let file_id = NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed);
        let frontier = Arc::new(std::sync::atomic::AtomicU64::new(initial_offset));
        // Admitted before it takes anything of the inbox. Then the file's
        // detach has its place, and its entry exists, before the file is
        // attached: whatever becomes of this future from here on, the detach
        // follows the attach.
        let admitted = Arc::clone(&self.files).acquire_owned().await.ok();
        let detach = self.tx.clone().reserve_owned().await.ok();
        let entry = SharedCommitterEntry {
            inner: Arc::new(EntryInner {
                file_id,
                tx: self.tx.clone(),
                frontier: Arc::clone(&frontier),
                detach,
                _admitted: admitted,
            }),
        };
        let (tx, rx) = oneshot::channel();
        if self
            .tx
            .send(Msg::Attach {
                file_id,
                file,
                initial_offset,
                frontier: Arc::clone(&frontier),
                reply: tx,
                hold,
                room,
            })
            .await
            .is_ok()
        {
            // Best-effort wait for the bg task to register the file.
            // If the ack never arrives (bg task crashed) appends will
            // fail with the usual "shut down" error.
            let _ = rx.await;
        }
        entry
    }
}

/// Per-file handle into the shared committer.
///
/// Cheap to clone: clones share the underlying `Arc<EntryInner>`. The
/// detach side-effect fires only when the **last** clone drops, so a
/// caller passing the entry into nested `GroupCommitter` clones does
/// not accidentally rip the file out from under in-flight writes.
#[derive(Clone)]
pub struct SharedCommitterEntry {
    inner: Arc<EntryInner>,
}

struct EntryInner {
    file_id: FileId,
    tx: mpsc::Sender<Msg>,
    frontier: Arc<std::sync::atomic::AtomicU64>,
    /// One slot of the inbox, kept for this file's detach: its last handle
    /// going can neither fail to send it nor wait. `None` once the loop is gone.
    detach: Option<mpsc::OwnedPermit<Msg>>,
    /// Given back after the detach is sent: the next file admitted finds it
    /// queued, or gone.
    _admitted: Option<OwnedSemaphorePermit>,
}

impl SharedCommitterEntry {
    /// Whether `other` is a handle on this same entry.
    #[must_use]
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Where this file's next append will be written.
    #[must_use]
    pub fn frontier(&self) -> u64 {
        self.inner
            .frontier
            .load(std::sync::atomic::Ordering::Acquire)
    }
}

impl Drop for EntryInner {
    fn drop(&mut self) {
        if let Some(slot) = self.detach.take() {
            let _ = slot.send(Msg::Detach {
                file_id: self.file_id,
            });
        }
    }
}

impl SharedCommitterEntry {
    fn file_id(&self) -> FileId {
        self.inner.file_id
    }

    fn tx(&self) -> &mpsc::Sender<Msg> {
        &self.inner.tx
    }

    /// Submit a write at the requested durability. Returns the
    /// (offset, `padded_size`) assigned by the committer once the
    /// containing batch has been flushed.
    ///
    /// # Errors
    /// Returns `io::Error::other` if the committer has shut down, or
    /// the underlying IO/sync error if the batch flush failed.
    pub async fn append(
        &self,
        data: Vec<u8>,
        durability: Durability,
        hold: Option<Box<dyn Send>>,
    ) -> io::Result<(u64, u32)> {
        let (tx, rx) = oneshot::channel();
        self.tx()
            .send(Msg::Append {
                file_id: self.file_id(),
                data,
                durability,
                reply: tx,
                hold,
            })
            .await
            .map_err(|_| io::Error::other("shared committer shut down"))?;
        rx.await
            .map_err(|_| io::Error::other("shared committer shut down"))?
    }

    /// Force a flush of the current batch.
    ///
    /// # Errors
    /// Returns `io::Error::other` if the committer has shut down, or
    /// the underlying flush error.
    pub async fn flush(&self) -> io::Result<()> {
        let (tx, rx) = oneshot::channel();
        self.tx()
            .send(Msg::Flush { reply: tx })
            .await
            .map_err(|_| io::Error::other("shared committer shut down"))?;
        rx.await
            .map_err(|_| io::Error::other("shared committer shut down"))?
    }
}

struct FileState {
    file: Arc<PlatformFile>,
    next_offset: u64,
    /// `next_offset`, published for the handle to read. This committer moves
    /// it when the WRITE lands, before the sync, so a caller that assumed a
    /// failed append had written nothing was wrong exactly here.
    frontier: Arc<std::sync::atomic::AtomicU64>,
    /// Bytes written to this file that no sync has covered yet.
    ///
    /// Per file, unlike the per-file committer's single counter, because this
    /// committer's batch path syncs exactly ONE of the files it wrote - that
    /// is the whole point of it on a device-global platform - so every other
    /// file in the batch keeps its count and is owed a sync by the next
    /// barrier. Conservative on purpose: on Apple the single `F_FULLFSYNC`
    /// does flush the device, so those syncs are redundant there, and the
    /// alternative is trusting that premise in the one place where being
    /// wrong loses data.
    dirty_bytes: u64,
    /// After the file, so it goes after it: what the attach was charged.
    _hold: Option<Box<dyn Send>>,
    /// What the attach was charged for the file's room in the table.
    _room: Option<Box<dyn Send>>,
}

/// A file's room in the committer's table, at most: a bucket is its entry
/// and a control byte. Shrunk after every removal, the table keeps fewer
/// than seven buckets per file it holds, the old table and the new counted
/// together while it grows or shrinks, and two control groups; eight per
/// file, and the groups.
pub const FILE_ROOM: u64 = 8 * (std::mem::size_of::<(FileId, FileState)>() as u64 + 1) + 32;

struct BatchEntry {
    file_id: FileId,
    data: Vec<u8>,
    durability: Durability,
    reply: oneshot::Sender<io::Result<(u64, u32)>>,
    /// Held until this entry's write is settled, then released before its
    /// reply. It outlives a caller that cancels after submission.
    hold: Option<Box<dyn Send>>,
}

async fn committer_loop(mut rx: mpsc::Receiver<Msg>) {
    let mut state: HashMap<FileId, FileState> = HashMap::new();
    let mut batch: Vec<BatchEntry> = Vec::new();
    let mut batch_bytes: usize = 0;
    let mut batch_deadline: Option<Instant> = None;

    loop {
        let sleep_until_inst =
            batch_deadline.unwrap_or_else(|| Instant::now() + Duration::from_secs(60 * 60));

        let mut should_flush = false;

        tokio::select! {
            biased;
            msg = rx.recv() => {
                match msg {
                    None => {
                        // All senders dropped: flush + exit.
                        //
                        // Nobody is left to answer, which is why it has to be
                        // said out loud: a shutdown that could not land its
                        // last batch is otherwise indistinguishable from a
                        // clean one. This is the last barrier EVERY shard on
                        // the device gets, not one file's.
                        //
                        // A `Barrier`, not a `Batch`: the last flush on the
                        // way down also owes a sync for whatever the batch
                        // path left unsynced on every file.
                        if let Err(e) =
                            flush_batch(&mut state, &mut batch, FlushKind::Barrier).await
                        {
                            tracing::error!(
                                error = %e,
                                "shared committer: the last flush before shutdown did not land"
                            );
                        }
                        return;
                    }
                    Some(Msg::Attach { file_id, file, initial_offset, frontier, reply, hold, room }) => {
                        state.insert(file_id, FileState {
                            file,
                            next_offset: initial_offset,
                            frontier,
                            dirty_bytes: 0,
                            _hold: hold,
                            _room: room,
                        });
                        let _ = reply.send(());
                    }
                    Some(Msg::Detach { file_id }) => {
                        crate::failpoint::at_detach();
                        // Nothing repeats a detach, and writes in the pending
                        // batch would lose their target: the batch goes first.
                        if batch.iter().any(|e| e.file_id == file_id) {
                            if let Err(e) = flush_batch(&mut state, &mut batch, FlushKind::Batch).await {
                                tracing::error!(error = %e, "shared committer: batch flush did not land");
                            }
                            batch_bytes = 0;
                            batch_deadline = None;
                        }
                        // The table shrinks to the files it still holds
                        // before this one's credits go, its room among them.
                        let gone = state.remove(&file_id);
                        state.shrink_to_fit();
                        drop(gone);
                        crate::failpoint::detached(state.len(), state.capacity());
                    }
                    Some(Msg::Append { file_id, data, durability, reply, hold }) => {
                        batch_bytes += data.len();
                        if batch.is_empty() {
                            batch_deadline = Some(Instant::now() + Duration::from_micros(TIMER_MICROS));
                        }
                        batch.push(BatchEntry {
                            file_id,
                            data,
                            durability,
                            reply,
                            hold,
                        });
                        let unsynced = batch.iter().all(|e| e.durability == Durability::Relaxed);
                        if let Some(why) = write_now(batch.len(), batch_bytes, unsynced, rx.is_empty()) {
                            if why == WriteNow::Unsynced {
                                skeg_telemetry::tick_counter(
                                    skeg_telemetry::Counter::VlogUnsyncedBatches,
                                );
                            }
                            should_flush = true;
                        }
                    }
                    Some(Msg::Flush { reply }) => {
                        let result =
                            flush_batch(&mut state, &mut batch, FlushKind::Barrier).await;
                        batch_bytes = 0;
                        batch_deadline = None;
                        let _ = reply.send(result);
                    }
                }
            }
            () = sleep_until(sleep_until_inst) => {
                if !batch.is_empty() {
                    should_flush = true;
                }
            }
        }

        if should_flush {
            // A size- or deadline-triggered flush has no caller waiting on a
            // result: every waiter in the batch is answered individually
            // inside `flush_batch`. The failure is still worth a line, because
            // it is the first sign the device under this process is going.
            if let Err(e) = flush_batch(&mut state, &mut batch, FlushKind::Batch).await {
                tracing::error!(error = %e, "shared committer: batch flush did not land");
            }
            batch_bytes = 0;
            batch_deadline = None;
        }
        crate::failpoint::batch_flushed(batch.capacity());
    }
}

/// Commit `batch` - one combined write per file, then one sync for the lot -
/// and answer every waiter in it.
///
/// Returns what the batch as a whole achieved, which is a different question
/// from what each waiter is owed: a batch where one file's write failed still
/// owes the other files' waiters their offsets, and owes the caller who asked
/// for a barrier an error, because the barrier did not cover everything it was
/// asked to cover. `Ok(())` means every file in the batch wrote and the sync
/// that covers them succeeded.
///
/// Entries whose file was detached before the batch reached them are the one
/// thing that does NOT make this fail: those appends were cancelled by their
/// own caller, not lost by a disk. See the `state.get_mut` miss below.
///
/// An empty batch is `Ok(())` for a [`FlushKind::Batch`]. For a
/// [`FlushKind::Barrier`] it is only `Ok(())` once no file is carrying bytes a
/// sync has not covered.
async fn flush_batch(
    state: &mut HashMap<FileId, FileState>,
    batch: &mut Vec<BatchEntry>,
    kind: FlushKind,
) -> io::Result<()> {
    if batch.is_empty() {
        // Nothing to write - but a barrier still owes a sync for every file
        // the batch path left behind, which on this committer is every file it
        // ever wrote except the one it happened to sync.
        if kind == FlushKind::Barrier {
            return match sync_dirty_files(state).await {
                Ok(()) => Ok(()),
                Err(e) => Err(count_failure(e)),
            };
        }
        return Ok(());
    }
    // Group by file_id, preserving append order within each file.
    let mut by_file: HashMap<FileId, Vec<PendingItem>> = HashMap::new();
    let mut batch_durability = Durability::Relaxed;
    // Holds survive grouping and all file writes. Every reply, including a
    // failure or detach, waits until the holds are released below.
    let mut holds: Vec<Box<dyn Send>> = Vec::new();
    for entry in batch.drain(..) {
        batch_durability = batch_durability.max(entry.durability);
        if let Some(hold) = entry.hold {
            holds.push(hold);
        }
        by_file
            .entry(entry.file_id)
            .or_default()
            .push((entry.data, entry.reply));
    }

    // Per-file: build combined buffer, assign sequential offsets,
    // issue one write_at per file. Writes go in sequence here; the
    // wins are still real because the savings come from the *fsync*
    // amortisation, not parallel writes. (Spawning parallel writes
    // adds task-launch noise without a measurable throughput win for
    // the small batches typical at the M-series fsync floor.)
    let mut sync_target: Option<(FileId, Arc<PlatformFile>)> = None;
    let mut successful_acks: Vec<AckSlot> = Vec::new();
    let mut failed_acks: Vec<(AppendReply, io::Error)> = Vec::new();
    // One entry per file this batch could not commit. Bounded by the number
    // of files in the batch, itself bounded by `commit_trigger::MAX_BATCH_ENTRIES`.
    let mut failures: Vec<io::Error> = Vec::new();
    let file_count = by_file.len();

    for (file_id, items) in by_file {
        let Some(fs) = state.get_mut(&file_id) else {
            // File detached mid-batch: ack each pending entry with an error.
            // The ack must still arrive so a caller that IS still waiting is
            // not left hanging.
            //
            // Not a `failures` entry, though, and this is the whole
            // distinction: the detach comes from `EntryInner::drop`, so
            // reaching here means the last handle to this file went while an
            // append for it was still queued behind the drop - the write was
            // CANCELLED, by its own caller, and no disk did anything wrong.
            // `skeg_vlog_flush_failures_total` is documented as having no
            // healthy value above zero, and a client closing a connection must
            // not be able to move it. Counted on its own benign metric
            // instead, one tick per abandoned entry.
            let mut orphaned: u64 = 0;
            for (_, reply) in items {
                orphaned = orphaned.saturating_add(1);
                failed_acks.push((reply, io::Error::other("file detached during batch")));
            }
            skeg_telemetry::add_counter(
                skeg_telemetry::Counter::VlogCommitOrphanedEntries,
                orphaned,
            );
            continue;
        };

        let start = fs.next_offset;
        // Each entry's buffer is MOVED into `chunks`, not copied into one
        // combined buffer: a vectored write goes straight from each buffer's
        // own memory. Concatenating meant a second copy of everything in the
        // batch - for a compaction relocating a record of a few megabytes,
        // that copy was the same few megabytes again, held by nobody's budget.
        let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(items.len());
        let mut acks: Vec<AckSlot> = Vec::new();
        let mut pos = start;
        for (data, reply) in items {
            #[allow(clippy::cast_possible_truncation)]
            let sz = data.len() as u32;
            acks.push((pos, sz, reply));
            pos += data.len() as u64;
            chunks.push(data);
        }
        let end = pos;
        let file = fs.file.clone();
        let write_result = if failpoint::hit(
            CommitFailpoint::SharedBatchWrite,
            failpoint::file_key(&file),
        ) {
            Err(failpoint::injected("shared batch write"))
        } else {
            file.write_vectored_at(start, chunks).await
        };
        match write_result {
            Ok(()) => {
                fs.next_offset = end;
                fs.frontier.store(end, std::sync::atomic::Ordering::Release);
                // On the disk, not yet proven durable. Saturating: a committer
                // that wrapped a u64 of unsynced bytes should stop counting,
                // not wrap to zero and claim it owes no barrier.
                fs.dirty_bytes = fs.dirty_bytes.saturating_add(end - start);
                if sync_target.is_none() {
                    sync_target = Some((file_id, file));
                }
                successful_acks.extend(acks);
            }
            Err(e) => {
                let kind = e.kind();
                let msg = e.to_string();
                for (_, _, reply) in acks {
                    failed_acks.push((reply, io::Error::new(kind, msg.clone())));
                }
                failures.push(e);
            }
        }
    }

    // A batch: one sync covers every successful write in it (the whole point
    // of the shared committer on a DeviceGlobal platform). A barrier: every
    // file still carrying unsynced bytes, because the caller asked about all
    // of them and not about whichever one this batch wrote first.
    let sync_res = if kind == FlushKind::Barrier {
        sync_dirty_files(state).await
    } else {
        match (batch_durability, sync_target.as_ref()) {
            (Durability::Relaxed, _) | (_, None) => Ok(()),
            (Durability::Kernel, Some((id, f))) => {
                let r = if failpoint::hit(CommitFailpoint::SharedBatchSync, failpoint::file_key(f))
                {
                    Err(failpoint::injected("shared batch sync"))
                } else {
                    skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogSyncs);
                    f.sync_data().await
                };
                if r.is_err() {
                    f.note_sync_failed();
                }
                clear_dirty_on_success(state, *id, &r);
                r
            }
            (Durability::Power, Some((id, f))) => {
                let r = if failpoint::hit(CommitFailpoint::SharedBatchSync, failpoint::file_key(f))
                {
                    Err(failpoint::injected("shared batch sync"))
                } else {
                    skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogSyncs);
                    f.sync_durable().await
                };
                if r.is_err() {
                    f.note_sync_failed();
                }
                clear_dirty_on_success(state, *id, &r);
                r
            }
        }
    };
    skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogGroupCommitBatches);

    let sync_err = sync_res.as_ref().err().map(|e| (e.kind(), e.to_string()));
    // Released here, before the acks and after every frontier this batch
    // moved: the bytes are on their files and counted. Holding them across
    // the acks instead lets a caller start its next append while the room it
    // already used still looks reserved, and the segment rotates early.
    drop(holds);
    for (reply, error) in failed_acks {
        let _ = reply.send(Err(error));
    }
    for (off, sz, reply) in successful_acks {
        let ack = match &sync_err {
            None => Ok((off, sz)),
            Some((kind, msg)) => Err(io::Error::new(*kind, msg.clone())),
        };
        let _ = reply.send(ack);
    }

    if let Err(e) = sync_res {
        // The sync covers every file that wrote, so its failure is the whole
        // batch's, not one file's: it goes in front of the per-file failures.
        failures.insert(0, e);
    }

    match aggregate(failures, file_count) {
        None => Ok(()),
        Some(e) => Err(count_failure(e)),
    }
}

/// A batch sync covers only the file it was called on: clear that file's
/// count, and only that one.
///
/// Deliberately not "clear them all because `F_FULLFSYNC` is device-wide". It
/// is, on Apple, and there the extra syncs a barrier then issues are
/// redundant. But this is the one place where believing the premise and being
/// wrong loses data, so the count is only cleared for the file a sync
/// demonstrably named.
fn clear_dirty_on_success(
    state: &mut HashMap<FileId, FileState>,
    file_id: FileId,
    result: &io::Result<()>,
) {
    if result.is_ok()
        && let Some(fs) = state.get_mut(&file_id)
    {
        fs.dirty_bytes = 0;
    }
}

/// Sync every file carrying bytes no sync has covered, because someone asked
/// for a barrier.
///
/// Always `sync_durable`, never a batch's tier: the caller asked whether the
/// data is on stable storage. Each file is synced at most once; a file whose
/// sync fails keeps its count, so the next barrier tries again. Returns the
/// first failure, which is what fails this flush's waiters - one representative
/// error, with the rest aggregated by the caller.
async fn sync_dirty_files(state: &mut HashMap<FileId, FileState>) -> io::Result<()> {
    let dirty: Vec<FileId> = state
        .iter()
        .filter(|(_, fs)| fs.dirty_bytes > 0)
        .map(|(id, _)| *id)
        .collect();
    let mut first_err: Option<io::Error> = None;
    for id in dirty {
        let Some(fs) = state.get(&id) else { continue };
        let file = fs.file.clone();
        let result = if failpoint::hit(CommitFailpoint::SharedBatchSync, failpoint::file_key(&file))
        {
            Err(failpoint::injected("shared barrier sync"))
        } else {
            skeg_telemetry::tick_counter(skeg_telemetry::Counter::VlogSyncs);
            file.sync_durable().await
        };
        match result {
            Ok(()) => {
                if let Some(fs) = state.get_mut(&id) {
                    fs.dirty_bytes = 0;
                }
            }
            Err(e) => {
                file.note_sync_failed();
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    match first_err {
        None => Ok(()),
        Some(e) => Err(e),
    }
}

/// Fold a batch's per-file failures into the single error its flusher gets.
///
/// The caller asked one question - did this barrier cover everything? - and is
/// owed one answer, but an operator reading it needs to know that two files
/// failed and not one. So: the count, and every message, in one error.
///
/// The `ErrorKind` survives when every failure shares one, which is the case
/// that matters: a batch that failed entirely on `StorageFull` still reaches a
/// caller looking for ENOSPC. Mixed kinds collapse to `Other`, because no
/// single one of them would be the truth.
///
/// The count is of FAILURES, not of files: a failed sync is one of them and
/// belongs to no file. `file_count` says how big the batch was, so "2 failures
/// committing a batch of 3 files" cannot be misread as "2 of 3 files", which
/// it may not be.
fn aggregate(failures: Vec<io::Error>, file_count: usize) -> Option<io::Error> {
    let first = failures.first()?;
    if failures.len() == 1 {
        return Some(io::Error::new(first.kind(), first.to_string()));
    }
    let kind = first.kind();
    let uniform = failures.iter().all(|e| e.kind() == kind);
    let joined = failures
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ");
    let msg = format!(
        "{} failures committing a batch of {file_count} files: {joined}",
        failures.len()
    );
    Some(if uniform {
        io::Error::new(kind, msg)
    } else {
        io::Error::other(msg)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commit_trigger::MAX_BATCH_ENTRIES;
    use std::path::Path;
    use tempfile::TempDir;

    fn make_file(dir: &TempDir) -> Arc<PlatformFile> {
        let path: &Path = dir.path();
        Arc::new(PlatformFile::create(&path.join("test.bin")).unwrap())
    }

    /// Drive `committer_loop` directly over a channel every message of which
    /// is queued BEFORE the loop runs.
    ///
    /// Deterministic on purpose. The loop's `select!` is `biased`, so a
    /// message already in the inbox always beats the batch deadline; queue the
    /// whole conversation first and the route through it is fixed - attach,
    /// append, flush - with no batch the timer could have taken first. Going
    /// through `SharedCommitter::new()` instead would put the loop on its own
    /// thread and the sends would race it.
    fn queued_loop() -> (mpsc::Sender<Msg>, tokio::task::JoinHandle<()>) {
        let (tx, rx) = mpsc::channel(64);
        (tx, tokio::spawn(committer_loop(rx)))
    }

    fn attach_msg(file_id: FileId, file: Arc<PlatformFile>) -> Msg {
        let (reply, _rx) = oneshot::channel();
        Msg::Attach {
            frontier: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            file_id,
            file,
            initial_offset: 0,
            reply,
            hold: None,
            room: None,
        }
    }

    fn append_msg(
        file_id: FileId,
        data: Vec<u8>,
        durability: Durability,
    ) -> (Msg, oneshot::Receiver<io::Result<(u64, u32)>>) {
        let (reply, rx) = oneshot::channel();
        (
            Msg::Append {
                file_id,
                data,
                durability,
                reply,
                hold: None,
            },
            rx,
        )
    }

    fn flush_msg() -> (Msg, oneshot::Receiver<io::Result<()>>) {
        let (reply, rx) = oneshot::channel();
        (Msg::Flush { reply }, rx)
    }

    /// Only a batch with an entry that syncs waits for the deadline. Time is
    /// paused: the clock moves only while the loop sleeps.
    #[tokio::test(start_paused = true)]
    async fn only_a_batch_that_syncs_waits_for_the_deadline() {
        let cases: [(&[Durability], bool); 3] = [
            (&[Durability::Relaxed], false),
            (&[Durability::Kernel], true),
            (&[Durability::Relaxed, Durability::Kernel], true),
        ];
        for (durabilities, waits) in cases {
            let dir = TempDir::new().unwrap();
            let (tx, _task) = queued_loop();
            tx.send(attach_msg(1, make_file(&dir))).await.unwrap();
            let start = tokio::time::Instant::now();
            let mut acks = Vec::new();
            for &d in durabilities {
                let (m, ack) = append_msg(1, vec![7; 16], d);
                tx.send(m).await.unwrap();
                acks.push(ack);
            }
            for ack in acks {
                ack.await.unwrap().unwrap();
            }
            assert_eq!(
                start.elapsed() >= Duration::from_micros(TIMER_MICROS),
                waits,
                "{durabilities:?}: waited {:?}",
                start.elapsed()
            );
        }
    }

    /// The batch buffer is reused, never shrunk, and never holds more than
    /// one batch: three batches' worth of appends, queued before the loop
    /// runs, leave its capacity at `MAX_BATCH_ENTRIES` entries.
    #[tokio::test]
    async fn the_batch_buffer_holds_one_batch_at_most() {
        let dir = TempDir::new().unwrap();
        let file = Arc::new(PlatformFile::create(&dir.path().join("batch.bin")).unwrap());
        let (tx, rx) = mpsc::channel(4 * MAX_BATCH_ENTRIES);
        tx.try_send(attach_msg(1, file)).unwrap();
        let mut acks = Vec::new();
        for _ in 0..3 * MAX_BATCH_ENTRIES + 10 {
            let (m, ack) = append_msg(1, vec![7; 16], Durability::Relaxed);
            tx.try_send(m).unwrap();
            acks.push(ack);
        }
        let (m, flushed) = flush_msg();
        tx.try_send(m).unwrap();
        let task = tokio::spawn(committer_loop(rx));
        flushed.await.unwrap().unwrap();
        for ack in acks {
            ack.await.unwrap().unwrap();
        }
        // Every committer in this process reports here: none went past one batch.
        assert_eq!(crate::failpoint::batch_buffer::most(), MAX_BATCH_ENTRIES);
        drop(tx);
        task.await.unwrap();
    }

    /// The process-wide flush-failure counter, held across a whole test so the
    /// delta it measures is its own.
    async fn counter_guard() -> tokio::sync::MutexGuard<'static, ()> {
        crate::failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await
    }

    fn flush_failures() -> u64 {
        skeg_telemetry::counter_value(skeg_telemetry::Counter::VlogFlushFailures)
    }

    fn orphaned_entries() -> u64 {
        skeg_telemetry::counter_value(skeg_telemetry::Counter::VlogCommitOrphanedEntries)
    }

    /// What a caller asks to have held must still be alive when the bytes it
    /// reserved room for reach the file, and must be gone before that caller
    /// is answered. Grouping a batch is too early - the write is still
    /// pending, and the room goes back while the bytes are on their way. The
    /// return of this function is too late: the caller wakes on its ack and
    /// finds the room its own finished write used still reserved, so its next
    /// append crosses a cap it has not reached and rotates early.
    ///
    /// Neither end can be shown by wall-clock ordering - microseconds apart -
    /// so the hold reports its own death: in `Drop` it reads the file's
    /// length, zero until the write lands, and asks its own reply channel
    /// whether the ack has already been delivered.
    async fn check_hold_order(write_fails: bool, detached: bool) {
        let _counter = crate::failpoint::FLUSH_FAILURE_COUNTER_LOCK.lock().await;
        struct Probe {
            path: std::path::PathBuf,
            rx: oneshot::Receiver<io::Result<(u64, u32)>>,
            len_at_drop: Arc<std::sync::atomic::AtomicU64>,
            acked_at_drop: Arc<std::sync::atomic::AtomicBool>,
        }
        impl Drop for Probe {
            fn drop(&mut self) {
                let len = std::fs::metadata(&self.path).map_or(0, |m| m.len());
                self.len_at_drop
                    .store(len, std::sync::atomic::Ordering::Release);
                self.acked_at_drop.store(
                    self.rx.try_recv().is_ok(),
                    std::sync::atomic::Ordering::Release,
                );
            }
        }

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("held.bin");
        let file = Arc::new(PlatformFile::create(&path).unwrap());
        let key = crate::failpoint::file_key(&file);
        let point = CommitFailpoint::SharedBatchWrite;
        if write_fails {
            crate::failpoint::arm_at(point, key);
        }
        let len_at_drop = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let acked_at_drop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (reply, rx) = oneshot::channel();
        let probe = Probe {
            path: path.clone(),
            rx,
            len_at_drop: Arc::clone(&len_at_drop),
            acked_at_drop: Arc::clone(&acked_at_drop),
        };

        let (tx, _task) = queued_loop();
        let append = Msg::Append {
            file_id: 1,
            data: vec![9u8; 128],
            durability: Durability::Power,
            reply,
            hold: Some(Box::new(probe)),
        };
        let (flush, flush_rx) = flush_msg();
        if !detached {
            tx.send(attach_msg(1, file)).await.unwrap();
        }
        tx.send(append).await.unwrap();
        tx.send(flush).await.unwrap();
        let result = flush_rx.await.unwrap();
        if write_fails {
            let fired = crate::failpoint::fired_at(point, key);
            crate::failpoint::disarm_at(point, key);
            assert!(fired);
        }
        assert_eq!(result.is_err(), write_fails);

        assert_eq!(
            len_at_drop.load(std::sync::atomic::Ordering::Acquire),
            if write_fails || detached { 0 } else { 128 },
            "the hold was released before its bytes were on the file"
        );
        assert!(
            !acked_at_drop.load(std::sync::atomic::Ordering::Acquire),
            "the hold outlived the ack: the caller can act on room it still holds"
        );
    }

    #[tokio::test]
    async fn a_hold_dies_after_its_write_and_before_its_ack() {
        check_hold_order(false, false).await;
    }

    #[tokio::test]
    async fn a_hold_dies_before_its_write_error_reply() {
        check_hold_order(true, false).await;
    }

    #[tokio::test]
    async fn a_hold_dies_before_its_detached_file_reply() {
        check_hold_order(false, true).await;
    }

    /// A barrier on a device-global committer answers for every shard on the
    /// device, so it has to cover every file that has bytes nothing synced.
    ///
    /// In the shared committer, a batch of `Relaxed` entries writes
    /// and does not sync, so without this an explicit flush confirms a barrier
    /// over two files' worth of page cache.
    #[tokio::test]
    async fn a_barrier_syncs_every_file_a_relaxed_batch_left_dirty() {
        let dir = TempDir::new().unwrap();
        let a = Arc::new(PlatformFile::create(&dir.path().join("a.bin")).unwrap());
        let b = Arc::new(PlatformFile::create(&dir.path().join("b.bin")).unwrap());

        let (tx, _task) = queued_loop();
        let (append_a, a_rx) = append_msg(1, vec![1u8; 64], Durability::Relaxed);
        let (append_b, b_rx) = append_msg(2, vec![2u8; 32], Durability::Relaxed);
        let (flush, flush_rx) = flush_msg();
        tx.send(attach_msg(1, a.clone())).await.unwrap();
        tx.send(attach_msg(2, b.clone())).await.unwrap();
        tx.send(append_a).await.unwrap();
        tx.send(append_b).await.unwrap();
        tx.send(flush).await.unwrap();

        assert!(flush_rx.await.unwrap().is_ok(), "the disk is healthy");
        assert_eq!(a_rx.await.unwrap().unwrap(), (0, 64));
        assert_eq!(b_rx.await.unwrap().unwrap(), (0, 32));
        assert_eq!(
            (a.sync_count(), b.sync_count()),
            (1, 1),
            "a barrier must cover every file it left dirty, not whichever one it wrote first"
        );
    }

    /// The batch path syncs ONE file - that is the whole point of this
    /// committer - so the files it did not name are still carrying unsynced
    /// bytes. The next barrier is what owes them a sync.
    #[tokio::test]
    async fn a_barrier_picks_up_the_files_a_batch_sync_did_not_name() {
        let dir = TempDir::new().unwrap();
        let a = Arc::new(PlatformFile::create(&dir.path().join("ba.bin")).unwrap());
        let b = Arc::new(PlatformFile::create(&dir.path().join("bb.bin")).unwrap());
        let sc = SharedCommitter::new();
        let ea = sc.attach(a.clone(), 0).await;
        let eb = sc.attach(b.clone(), 0).await;

        // Both acks arrive once the containing batch has been flushed by the
        // deadline, which syncs exactly one of the two files.
        let (ra, rb) = tokio::join!(
            ea.append(vec![1u8; 64], Durability::Kernel, None),
            eb.append(vec![2u8; 64], Durability::Kernel, None),
        );
        ra.unwrap();
        rb.unwrap();

        ea.flush().await.unwrap();
        assert_eq!(
            (a.sync_count(), b.sync_count()),
            (1, 1),
            "the file the batch sync did not name was left unsynced by the barrier too"
        );
    }

    /// An `append` whose file went away is a CANCELLED write, not a failing
    /// disk. `skeg_vlog_flush_failures_total` is documented as having no
    /// healthy value above zero, so a client closing a connection must not be
    /// able to move it.
    #[tokio::test]
    async fn a_cancelled_append_does_not_look_like_a_failing_disk() {
        let _counter = counter_guard().await;
        let before_failures = flush_failures();
        let before_orphaned = orphaned_entries();
        let dir = TempDir::new().unwrap();
        let file = Arc::new(PlatformFile::create(&dir.path().join("gone.bin")).unwrap());

        let (tx, _task) = queued_loop();
        let (append, append_rx) = append_msg(1, vec![9u8; 16], Durability::Kernel);
        let (flush, flush_rx) = flush_msg();
        tx.send(attach_msg(1, file.clone())).await.unwrap();
        // The detach is `EntryInner::drop`: the last handle to the file went
        // while an append for it was still in flight behind it in the inbox.
        tx.send(Msg::Detach { file_id: 1 }).await.unwrap();
        tx.send(append).await.unwrap();
        tx.send(flush).await.unwrap();

        let flush_result = flush_rx.await.unwrap();
        assert!(
            append_rx.await.unwrap().is_err(),
            "the waiter is still owed the truth about its own append"
        );
        assert!(
            flush_result.is_ok(),
            "a cancelled append made the flush read as a disk failure: {flush_result:?}"
        );
        assert_eq!(
            flush_failures(),
            before_failures,
            "a cancelled append must not move a durability alarm"
        );
        assert_eq!(
            orphaned_entries(),
            before_orphaned + 1,
            "the cancelled entry must still be counted, on its own benign metric"
        );
    }

    /// One batch, two files, one broken. The waiters of the file that
    /// committed are owed their offsets; the flusher is owed the truth about
    /// the one that did not.
    ///
    /// A shared flush answers for EVERY file in the batch, not for
    /// whichever one happened to be written first. Per-file aggregation is
    /// the whole difference between this committer and the per-file one.
    #[tokio::test]
    async fn a_shared_flush_reports_the_file_that_could_not_be_written_and_acks_the_others() {
        let _counter = counter_guard().await;
        let before = flush_failures();
        let dir = TempDir::new().unwrap();
        let broken = Arc::new(PlatformFile::create(&dir.path().join("broken.bin")).unwrap());
        let healthy = Arc::new(PlatformFile::create(&dir.path().join("healthy.bin")).unwrap());
        let key = crate::failpoint::file_key(&broken);
        crate::failpoint::arm_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, key);

        let (tx, _task) = queued_loop();
        let (broken_append, broken_rx) = append_msg(1, vec![1u8; 64], Durability::Kernel);
        let (healthy_append, healthy_rx) = append_msg(2, vec![2u8; 32], Durability::Kernel);
        let (flush, flush_rx) = flush_msg();
        tx.send(attach_msg(1, broken.clone())).await.unwrap();
        tx.send(attach_msg(2, healthy.clone())).await.unwrap();
        tx.send(broken_append).await.unwrap();
        tx.send(healthy_append).await.unwrap();
        tx.send(flush).await.unwrap();

        let flush_result = flush_rx.await.unwrap();
        let broken_result = broken_rx.await.unwrap();
        let healthy_result = healthy_rx.await.unwrap();
        crate::failpoint::disarm_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, key);

        assert!(
            crate::failpoint::fired_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, key),
            "the write failpoint never fired: the test proved nothing"
        );
        assert!(
            broken_result.is_err(),
            "the broken file's waiter was told its record landed: {broken_result:?}"
        );
        assert_eq!(
            healthy_result.unwrap(),
            (0, 32),
            "one broken file must not take the rest of the batch with it"
        );
        assert!(
            flush_result.is_err(),
            "flush answered Ok while one of its files never wrote: {flush_result:?}"
        );
        assert_eq!(
            flush_failures(),
            before + 1,
            "a flush that could not land must be counted exactly once"
        );
    }

    /// Every file in the batch wrote; the one barrier that covers them did
    /// not. Nobody may be told they are durable, the flusher included.
    ///
    /// One file only: the sync target is picked from the batch's files, and a
    /// test that pinned WHICH one would be pinning a `HashMap` iteration
    /// order.
    #[tokio::test]
    async fn a_shared_flush_over_a_failed_sync_reports_it_to_every_waiter() {
        let _counter = counter_guard().await;
        let before = flush_failures();
        let dir = TempDir::new().unwrap();
        let file = Arc::new(PlatformFile::create(&dir.path().join("only.bin")).unwrap());
        let key = crate::failpoint::file_key(&file);
        crate::failpoint::arm_at(crate::failpoint::CommitFailpoint::SharedBatchSync, key);

        let (tx, _task) = queued_loop();
        let (append, append_rx) = append_msg(1, vec![5u8; 64], Durability::Power);
        let (flush, flush_rx) = flush_msg();
        tx.send(attach_msg(1, file.clone())).await.unwrap();
        tx.send(append).await.unwrap();
        tx.send(flush).await.unwrap();

        let flush_result = flush_rx.await.unwrap();
        let append_result = append_rx.await.unwrap();
        crate::failpoint::disarm_at(crate::failpoint::CommitFailpoint::SharedBatchSync, key);

        assert!(
            crate::failpoint::fired_at(crate::failpoint::CommitFailpoint::SharedBatchSync, key),
            "the sync failpoint never fired: the test proved nothing"
        );
        assert!(
            append_result.is_err(),
            "an unsynced record was acked as durable: {append_result:?}"
        );
        assert!(
            flush_result.is_err(),
            "flush answered Ok over a batch that was never synced: {flush_result:?}"
        );
        assert_eq!(
            flush_failures(),
            before + 1,
            "a flush that could not land must be counted exactly once"
        );
    }

    /// Two broken files, one error. It has to name both, or an operator
    /// reading it learns about one failing disk out of two.
    #[tokio::test]
    async fn two_failed_files_aggregate_into_one_error_that_names_them_both() {
        let _counter = counter_guard().await;
        let dir = TempDir::new().unwrap();
        let a = Arc::new(PlatformFile::create(&dir.path().join("a.bin")).unwrap());
        let b = Arc::new(PlatformFile::create(&dir.path().join("b.bin")).unwrap());
        let (ka, kb) = (
            crate::failpoint::file_key(&a),
            crate::failpoint::file_key(&b),
        );
        crate::failpoint::arm_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, ka);
        crate::failpoint::arm_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, kb);

        let (tx, _task) = queued_loop();
        let (append_a, a_rx) = append_msg(1, vec![1u8; 16], Durability::Kernel);
        let (append_b, b_rx) = append_msg(2, vec![2u8; 16], Durability::Kernel);
        let (flush, flush_rx) = flush_msg();
        tx.send(attach_msg(1, a.clone())).await.unwrap();
        tx.send(attach_msg(2, b.clone())).await.unwrap();
        tx.send(append_a).await.unwrap();
        tx.send(append_b).await.unwrap();
        tx.send(flush).await.unwrap();

        let flush_result = flush_rx.await.unwrap();
        assert!(a_rx.await.unwrap().is_err());
        assert!(b_rx.await.unwrap().is_err());
        crate::failpoint::disarm_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, ka);
        crate::failpoint::disarm_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, kb);

        assert!(
            crate::failpoint::fired_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, ka)
                && crate::failpoint::fired_at(
                    crate::failpoint::CommitFailpoint::SharedBatchWrite,
                    kb
                ),
            "both write failpoints must have fired: the test proved nothing"
        );
        let err = flush_result.expect_err("flush answered Ok with both its files broken");
        let msg = err.to_string();
        assert!(
            msg.contains("2 failures") && msg.contains("batch of 2 files"),
            "the aggregate error must count the failures and the batch, got: {msg}"
        );
    }

    /// The flush a shared committer runs on the way down has no caller left to
    /// tell. It is still the last barrier every shard on the device gets.
    #[tokio::test]
    async fn the_shared_committers_last_flush_on_the_way_down_is_counted_not_discarded() {
        let _counter = counter_guard().await;
        let before = flush_failures();
        let dir = TempDir::new().unwrap();
        let file = Arc::new(PlatformFile::create(&dir.path().join("down.bin")).unwrap());
        let key = crate::failpoint::file_key(&file);
        crate::failpoint::arm_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, key);

        let (tx, task) = queued_loop();
        let (append, append_rx) = append_msg(1, vec![6u8; 24], Durability::Kernel);
        tx.send(attach_msg(1, file.clone())).await.unwrap();
        tx.send(append).await.unwrap();
        // Closing the inbox IS the shutdown: the loop flushes what is left
        // and returns.
        drop(tx);
        task.await.unwrap();
        let append_result = append_rx.await.unwrap();
        crate::failpoint::disarm_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, key);

        assert!(
            crate::failpoint::fired_at(crate::failpoint::CommitFailpoint::SharedBatchWrite, key),
            "the write failpoint never fired: the test proved nothing"
        );
        assert!(
            append_result.is_err(),
            "the last waiter was told its record landed: {append_result:?}"
        );
        assert_eq!(
            flush_failures(),
            before + 1,
            "the shutdown flush failed and nothing counted it"
        );
    }

    /// The other half of the contract: a shared flush that DID land still says
    /// so, and does not tick the failure counter.
    #[tokio::test]
    async fn a_shared_flush_that_landed_still_answers_ok() {
        let _counter = counter_guard().await;
        let before = flush_failures();
        let dir = TempDir::new().unwrap();
        let file = Arc::new(PlatformFile::create(&dir.path().join("fine.bin")).unwrap());

        let (tx, _task) = queued_loop();
        let (append, append_rx) = append_msg(1, vec![8u8; 40], Durability::Kernel);
        let (flush, flush_rx) = flush_msg();
        tx.send(attach_msg(1, file.clone())).await.unwrap();
        tx.send(append).await.unwrap();
        tx.send(flush).await.unwrap();

        assert!(
            flush_rx.await.unwrap().is_ok(),
            "a healthy batch must still answer Ok"
        );
        assert_eq!(append_rx.await.unwrap().unwrap(), (0, 40));
        assert_eq!(
            flush_failures(),
            before,
            "a flush that landed must not tick the failure counter"
        );
    }

    #[tokio::test]
    async fn test_attach_append_flush_single_file() {
        let dir = TempDir::new().unwrap();
        let file = make_file(&dir);
        let sc = SharedCommitter::new();
        let entry = sc.attach(file.clone(), 0).await;

        let (off, sz) = entry
            .append(vec![0xABu8; 64], Durability::Kernel, None)
            .await
            .unwrap();
        assert_eq!(off, 0);
        assert_eq!(sz, 64);
        entry.flush().await.unwrap();
    }

    #[tokio::test]
    async fn test_offsets_monotone_per_file() {
        let dir = TempDir::new().unwrap();
        let file = make_file(&dir);
        let sc = SharedCommitter::new();
        let entry = sc.attach(file.clone(), 0).await;

        let (o0, s0) = entry
            .append(vec![1u8; 16], Durability::Kernel, None)
            .await
            .unwrap();
        let (o1, s1) = entry
            .append(vec![2u8; 32], Durability::Kernel, None)
            .await
            .unwrap();
        let (o2, s2) = entry
            .append(vec![3u8; 8], Durability::Kernel, None)
            .await
            .unwrap();
        assert_eq!((o0, s0), (0, 16));
        assert_eq!((o1, s1), (16, 32));
        assert_eq!((o2, s2), (48, 8));
    }

    #[tokio::test]
    async fn test_two_files_one_fsync_per_batch() {
        let dir = TempDir::new().unwrap();
        let f1 = Arc::new(PlatformFile::create(&dir.path().join("a.bin")).unwrap());
        let f2 = Arc::new(PlatformFile::create(&dir.path().join("b.bin")).unwrap());
        let sc = SharedCommitter::new();
        let e1 = sc.attach(f1.clone(), 0).await;
        let e2 = sc.attach(f2.clone(), 0).await;

        let h1 = tokio::spawn({
            let e1 = e1.clone();
            async move { e1.append(vec![0u8; 100], Durability::Power, None).await }
        });
        let h2 = tokio::spawn({
            let e2 = e2.clone();
            async move { e2.append(vec![0u8; 200], Durability::Power, None).await }
        });
        let (r1, r2) = (h1.await.unwrap().unwrap(), h2.await.unwrap().unwrap());
        assert_eq!(r1, (0, 100));
        assert_eq!(r2, (0, 200));

        // Both files have been synced exactly once across the two
        // appends; one fsync amortised the durability of both writes.
        // (Per-file PerFileCommitter would have called sync twice.)
        let total_sync = f1.sync_count() + f2.sync_count();
        assert_eq!(
            total_sync, 1,
            "shared committer must aggregate the fsync across files"
        );
    }

    /// A `Relaxed` batch does not sync ON THE BATCH PATH. That is the tier
    /// doing its job, and it is what keeps a compaction relocation cheap.
    ///
    /// An explicit `flush()` afterwards is a barrier independent of the
    /// batch's tier, so it must sync bytes that the relaxed batch left dirty.
    #[tokio::test]
    async fn test_relaxed_alone_skips_fsync_until_a_barrier_asks() {
        let dir = TempDir::new().unwrap();
        let file = make_file(&dir);
        let sc = SharedCommitter::new();
        let entry = sc.attach(file.clone(), 0).await;

        entry
            .append(vec![0u8; 64], Durability::Relaxed, None)
            .await
            .unwrap();
        assert_eq!(
            file.sync_count(),
            0,
            "the batch path must honour Relaxed and not sync"
        );

        entry.flush().await.unwrap();
        assert_eq!(
            file.sync_count(),
            1,
            "an explicit barrier must sync the bytes the Relaxed batch left"
        );
    }

    /// Correctness gate: 4 shards drive Power appends concurrently
    /// through one `SharedCommitter`. After the dust settles every byte
    /// must land at the expected per-file offset. Pins the contract
    /// the perf bench is measuring against (no point recovering
    /// throughput if data placement breaks under contention).
    #[tokio::test]
    async fn test_four_shards_parallel_power_writes_data_consistent() {
        const SHARDS: usize = 4;
        const WRITES_PER_SHARD: usize = 64;
        const RECORD_BYTES: usize = 128;

        let dir = TempDir::new().unwrap();
        let sc = SharedCommitter::new();

        let mut entries = Vec::with_capacity(SHARDS);
        let mut files = Vec::with_capacity(SHARDS);
        for s in 0..SHARDS {
            let f = Arc::new(PlatformFile::create(&dir.path().join(format!("s{s}.bin"))).unwrap());
            let e = sc.attach(f.clone(), 0).await;
            entries.push(e);
            files.push(f);
        }

        // Each shard writes its own marker byte so we can verify
        // cross-file isolation: shard s writes bytes == s as u8.
        let mut handles = Vec::new();
        for (s, entry) in entries.iter().cloned().enumerate() {
            let marker = u8::try_from(s).unwrap();
            handles.push(tokio::spawn(async move {
                let mut acks = Vec::with_capacity(WRITES_PER_SHARD);
                for _ in 0..WRITES_PER_SHARD {
                    let ack = entry
                        .append(vec![marker; RECORD_BYTES], Durability::Power, None)
                        .await
                        .unwrap();
                    acks.push(ack);
                }
                acks
            }));
        }

        let mut per_shard_acks: Vec<Vec<(u64, u32)>> = Vec::with_capacity(SHARDS);
        for h in handles {
            per_shard_acks.push(h.await.unwrap());
        }

        // Per-file: offsets monotone 0..N*RECORD_BYTES, size == RECORD_BYTES.
        for (s, acks) in per_shard_acks.iter().enumerate() {
            assert_eq!(acks.len(), WRITES_PER_SHARD, "shard {s} ack count");
            for (i, &(off, sz)) in acks.iter().enumerate() {
                assert_eq!(
                    sz,
                    u32::try_from(RECORD_BYTES).unwrap(),
                    "shard {s} entry {i} size"
                );
                assert_eq!(
                    off,
                    u64::try_from(i * RECORD_BYTES).unwrap(),
                    "shard {s} entry {i} offset not sequential"
                );
            }
        }

        // Read-back: every byte in every file must equal the shard's marker.
        for (s, file) in files.iter().enumerate() {
            let total = WRITES_PER_SHARD * RECORD_BYTES;
            let data = file.pread(0, total).await.unwrap();
            let marker = u8::try_from(s).unwrap();
            assert!(
                data.iter().all(|&b| b == marker),
                "shard {s} file content corrupted under contention"
            );
        }

        // Sync amortisation: total fsync count must be far less than
        // SHARDS * WRITES_PER_SHARD. Loose upper bound (exact count
        // depends on batch timing) but proves aggregation happened.
        let total_sync: u64 = files.iter().map(|f| f.sync_count()).sum();
        let writes = u64::try_from(SHARDS * WRITES_PER_SHARD).unwrap();
        assert!(
            total_sync < writes,
            "expected fsync amortisation, got {total_sync} syncs for {writes} writes"
        );
    }

    /// Crash-recovery gate. 100 deterministic iterations driven by
    /// a seeded xorshift PRNG: each iteration randomises
    /// (shards, writes-per-shard, record bytes), commits every write
    /// at `Durability::Power`, then *drops* every handle (committer
    /// entries + file Arcs) and reopens each backing file fresh.
    ///
    /// Post-condition: every acked Power write must be readable from
    /// the reopened file at the exact (offset, size) the committer
    /// returned, with byte-for-byte content match. Captures three
    /// classes of bug at once:
    ///   - lost writes (batch dropped before sync)
    ///   - mis-routed writes (shard A's bytes land in shard B's file)
    ///   - offset accounting drift (sequential writes overlap or skip)
    ///
    /// Deterministic seed: failures reproduce by re-running the same
    /// iteration index.
    #[tokio::test]
    async fn test_crash_recovery_100_iter_random_seed() {
        // Tiny xorshift64* PRNG. Avoids pulling rand into core dev-deps.
        // Period 2^64-1, statistical quality good enough for randomising
        // workload shapes.
        struct Rng(u64);
        impl Rng {
            fn new(seed: u64) -> Self {
                Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1))
            }
            fn next_u64(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                self.0 = x;
                x.wrapping_mul(0x2545_F491_4F6C_DD1D)
            }
            fn range(&mut self, lo: usize, hi_inclusive: usize) -> usize {
                let span = (hi_inclusive - lo + 1) as u64;
                lo + (self.next_u64() % span) as usize
            }
            fn byte(&mut self) -> u8 {
                (self.next_u64() & 0xFF) as u8
            }
        }

        const ITERATIONS: u64 = 100;

        for seed in 0..ITERATIONS {
            let mut rng = Rng::new(seed);
            let shards = rng.range(1, 4);
            let writes_per_shard = rng.range(8, 80);
            let record_bytes = rng.range(16, 256);

            let dir = TempDir::new().unwrap();
            let sc = SharedCommitter::new();

            // Pre-generate the payload for each (shard, write_idx) so
            // both write side and verify side use the same bytes.
            // Shape: payloads[shard][write_idx] = Vec<u8> of record_bytes.
            let mut payloads: Vec<Vec<Vec<u8>>> = Vec::with_capacity(shards);
            for s in 0..shards {
                let mut shard_payloads: Vec<Vec<u8>> = Vec::with_capacity(writes_per_shard);
                for w in 0..writes_per_shard {
                    let marker = rng
                        .byte()
                        .wrapping_add(u8::try_from(s & 0xFF).unwrap())
                        .wrapping_add(u8::try_from(w & 0xFF).unwrap());
                    shard_payloads.push(vec![marker; record_bytes]);
                }
                payloads.push(shard_payloads);
            }

            // Attach each shard's file; keep paths for the reopen pass.
            let mut paths = Vec::with_capacity(shards);
            let mut entries = Vec::with_capacity(shards);
            for s in 0..shards {
                let path = dir.path().join(format!("s{s}.bin"));
                let file = Arc::new(PlatformFile::create(&path).unwrap());
                let entry = sc.attach(file.clone(), 0).await;
                paths.push(path);
                entries.push(entry);
                // Original file Arc dropped end-of-iteration with the
                // entry; the committer holds its own clone internally
                // until Detach completes.
            }

            // Drive writes concurrently across shards. Order within a
            // shard is sequential to make offset verification trivial.
            let mut handles = Vec::with_capacity(shards);
            for (s, entry) in entries.iter().cloned().enumerate() {
                let shard_payloads = payloads[s].clone();
                handles.push(tokio::spawn(async move {
                    let mut acks = Vec::with_capacity(shard_payloads.len());
                    for payload in shard_payloads {
                        let ack = entry
                            .append(payload, Durability::Power, None)
                            .await
                            .unwrap();
                        acks.push(ack);
                    }
                    acks
                }));
            }
            let mut per_shard_acks: Vec<Vec<(u64, u32)>> = Vec::with_capacity(shards);
            for h in handles {
                per_shard_acks.push(h.await.unwrap());
            }

            // Force a flush before tearing down to make sure the last
            // batch hits the disk. Mirrors what a graceful shutdown
            // does; an actual crash mid-batch is outside this test's
            // scope (handled at the vLog recovery-scan layer).
            for entry in &entries {
                entry.flush().await.unwrap();
            }

            // Simulated crash: drop every committer entry + the original
            // file Arc by clearing the vectors. The bg task's
            // FileState clone is the only thing keeping the fd alive
            // briefly; once Detach is processed it goes too.
            drop(entries);

            // Verify pass: reopen each file fresh and read back.
            for (s, path) in paths.iter().enumerate() {
                let reopened = PlatformFile::open(path).unwrap();
                for (w, &(off, sz)) in per_shard_acks[s].iter().enumerate() {
                    assert_eq!(
                        sz as usize, record_bytes,
                        "seed {seed} shard {s} entry {w}: size mismatch"
                    );
                    let mut buf = vec![0u8; sz as usize];
                    let n = reopened.pread_sync(off, &mut buf).unwrap_or_else(|e| {
                        panic!(
                            "seed {seed} shard {s} entry {w}: pread at off={off} sz={sz} failed: {e}"
                        )
                    });
                    assert_eq!(
                        n, sz as usize,
                        "seed {seed} shard {s} entry {w}: short read {n} < {sz}"
                    );
                    assert_eq!(
                        buf, payloads[s][w],
                        "seed {seed} shard {s} entry {w} off={off} content mismatch"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn test_relaxed_in_mixed_batch_gets_durability() {
        let dir = TempDir::new().unwrap();
        let file = make_file(&dir);
        let sc = SharedCommitter::new();
        let entry = sc.attach(file.clone(), 0).await;

        // Two appends submitted concurrently land in the same batch
        // window; the Power request promotes the whole batch to fsync.
        let e1 = entry.clone();
        let e2 = entry.clone();
        let h1 =
            tokio::spawn(async move { e1.append(vec![0u8; 64], Durability::Relaxed, None).await });
        let h2 =
            tokio::spawn(async move { e2.append(vec![0u8; 64], Durability::Power, None).await });
        h1.await.unwrap().unwrap();
        h2.await.unwrap().unwrap();
        assert!(
            file.sync_count() >= 1,
            "a Power entry must force the batch to flush"
        );
    }

    /// A committer on `tx`'s loop, at most `files` attached at once.
    fn committer_on(tx: &mpsc::Sender<Msg>, files: usize) -> SharedCommitter {
        SharedCommitter {
            tx: tx.clone(),
            files: Arc::new(Semaphore::new(files)),
        }
    }

    /// A shared committer on its own loop, a file to attach, and an attached
    /// one for [`park`] to detach.
    async fn unparked_committer(
        dir: &TempDir,
    ) -> (
        mpsc::Sender<Msg>,
        SharedCommitter,
        Arc<PlatformFile>,
        SharedCommitterEntry,
        tokio::task::JoinHandle<()>,
    ) {
        let (tx, task) = queued_loop();
        let sc = committer_on(&tx, 8);
        let first = sc
            .attach(
                Arc::new(PlatformFile::create(&dir.path().join("first.bin")).unwrap()),
                0,
            )
            .await;
        let file = Arc::new(PlatformFile::create(&dir.path().join("second.bin")).unwrap());
        (tx, sc, file, first, task)
    }

    /// The committer's loop stopped at the detach gate on `first`'s detach, with
    /// room for a test to line things up behind it. The guard reopens it.
    fn park(first: SharedCommitterEntry) -> std::sync::MutexGuard<'static, ()> {
        let gate = failpoint::detach_gate::close();
        let entered = failpoint::detach_gate::counts().0;
        drop(first);
        failpoint::detach_gate::wait(|e, _| e > entered);
        gate
    }

    /// Past every message queued so far, and every file's removal among them.
    async fn barrier(tx: &mpsc::Sender<Msg>) {
        let (flush, done) = flush_msg();
        tx.send(flush).await.unwrap();
        done.await.unwrap().unwrap();
    }

    /// Nothing of the file left: its hold gone, the table empty and freed.
    fn assert_removed(token: &Arc<()>, path: &str) {
        assert_eq!(
            Arc::strong_count(token),
            1,
            "{path}: the file's state and its credit stayed"
        );
        assert_eq!(
            failpoint::detach_gate::table(),
            (0, 0),
            "{path}: the table after the last detach"
        );
    }

    /// A file's last handle going while the inbox is full still detaches it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_detach_past_a_full_inbox_still_removes_its_file() {
        let dir = TempDir::new().unwrap();
        let (tx, sc, file, first, _task) = unparked_committer(&dir).await;
        let token = Arc::new(());
        let entry = sc
            .attach_held(file, 0, Some(Box::new(Arc::clone(&token))), None)
            .await;
        let gate = park(first);
        let mut queued = Vec::new();
        loop {
            let (flush, done) = flush_msg();
            match tx.try_send(flush) {
                Ok(()) => queued.push(done),
                Err(mpsc::error::TrySendError::Full(_)) => break,
                Err(e) => panic!("{e}"),
            }
        }
        assert!(
            !queued.is_empty(),
            "the inbox was full before the fixture filled it"
        );
        drop(entry);
        drop(gate);
        for done in queued {
            done.await.unwrap().unwrap();
        }
        barrier(&tx).await;
        assert_removed(&token, "inbox full");
    }

    /// A detach that finds its file in the pending batch removes it all the
    /// same, and the write in the batch lands and is answered.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    // The failpoint gate is a std guard held across awaits on purpose: the test
    // parks a background task on it. One test at a time, no other holder.
    #[allow(clippy::await_holding_lock)]
    async fn a_detach_during_a_batch_removes_its_file_after_the_batch() {
        let dir = TempDir::new().unwrap();
        let (tx, sc, file, first, _task) = unparked_committer(&dir).await;
        let token = Arc::new(());
        let entry = sc
            .attach_held(file, 0, Some(Box::new(Arc::clone(&token))), None)
            .await;
        let gate = park(first);
        let (append, answer) = append_msg(entry.file_id(), vec![5u8; 16], Durability::Kernel);
        tx.send(append).await.unwrap();
        drop(entry);
        drop(gate);
        let landed = answer.await.unwrap();
        assert!(
            landed.is_ok(),
            "the write queued before the detach did not land: {landed:?}"
        );
        barrier(&tx).await;
        assert_removed(&token, "detach during a batch");
    }

    /// An attach abandoned once its message is queued leaves nothing behind:
    /// nothing else would ever detach that file.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    // The failpoint gate is a std guard held across awaits on purpose: the test
    // parks a background task on it. One test at a time, no other holder.
    #[allow(clippy::await_holding_lock)]
    async fn an_abandoned_attach_leaves_no_state_behind() {
        let dir = TempDir::new().unwrap();
        let (tx, sc, file, first, _task) = unparked_committer(&dir).await;
        let token = Arc::new(());
        let gate = park(first);
        {
            let mut attaching =
                Box::pin(sc.attach_held(file, 0, Some(Box::new(Arc::clone(&token))), None));
            tokio::select! {
                biased;
                _ = &mut attaching => panic!("the attach ended with its loop parked"),
                () = std::future::ready(()) => {}
            }
        }
        assert_eq!(
            Arc::strong_count(&token),
            2,
            "the attach was not queued when it was abandoned"
        );
        drop(gate);
        barrier(&tx).await;
        assert_removed(&token, "attach abandoned");
    }

    /// At the file limit the next attach waits outside the inbox. With it at
    /// the door and the inbox empty, the files admitted still write, flush and
    /// detach, and a detach lets it in. An inbox of three, two files: an attach
    /// taking a slot before its admission would take the last one, and nothing
    /// queued would ever give it back.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_file_limit_leaves_the_inbox_to_the_files_admitted() {
        let dir = TempDir::new().unwrap();
        let (tx, rx) = mpsc::channel(3);
        let _task = tokio::spawn(committer_loop(rx));
        let sc = committer_on(&tx, 2);
        let file = |name: &str| Arc::new(PlatformFile::create(&dir.path().join(name)).unwrap());
        let (a, b) = (
            sc.attach(file("a.bin"), 0).await,
            sc.attach(file("b.bin"), 0).await,
        );
        let mut next = Box::pin(sc.attach(file("c.bin"), 0));
        tokio::select! {
            biased;
            _ = &mut next => panic!("a third file admitted past a limit of two"),
            () = std::future::ready(()) => {}
        }
        // Immediate, and no queue to wait for: both attaches have been answered.
        let (flush, done) = flush_msg();
        tx.try_send(flush).unwrap_or_else(|e| {
            panic!("with the next file waiting, the empty inbox refuses a flush: {e}")
        });
        done.await.unwrap().unwrap();
        // The bound only ends a failure: nothing here waits for it to pass.
        let bound = Duration::from_secs(60);
        tokio::time::timeout(bound, a.append(vec![1u8; 16], Durability::Kernel, None))
            .await
            .expect("an admitted file's write hung at the limit")
            .unwrap();
        tokio::time::timeout(bound, a.flush())
            .await
            .expect("an admitted file's flush hung at the limit")
            .unwrap();
        drop(b);
        let c = tokio::time::timeout(bound, &mut next)
            .await
            .expect("the next file stayed out after a detach");
        tokio::time::timeout(bound, c.append(vec![2u8; 16], Durability::Kernel, None))
            .await
            .expect("the file let in could not write")
            .unwrap();
        drop((a, c));
        barrier(&tx).await;
        assert_eq!(
            failpoint::detach_gate::table(),
            (0, 0),
            "the table after the last detach"
        );
    }

    /// A detach that flushes its file's batch keeps what each write asked for:
    /// a write at `Power` is synced before it is answered.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    // The failpoint gate is a std guard held across awaits on purpose: the test
    // parks a background task on it. One test at a time, no other holder.
    #[allow(clippy::await_holding_lock)]
    async fn a_detach_during_a_batch_keeps_its_writes_durability() {
        let dir = TempDir::new().unwrap();
        let (tx, sc, file, first, _task) = unparked_committer(&dir).await;
        let entry = sc.attach(Arc::clone(&file), 0).await;
        let gate = park(first);
        let (append, answer) = append_msg(entry.file_id(), vec![6u8; 16], Durability::Power);
        tx.send(append).await.unwrap();
        drop(entry);
        drop(gate);
        answer.await.unwrap().unwrap();
        assert!(
            file.sync_count() >= 1,
            "a write at Power answered before its sync"
        );
        barrier(&tx).await;
    }
}
