// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]

//! Strict read-only verification of a store's segments, apart from recovery.
//!
//! Recovery accepts the first unreadable record of a segment as the end of
//! what it holds: that is the right rule after a crash, and it cannot tell a
//! torn tail from damage. A verification that qualifies a store (a copy taken
//! after a clean shutdown) needs that difference, so this scans EVERY segment
//! from its first byte - a snapshot covers nothing here - with the recovery
//! parser, and records where and why each scan stopped.
//!
//! Two answers, kept apart. **Structure**, what the bytes show:
//!
//! - **intact**: every segment read to its end, or to a tail of zero bytes
//!   (the preallocation), and the snapshot, if any, names only records the
//!   scan read, by offset, key and size;
//! - **indeterminate**: the data cannot say whether it is a legitimate tail or
//!   damage - an unreadable last record, a record cut by the end of the file,
//!   a batch with members missing, an undecodable snapshot;
//! - **damaged**: an unreadable record with written bytes after it, or a
//!   snapshot that contradicts what the scan read.
//!
//! **Completeness**, only against a boundary declared from outside
//! ([`StoreReport::covers`]), and only up to it. Nothing on disk bounds the
//! log: records lost at its END read as preallocation, and a snapshot that
//! agrees with the records it names says nothing of writes after it.

use std::io;
use std::ops::ControlFlow;
use std::path::Path;

use skeg_platform::PlatformFile;

use crate::record::HEADER_SIZE;
use crate::segment::{ScanStop, for_each_record_until, list_segments, segment_path};
use crate::vlog::BatchGate;

/// What the bytes on disk show about the store's structure. `Intact` says
/// every segment reads to a determinate end and nothing contradicts the
/// snapshot; it does not say no confirmed record was lost: only a boundary
/// declared from outside can, see [`StoreReport::covers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Structure {
    Intact,
    Indeterminate,
    Damaged,
}

/// What a segment's scan found short of its end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finding {
    /// An unreadable record with written bytes after it: rejected.
    DamageBeforeData { at: u64, stop: ScanStop },
    /// The last record, whole, unreadable, zeros after it: a write that did
    /// not finish or damage, and nothing here says which.
    UnreadableLastRecord { at: u64, stop: ScanStop },
    /// A record the end of the file cuts: a write that did not finish, or a
    /// file that lost its end.
    IncompleteTail { at: u64, stop: ScanStop },
    /// A batch with members missing: recovery drops it whole, so the store
    /// ends at `batch_start`, before the last record read.
    IncompleteBatch { batch_start: u64, records_end: u64 },
}

impl Finding {
    fn structure(&self) -> Structure {
        match self {
            Self::DamageBeforeData { .. } => Structure::Damaged,
            _ => Structure::Indeterminate,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentReport {
    pub id: u16,
    pub physical_len: u64,
    /// Every byte up to here was read: records, then the bytes past them.
    pub examined_end: u64,
    /// End of the last record that decoded.
    pub records_end: u64,
    /// End of the last complete batch: where recovery would resume.
    pub batch_end: u64,
    pub stop: ScanStop,
    /// Every byte from `records_end` to the end of the file is zero.
    pub tail_zero: bool,
    pub finding: Option<Finding>,
    records: Vec<RecordAt>,
    /// Where a scan could resume: before a record that no batch has claimed,
    /// and where the last complete batch ends.
    resume_points: Vec<u64>,
}

/// Where a record the scan read starts, its padded size and its key: what a
/// snapshot entry has to agree with.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordAt {
    offset: u64,
    padded: u32,
    key: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotCheck {
    Absent,
    /// A file is there and does not decode: it bounds nothing.
    Unreadable,
    /// Every entry names a record the scan read, by offset, key and size, and
    /// the covered prefix lies within what was read. Agreement with those
    /// records only: not a bound on what was written after the snapshot.
    Agrees {
        entries: usize,
    },
    /// An entry (or the covered prefix) points past what the scan read.
    BeyondValid {
        segment: u16,
        offset: u64,
    },
    UnknownSegment {
        segment: u16,
    },
    /// An entry inside what the scan read, at an offset where no record
    /// starts.
    NotARecord {
        segment: u16,
        offset: u64,
    },
    /// An entry at a record's start whose key or size is another's.
    EntryMismatch {
        segment: u16,
        offset: u64,
    },
    /// A covered prefix (`hwm_offset`) that recovery would resume from inside
    /// a record or between the members of a batch.
    BadResumePoint {
        segment: u16,
        offset: u64,
    },
}

/// An access of the verification a test can make fail, to see that its
/// failure fails the verification rather than reading as an absence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    SnapshotExists,
    SnapshotRead,
}

#[cfg(test)]
thread_local! {
    static ARMED: std::cell::Cell<Option<Access>> = const { std::cell::Cell::new(None) };
    static FIRED: std::cell::Cell<Option<Access>> = const { std::cell::Cell::new(None) };
}

/// Fail `access` once, on this thread.
#[cfg(test)]
pub(crate) fn arm(access: Access) {
    ARMED.with(|a| a.set(Some(access)));
    FIRED.with(|f| f.set(None));
}

/// Did the armed `access` fail since it was armed?
#[cfg(test)]
pub(crate) fn fired(access: Access) -> bool {
    FIRED.with(|f| f.get() == Some(access))
}

/// `r`, or a failure in its place when a test armed `access`: the failure
/// then takes the path a real one would.
fn injected<T>(access: Access, r: io::Result<T>) -> io::Result<T> {
    #[cfg(test)]
    if ARMED.with(|a| a.get() == Some(access)) {
        ARMED.with(|a| a.set(None));
        FIRED.with(|f| f.set(Some(access)));
        return Err(io::Error::other(format!("injected: {access:?}")));
    }
    #[cfg(not(test))]
    let _ = access;
    r
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreReport {
    pub segments: Vec<SegmentReport>,
    pub snapshot: SnapshotCheck,
    pub structure: Structure,
}

/// A declared boundary the store does not reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shortfall {
    pub segment: u16,
    pub declared: u64,
    /// Where the segment's complete batches end (0 for a missing segment).
    pub found: u64,
}

impl StoreReport {
    /// Whether each segment's complete batches reach the offset `declared`
    /// gives it (segment id -> byte). Offsets only: it assumes the segments
    /// read are the ones the boundary was taken from - nothing here ties a
    /// boundary to a store's or a segment's identity - and it says nothing of
    /// whether the records up to there are the operations that were
    /// confirmed. Nothing on disk supplies the boundary: a snapshot only
    /// agrees with the records it names. Meaningful with
    /// [`Structure::Intact`].
    ///
    /// # Errors
    ///
    /// The first segment, in id order, that falls short.
    pub fn reaches(
        &self,
        declared: &std::collections::BTreeMap<u16, u64>,
    ) -> Result<(), Shortfall> {
        for (&segment, &end) in declared {
            let found = self
                .segments
                .iter()
                .find(|s| s.id == segment)
                .map_or(0, |s| s.batch_end);
            if found < end {
                return Err(Shortfall {
                    segment,
                    declared: end,
                    found,
                });
            }
        }
        Ok(())
    }
}

/// Whether `[from, to)` of the file holds only zero bytes.
/// Read through a buffer no wider than the range, and none for an empty one.
pub(crate) fn zeros(pf: &PlatformFile, from: u64, to: u64) -> io::Result<bool> {
    zeros_in(pf, from, to, &mut Vec::new(), crate::segment::ZERO_CHECK)
}

/// [`zeros`], through `buf` at its capacity: no buffer taken beside it.
/// Only an empty `buf` takes one, no wider than the range or `chunk`.
/// Holes are skipped unread: a hole reads as zeros. A range past the file's
/// end is an error, holes or not.
pub(crate) fn zeros_in(
    pf: &PlatformFile,
    from: u64,
    to: u64,
    buf: &mut Vec<u8>,
    chunk: usize,
) -> io::Result<bool> {
    if from >= to {
        return Ok(true);
    }
    if pf.size()? < to {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "segment shorter than its length",
        ));
    }
    if buf.capacity() == 0 {
        buf.reserve_exact(zero_check_bytes(from, to).min(chunk.max(1)));
    }
    let mut at = from;
    while at < to {
        let Some((start, end)) = pf.next_data(at)? else {
            return Ok(true);
        };
        if start >= to {
            return Ok(true);
        }
        if !zeros_read(pf, start.max(at), end.min(to), buf)? {
            return Ok(false);
        }
        at = end.min(to);
    }
    Ok(true)
}

/// `[from, to)` read through `buf` at its capacity, every byte zero.
fn zeros_read(pf: &PlatformFile, from: u64, to: u64, buf: &mut Vec<u8>) -> io::Result<bool> {
    let width = buf.capacity() as u64;
    let mut at = from;
    while at < to {
        let want = usize::try_from((to - at).min(width)).expect("bounded by the buffer");
        // Filled once and only read into after: re-zeroing a wide buffer for
        // every read costs as much as the read in an unoptimized build.
        if buf.len() < want {
            buf.resize(want, 0);
        }
        let n = pf.pread_sync(at, &mut buf[..want])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "segment shorter than its length",
            ));
        }
        if !all_zero(&buf[..n]) {
            return Ok(false);
        }
        at += n as u64;
    }
    Ok(true)
}

/// Whether every byte of `bytes` is zero, compared block by block against a
/// zero block (a `memcmp`, fast in any build) rather than byte by byte.
fn all_zero(bytes: &[u8]) -> bool {
    const ZERO: [u8; 4096] = [0; 4096];
    bytes.chunks(ZERO.len()).all(|c| c == &ZERO[..c.len()])
}

/// The buffer [`zeros`] takes for `[from, to)`.
pub(crate) fn zero_check_bytes(from: u64, to: u64) -> usize {
    usize::try_from(
        to.saturating_sub(from)
            .min(crate::segment::ZERO_CHECK as u64),
    )
    .expect("bounded by the check")
}

fn verify_segment(dir: &Path, id: u16) -> io::Result<SegmentReport> {
    let path = segment_path(dir, id);
    let pf = PlatformFile::open_read_only(&path)?;
    let physical_len = std::fs::metadata(&path)?.len();
    let mut gate = BatchGate::default();
    let mut records = Vec::new();
    let mut resume_points = Vec::new();
    let (records_end, stop) = for_each_record_until(&pf, 0, |off, rec| {
        if !gate.in_batch() {
            resume_points.push(off);
        }
        records.push(RecordAt {
            offset: off,
            padded: u32::try_from(crate::record::padded_record_size(
                rec.key.len(),
                rec.value.len(),
            ))
            .expect("a record fits a segment"),
            key: rec.key.to_vec(),
        });
        gate.feed(off, rec.to_owned(), |_, _| {});
        ControlFlow::Continue(())
    })?;
    let batch_end = gate.safe_end(records_end);
    if resume_points.last() != Some(&batch_end) {
        resume_points.push(batch_end);
    }
    let tail_zero = zeros(&pf, records_end, physical_len)?;
    let after = |len: u64| zeros(&pf, (records_end + len).min(physical_len), physical_len);
    let finding = match stop {
        ScanStop::EndOfFile => None,
        _ if tail_zero => None,
        ScanStop::CrcMismatch { padded } | ScanStop::UnknownKind { padded } => {
            Some(if after(padded as u64)? {
                Finding::UnreadableLastRecord {
                    at: records_end,
                    stop,
                }
            } else {
                Finding::DamageBeforeData {
                    at: records_end,
                    stop,
                }
            })
        }
        ScanStop::ImplausibleLength => Some(if after(HEADER_SIZE as u64)? {
            Finding::UnreadableLastRecord {
                at: records_end,
                stop,
            }
        } else {
            Finding::DamageBeforeData {
                at: records_end,
                stop,
            }
        }),
        ScanStop::IncompleteHeader | ScanStop::IncompleteRecord => Some(Finding::IncompleteTail {
            at: records_end,
            stop,
        }),
        ScanStop::Caller | ScanStop::WindowRefused { .. } => {
            unreachable!("the scan above never stops itself")
        }
    };
    let finding = finding.or(
        (batch_end < records_end).then_some(Finding::IncompleteBatch {
            batch_start: batch_end,
            records_end,
        }),
    );
    Ok(SegmentReport {
        id,
        physical_len,
        examined_end: physical_len,
        records_end,
        batch_end,
        stop,
        tail_zero,
        finding,
        records,
        resume_points,
    })
}

/// The snapshot against the segments. Absent only when established absent:
/// a snapshot whose presence cannot be checked, or that cannot be read, fails
/// the verification; one that reads and does not decode is `Unreadable`.
fn check_snapshot(dir: &Path, segments: &[SegmentReport]) -> io::Result<SnapshotCheck> {
    let path = crate::snapshot::snapshot_path(dir);
    if !injected(Access::SnapshotExists, path.try_exists())? {
        return Ok(SnapshotCheck::Absent);
    }
    let raw = injected(Access::SnapshotRead, std::fs::read(&path))?;
    Ok(snapshot_against(&raw, segments))
}

fn snapshot_against(raw: &[u8], segments: &[SegmentReport]) -> SnapshotCheck {
    let Some(snap) = crate::snapshot::decode(raw) else {
        return SnapshotCheck::Unreadable;
    };
    let seg = |id: u16| segments.iter().find(|s| s.id == id);
    let Some(hwm) = seg(snap.hwm) else {
        return SnapshotCheck::UnknownSegment { segment: snap.hwm };
    };
    if snap.hwm_offset > hwm.batch_end {
        return SnapshotCheck::BeyondValid {
            segment: snap.hwm,
            offset: snap.hwm_offset,
        };
    }
    if hwm.resume_points.binary_search(&snap.hwm_offset).is_err() {
        return SnapshotCheck::BadResumePoint {
            segment: snap.hwm,
            offset: snap.hwm_offset,
        };
    }
    for (key, e) in &snap.entries {
        let Some(s) = seg(e.segment_id) else {
            return SnapshotCheck::UnknownSegment {
                segment: e.segment_id,
            };
        };
        let (at, end) = (u64::from(e.offset), u64::from(e.offset) + u64::from(e.size));
        if end > s.batch_end {
            return SnapshotCheck::BeyondValid {
                segment: e.segment_id,
                offset: at,
            };
        }
        let Ok(i) = s.records.binary_search_by_key(&at, |r| r.offset) else {
            return SnapshotCheck::NotARecord {
                segment: e.segment_id,
                offset: at,
            };
        };
        if s.records[i].key != *key || u64::from(s.records[i].padded) != u64::from(e.size) {
            return SnapshotCheck::EntryMismatch {
                segment: e.segment_id,
                offset: at,
            };
        }
    }
    SnapshotCheck::Agrees {
        entries: snap.entries.len(),
    }
}

/// Verify every segment of the store at `dir` and its snapshot, reading only.
/// The store must be quiescent: the caller hands over a copy, or a store no
/// process has open.
///
/// # Errors
///
/// Any I/O error fails the whole verification: there is no partial report.
pub fn verify_store(dir: &Path) -> io::Result<StoreReport> {
    let segments = list_segments(dir)?
        .into_iter()
        .map(|id| verify_segment(dir, id))
        .collect::<io::Result<Vec<_>>>()?;
    let snapshot = check_snapshot(dir, &segments)?;
    let from_snapshot = match snapshot {
        SnapshotCheck::Absent | SnapshotCheck::Agrees { .. } => Structure::Intact,
        SnapshotCheck::Unreadable => Structure::Indeterminate,
        SnapshotCheck::BeyondValid { .. }
        | SnapshotCheck::UnknownSegment { .. }
        | SnapshotCheck::NotARecord { .. }
        | SnapshotCheck::EntryMismatch { .. }
        | SnapshotCheck::BadResumePoint { .. } => Structure::Damaged,
    };
    let structure = segments
        .iter()
        .filter_map(|s| s.finding.as_ref().map(Finding::structure))
        .chain([from_snapshot])
        .max_by_key(|v| match v {
            Structure::Intact => 0,
            Structure::Indeterminate => 1,
            Structure::Damaged => 2,
        })
        .expect("one verdict at least");
    Ok(StoreReport {
        segments,
        snapshot,
        structure,
    })
}

/// Batches as [`BatchGate`] follows them, by their count alone: whether a
/// record is a member of an unfinished one, and where the last complete one
/// ends. Nothing of the members held.
#[derive(Default)]
struct Bounds {
    expect: Option<usize>,
    members: usize,
    start: Option<u64>,
}

impl Bounds {
    fn in_batch(&self) -> bool {
        self.expect.is_some()
    }

    fn feed(&mut self, offset: u64, kind: crate::record::RecordKind, value: &[u8]) {
        if kind == crate::record::RecordKind::BatchBegin {
            let n = value
                .get(..4)
                .and_then(|b| b.try_into().ok())
                .map_or(0, u32::from_le_bytes) as usize;
            self.members = 0;
            self.expect = (n > 0).then_some(n);
            self.start = (n > 0).then_some(offset);
            return;
        }
        if let Some(n) = self.expect {
            self.members += 1;
            if self.members == n {
                self.expect = None;
                self.start = None;
            }
        }
    }

    fn safe_end(&self, last_valid: u64) -> u64 {
        match (self.expect, self.start) {
            (Some(_), Some(start)) => start,
            _ => last_valid,
        }
    }
}

/// One segment's verification, without its records: [`SegmentReport`]'s
/// answers, each record handed to the caller as it is read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentScan {
    pub id: u16,
    pub physical_len: u64,
    pub records_end: u64,
    pub batch_end: u64,
    pub stop: ScanStop,
    pub tail_zero: bool,
    pub finding: Option<Finding>,
}

fn refused(bytes: usize) -> io::Error {
    io::Error::new(
        io::ErrorKind::OutOfMemory,
        format!("holding {bytes} bytes was refused"),
    )
}

/// Segment `id`, open in `pf`, scanned as [`verify_store`] scans it: `each`
/// gets every record's offset and whether recovery may resume before it
/// (no batch has claimed it) - nothing of the records is kept. `grow` is
/// asked before the scan's window and the tail check's buffer are made.
///
/// # Errors
///
/// A read's error, `each`'s, or a buffer `grow` refused
/// ([`io::ErrorKind::OutOfMemory`]).
pub fn scan_segment_within(
    id: u16,
    pf: &PlatformFile,
    grow: &mut dyn FnMut(usize) -> ControlFlow<()>,
    each: &mut dyn FnMut(u64, bool) -> io::Result<()>,
) -> io::Result<SegmentScan> {
    let physical_len = pf.size()?;
    let mut bounds = Bounds::default();
    let mut failed = None;
    let (records_end, stop) =
        crate::segment::for_each_record_within(pf, 0, &mut *grow, |off, rec| {
            if let Err(e) = each(off, !bounds.in_batch()) {
                failed = Some(e);
                return ControlFlow::Break(());
            }
            bounds.feed(off, rec.kind, rec.value);
            ControlFlow::Continue(())
        })?;
    if let Some(e) = failed {
        return Err(e);
    }
    if let ScanStop::WindowRefused { window } = stop {
        return Err(refused(window));
    }
    let batch_end = bounds.safe_end(records_end);
    let mut zeros_from = |from: u64| -> io::Result<bool> {
        let need = zero_check_bytes(from, physical_len);
        if need > 0 && grow(need).is_break() {
            return Err(refused(need));
        }
        zeros(pf, from, physical_len)
    };
    let tail_zero = zeros_from(records_end)?;
    let finding = match stop {
        ScanStop::EndOfFile => None,
        _ if tail_zero => None,
        ScanStop::CrcMismatch { padded } | ScanStop::UnknownKind { padded } => Some(
            if zeros_from((records_end + padded as u64).min(physical_len))? {
                Finding::UnreadableLastRecord {
                    at: records_end,
                    stop,
                }
            } else {
                Finding::DamageBeforeData {
                    at: records_end,
                    stop,
                }
            },
        ),
        ScanStop::ImplausibleLength => Some(
            if zeros_from((records_end + HEADER_SIZE as u64).min(physical_len))? {
                Finding::UnreadableLastRecord {
                    at: records_end,
                    stop,
                }
            } else {
                Finding::DamageBeforeData {
                    at: records_end,
                    stop,
                }
            },
        ),
        ScanStop::IncompleteHeader | ScanStop::IncompleteRecord => Some(Finding::IncompleteTail {
            at: records_end,
            stop,
        }),
        ScanStop::Caller | ScanStop::WindowRefused { .. } => {
            unreachable!("the scan above never stops itself")
        }
    };
    let finding = finding.or(
        (batch_end < records_end).then_some(Finding::IncompleteBatch {
            batch_start: batch_end,
            records_end,
        }),
    );
    Ok(SegmentScan {
        id,
        physical_len,
        records_end,
        batch_end,
        stop,
        tail_zero,
        finding,
    })
}

/// What a streamed snapshot check leaves to its caller: whether each entry
/// that passed the checks made here starts a record the scan read - the
/// boundaries are the caller's to join - and the first failure found here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntriesChecked {
    /// The snapshot, whole: `None` when the file does not read as one.
    pub snapshot: Option<SnapshotHeader>,
    /// The first entry, by its place in the file, failing a check made here.
    pub first: Option<(u64, SnapshotCheck)>,
    /// The entries the file holds.
    pub entries: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotHeader {
    pub hwm: u16,
    pub hwm_offset: u64,
}

/// The header of the snapshot `f`, when it has one: what the scans need to
/// know before they read (where recovery would resume).
///
/// # Errors
///
/// A read's error.
pub fn snapshot_header(f: &std::fs::File) -> io::Result<Option<SnapshotHeader>> {
    Ok(crate::snapshot::header_at(f)?.map(|(hwm, hwm_offset)| SnapshotHeader { hwm, hwm_offset }))
}

/// The snapshot `f` against the `scans`, entry by entry in the file's order,
/// as [`verify_store`] checks it but holding one record at a time: an entry
/// naming a segment no scan read, or past the segment's complete batches,
/// fails here; one whose record does not decode, or holds another key or
/// size, is passed to `boundary` as mismatching. Every entry that passes the
/// first two checks goes to `boundary` - its ordinal, segment, offset and
/// whether it mismatched - for the caller to join with the records' starts:
/// an entry not at one is `NotARecord`, before any mismatch. `open` gives a
/// segment's file; `grow` is asked before a record's buffer is made.
///
/// # Errors
///
/// A read's error, `boundary`'s, or a buffer `grow` refused.
pub fn snapshot_against_scans(
    f: &std::fs::File,
    scans: &[SegmentScan],
    open: &mut dyn FnMut(u16) -> io::Result<PlatformFile>,
    grow: &mut dyn FnMut(usize) -> ControlFlow<()>,
    boundary: &mut dyn FnMut(u64, u16, u64, bool) -> io::Result<()>,
) -> io::Result<EntriesChecked> {
    use std::os::unix::fs::FileExt;
    let Some(header) = snapshot_header(f)? else {
        return Ok(EntriesChecked {
            snapshot: None,
            first: None,
            entries: 0,
        });
    };
    let mut entries = 0u64;
    let mut first: Option<(u64, SnapshotCheck)> = None;
    let mut files: Vec<(u16, PlatformFile)> = Vec::new();
    let mut record: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    let whole = crate::snapshot::for_each_entry_at(
        f,
        &mut |ordinal, key_at, klen, segment, offset, size| {
            entries += 1;
            if first.is_some() {
                return Ok(());
            }
            let at = u64::from(offset);
            let Some(scan) = scans.iter().find(|s| s.id == segment) else {
                first = Some((ordinal, SnapshotCheck::UnknownSegment { segment }));
                return Ok(());
            };
            if at + u64::from(size) > scan.batch_end {
                first = Some((
                    ordinal,
                    SnapshotCheck::BeyondValid {
                        segment,
                        offset: at,
                    },
                ));
                return Ok(());
            }
            // The record the entry names, read whole, its key against the
            // entry's - read again in pieces from the snapshot.
            let size = size as usize;
            if size > record.capacity() {
                if grow(size).is_break() {
                    return Err(refused(size));
                }
                record = Vec::new();
                record.reserve_exact(size);
            }
            record.clear();
            record.resize(size, 0);
            let file = if let Some(i) = files.iter().position(|(id, _)| *id == segment) {
                &files[i].1
            } else {
                files.push((segment, open(segment)?));
                &files.last().expect("just pushed").1
            };
            let read = file.pread_sync(at, &mut record)?;
            let mismatch = match (read == size)
                .then(|| crate::record::decode_record_ref(&record))
                .and_then(Result::ok)
            {
                None => true,
                Some(rec) => {
                    let padded = crate::record::padded_record_size(rec.key.len(), rec.value.len());
                    if padded != size || rec.key.len() != klen as usize {
                        true
                    } else {
                        let mut same = true;
                        let mut done = 0usize;
                        while same && done < rec.key.len() {
                            let part = (rec.key.len() - done).min(chunk.len());
                            f.read_exact_at(&mut chunk[..part], key_at + done as u64)?;
                            same = chunk[..part] == rec.key[done..done + part];
                            done += part;
                        }
                        !same
                    }
                }
            };
            boundary(ordinal, segment, at, mismatch)
        },
    )?;
    if !whole {
        return Ok(EntriesChecked {
            snapshot: None,
            first: None,
            entries: 0,
        });
    }
    Ok(EntriesChecked {
        snapshot: Some(header),
        first,
        entries,
    })
}

/// The join [`verify_store_within`] leaves to its caller: every record's
/// start and every snapshot entry checked so far, and the first entry - by
/// its place in the file - not at a start (`NotARecord`) or, at one,
/// mismatching (`EntryMismatch`).
pub trait Boundaries {
    /// A record of `segment` starts at `offset`.
    ///
    /// # Errors
    /// The caller's own.
    fn start(&mut self, segment: u16, offset: u64) -> io::Result<()>;
    /// Entry `ordinal` names `offset` of `segment`; `mismatch` when the
    /// record there does not read as the entry says.
    ///
    /// # Errors
    /// The caller's own.
    fn entry(&mut self, ordinal: u64, segment: u16, offset: u64, mismatch: bool) -> io::Result<()>;
    /// The first entry failing the join, after every start and entry.
    ///
    /// # Errors
    /// The caller's own.
    fn first(&mut self) -> io::Result<Option<(u64, SnapshotCheck)>>;
}

/// [`StoreReport`]'s answers, without the records.
#[derive(Debug)]
pub struct Verified {
    pub segments: Vec<SegmentScan>,
    pub snapshot: SnapshotCheck,
    pub structure: Structure,
}

/// The store at `root` verified as [`verify_store`] verifies it, holding one
/// record at a time: the records' starts and the snapshot's entries go to
/// `boundaries` for the caller to join. `grow` is asked for the total the
/// verification holds - segment ids, scans, open files, its one buffer -
/// before that total is allocated.
///
/// # Errors
///
/// A read's error, `boundaries`', or a total `grow` refused
/// ([`io::ErrorKind::OutOfMemory`]).
pub fn verify_store_within(
    root: crate::vlog::Root<'_>,
    grow: &mut dyn FnMut(u64) -> ControlFlow<()>,
    boundaries: &mut dyn Boundaries,
) -> io::Result<Verified> {
    use std::cell::{Cell, RefCell};
    let snapshot = match root {
        crate::vlog::Root::Path(p) => {
            match std::fs::File::open(crate::snapshot::snapshot_path(p)) {
                Ok(f) => Some(f),
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            }
        }
        crate::vlog::Root::Dir(d) => crate::snapshot::open_beneath(d)?,
    };
    let header = match &snapshot {
        Some(f) => snapshot_header(f)?,
        None => None,
    };
    let ids = root.segments_held(0, &mut |total| grow(total))?;
    // Asked from each closure below, never two at once.
    let grow = RefCell::new(grow);
    // What is held for the whole verification, and what beside it now.
    let held =
        Cell::new(2 * ids.len() as u64 + (ids.len() * std::mem::size_of::<SegmentScan>()) as u64);
    let ask = |beside: u64| {
        let total = held.get().saturating_add(beside);
        if (grow.borrow_mut())(total).is_break() {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("holding {total} bytes was refused"),
            ));
        }
        Ok(())
    };
    ask(0)?;
    let mut scans = Vec::with_capacity(ids.len());
    let mut resumes = false;
    for &id in &ids {
        let pf = root.open_segment(id)?;
        let at_hwm = header.filter(|h| h.hwm == id);
        let scan = scan_segment_within(
            id,
            &pf,
            &mut |b| match ask(b as u64) {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            },
            &mut |off, resumable| {
                if header.is_some() {
                    boundaries.start(id, off)?;
                }
                resumes |= resumable && at_hwm.is_some_and(|h| h.hwm_offset == off);
                Ok(())
            },
        )?;
        resumes |= at_hwm.is_some_and(|h| h.hwm_offset == scan.batch_end);
        scans.push(scan);
    }
    let check = match &snapshot {
        None => SnapshotCheck::Absent,
        Some(f) => {
            // The snapshot's reader beside the files the entries open, asked
            // for before it is made.
            held.set(held.get() + crate::snapshot::STATS_WORKING);
            ask(0)?;
            let checked = snapshot_against_scans(
                f,
                &scans,
                &mut |id| {
                    ask(crate::vlog::OPEN_PER_SEGMENT)?;
                    held.set(held.get() + crate::vlog::OPEN_PER_SEGMENT);
                    root.open_segment(id)
                },
                &mut |b| match ask(b as u64) {
                    Ok(()) => ControlFlow::Continue(()),
                    Err(_) => ControlFlow::Break(()),
                },
                &mut |ordinal, segment, offset, mismatch| {
                    boundaries.entry(ordinal, segment, offset, mismatch)
                },
            )?;
            match checked.snapshot {
                None => SnapshotCheck::Unreadable,
                Some(h) => match scans.iter().find(|s| s.id == h.hwm) {
                    None => SnapshotCheck::UnknownSegment { segment: h.hwm },
                    Some(s) if h.hwm_offset > s.batch_end => SnapshotCheck::BeyondValid {
                        segment: h.hwm,
                        offset: h.hwm_offset,
                    },
                    Some(_) if !resumes => SnapshotCheck::BadResumePoint {
                        segment: h.hwm,
                        offset: h.hwm_offset,
                    },
                    Some(_) => match [checked.first, boundaries.first()?]
                        .into_iter()
                        .flatten()
                        .min_by_key(|(o, _)| *o)
                    {
                        Some((_, c)) => c,
                        None => SnapshotCheck::Agrees {
                            entries: checked.entries as usize,
                        },
                    },
                },
            }
        }
    };
    let from_snapshot = match check {
        SnapshotCheck::Absent | SnapshotCheck::Agrees { .. } => Structure::Intact,
        SnapshotCheck::Unreadable => Structure::Indeterminate,
        _ => Structure::Damaged,
    };
    let rank = |v: &Structure| match v {
        Structure::Intact => 0,
        Structure::Indeterminate => 1,
        Structure::Damaged => 2,
    };
    let structure = scans
        .iter()
        .filter_map(|s| s.finding.as_ref().map(Finding::structure))
        .chain([from_snapshot])
        .max_by_key(rank)
        .expect("one at least");
    Ok(Verified {
        segments: scans,
        snapshot: check,
        structure,
    })
}

#[cfg(test)]
#[path = "verify_stream_tests.rs"]
mod stream_tests;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use tempfile::TempDir;

    use super::{Finding, Shortfall, SnapshotCheck, Structure, verify_store};
    use crate::record::{RecordKind, encode_record};
    use crate::segment::{ScanStop, segment_path};

    fn rec(key: &[u8], val: &[u8], ts: u64) -> Vec<u8> {
        encode_record(key, val, RecordKind::Scalar, ts)
    }

    /// One segment of these records, then zeros up to `prealloc` bytes.
    fn segment(dir: &Path, id: u16, records: &[Vec<u8>], prealloc: Option<usize>) -> Vec<u8> {
        let mut bytes: Vec<u8> = records.concat();
        if let Some(n) = prealloc {
            assert!(n >= bytes.len());
            bytes.resize(n, 0);
        }
        std::fs::write(segment_path(dir, id), &bytes).unwrap();
        bytes
    }

    fn four(ts0: u64) -> Vec<Vec<u8>> {
        (0..4)
            .map(|i| rec(format!("k{i}").as_bytes(), &[i as u8 + 1; 40], ts0 + i))
            .collect()
    }

    /// Names, sizes and bytes of every file: a verification changes none.
    fn listing(dir: &Path) -> BTreeMap<String, Vec<u8>> {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| {
                (
                    e.file_name().to_string_lossy().into_owned(),
                    std::fs::read(e.path()).unwrap(),
                )
            })
            .collect()
    }

    fn verify(dir: &Path) -> super::StoreReport {
        let before = listing(dir);
        let r = verify_store(dir).unwrap();
        assert_eq!(listing(dir), before, "the verification changed the store");
        r
    }

    #[test]
    fn a_segment_with_unused_preallocation_is_verified() {
        let d = TempDir::new().unwrap();
        segment(d.path(), 0, &four(1), Some(4096));
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Intact, "{r:?}");
        let s = &r.segments[0];
        assert_eq!(
            (s.physical_len, s.records_end, s.batch_end, s.examined_end),
            (4096, 512, 512, 4096)
        );
        assert!(s.tail_zero && s.finding.is_none());
        assert_eq!(r.snapshot, SnapshotCheck::Absent);
        // Readable says nothing about completeness; a declared boundary does,
        // and only up to itself.
        assert_eq!(r.reaches(&BTreeMap::from([(0, 512)])), Ok(()));
        assert_eq!(
            r.reaches(&BTreeMap::from([(0, 640)])),
            Err(Shortfall {
                segment: 0,
                declared: 640,
                found: 512
            })
        );
        assert_eq!(
            r.reaches(&BTreeMap::from([(1, 128)])),
            Err(Shortfall {
                segment: 1,
                declared: 128,
                found: 0
            })
        );
    }

    #[test]
    fn a_segment_read_to_its_last_byte_is_verified() {
        let d = TempDir::new().unwrap();
        segment(d.path(), 0, &four(1), None);
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Intact);
        assert_eq!(r.segments[0].stop, ScanStop::EndOfFile);
    }

    #[test]
    fn a_bad_checksum_with_records_after_it_is_rejected_with_its_place() {
        let d = TempDir::new().unwrap();
        let mut bytes = segment(d.path(), 0, &four(1), Some(4096));
        bytes[128 + 30] ^= 0xFF;
        std::fs::write(segment_path(d.path(), 0), &bytes).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Damaged, "{r:?}");
        assert_eq!(
            r.segments[0].finding,
            Some(Finding::DamageBeforeData {
                at: 128,
                stop: ScanStop::CrcMismatch { padded: 128 }
            })
        );
        assert_eq!(r.segments[0].records_end, 128);
    }

    #[test]
    fn an_unknown_kind_or_an_impossible_length_with_records_after_is_rejected() {
        // The kind byte is read before the checksum; the lengths before both.
        for (at, byte, stop) in [
            (128 + 20, 0x7F, ScanStop::UnknownKind { padded: 128 }),
            (128 + 15, 0xFF, ScanStop::ImplausibleLength),
        ] {
            let d = TempDir::new().unwrap();
            let mut bytes = segment(d.path(), 0, &four(1), Some(4096));
            bytes[at] = byte;
            std::fs::write(segment_path(d.path(), 0), &bytes).unwrap();
            let r = verify(d.path());
            assert_eq!(r.structure, Structure::Damaged, "{r:?}");
            assert_eq!(
                r.segments[0].finding,
                Some(Finding::DamageBeforeData { at: 128, stop })
            );
        }
    }

    #[test]
    fn the_last_record_with_a_bad_checksum_is_not_taken_for_a_harmless_tail() {
        let d = TempDir::new().unwrap();
        let mut bytes = segment(d.path(), 0, &four(1), Some(4096));
        bytes[3 * 128 + 30] ^= 0xFF;
        std::fs::write(segment_path(d.path(), 0), &bytes).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Indeterminate, "{r:?}");
        assert_eq!(
            r.segments[0].finding,
            Some(Finding::UnreadableLastRecord {
                at: 384,
                stop: ScanStop::CrcMismatch { padded: 128 }
            })
        );
    }

    #[test]
    fn a_record_cut_by_the_end_of_the_file_is_told_apart_from_damage() {
        // Cut inside the header, then inside the body: no preallocation, the
        // file simply ends.
        for (cut, stop) in [
            (10, ScanStop::IncompleteHeader),
            (60, ScanStop::IncompleteRecord),
        ] {
            let d = TempDir::new().unwrap();
            let recs = four(1);
            let mut bytes: Vec<u8> = recs[..3].concat();
            bytes.extend_from_slice(&recs[3][..cut]);
            std::fs::write(segment_path(d.path(), 0), &bytes).unwrap();
            let r = verify(d.path());
            assert_eq!(r.structure, Structure::Indeterminate, "{r:?}");
            assert_eq!(
                r.segments[0].finding,
                Some(Finding::IncompleteTail { at: 384, stop }),
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn a_batch_with_members_missing_ends_before_the_last_record() {
        let d = TempDir::new().unwrap();
        let begin = encode_record(b"", &3u32.to_le_bytes(), RecordKind::BatchBegin, 2);
        let recs = vec![
            rec(b"a", b"1", 1),
            begin,
            rec(b"m1", b"x", 3),
            rec(b"m2", b"y", 4),
        ];
        segment(d.path(), 0, &recs, Some(4096));
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Indeterminate, "{r:?}");
        let s = &r.segments[0];
        assert_eq!((s.records_end, s.batch_end), (512, 128));
        assert_eq!(
            s.finding,
            Some(Finding::IncompleteBatch {
                batch_start: 128,
                records_end: 512
            })
        );
        // The batch's members are not the store's: a boundary past its header
        // is not reached.
        assert_eq!(
            r.reaches(&BTreeMap::from([(0, 512)])),
            Err(Shortfall {
                segment: 0,
                declared: 512,
                found: 128
            })
        );
    }

    #[test]
    fn zeros_over_records_that_have_records_after_them_are_rejected() {
        let d = TempDir::new().unwrap();
        let mut bytes = segment(d.path(), 0, &four(1), Some(4096));
        bytes[128..256].fill(0);
        std::fs::write(segment_path(d.path(), 0), &bytes).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Damaged, "{r:?}");
        assert!(matches!(
            r.segments[0].finding,
            Some(Finding::DamageBeforeData { at: 128, .. })
        ));
    }

    #[test]
    fn zeros_over_the_last_records_without_a_snapshot_are_the_declared_limit() {
        let d = TempDir::new().unwrap();
        let mut bytes = segment(d.path(), 0, &four(1), Some(4096));
        bytes[256..512].fill(0);
        std::fs::write(segment_path(d.path(), 0), &bytes).unwrap();
        let r = verify(d.path());
        // Indistinguishable from preallocation: verified, and said to be
        // intact: only the boundary below sees the loss.
        assert_eq!(r.structure, Structure::Intact);
        assert_eq!(r.segments[0].records_end, 256);
        // The caller's own record of what was written sees the loss.
        assert_eq!(
            r.reaches(&BTreeMap::from([(0, 512)])),
            Err(Shortfall {
                segment: 0,
                declared: 512,
                found: 256
            })
        );
    }

    fn store_with_snapshot(dir: &Path) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let v = crate::VLog::open_with_max_segment(dir, 1024).await.unwrap();
            for i in 0..20u32 {
                v.set(
                    format!("key{i:03}").as_bytes(),
                    &[i as u8; 40],
                    crate::Durability::Kernel,
                )
                .await
                .unwrap();
            }
            v.write_snapshot().await.unwrap();
        });
    }

    #[test]
    fn a_snapshot_agreeing_with_its_records_leaves_the_store_intact() {
        let d = TempDir::new().unwrap();
        store_with_snapshot(d.path());
        let r = verify(d.path());
        assert!(r.segments.len() > 1, "the store must span segments");
        assert_eq!(r.structure, Structure::Intact, "{r:?}");
        assert!(matches!(r.snapshot, SnapshotCheck::Agrees { .. }));
    }

    #[test]
    fn damage_in_a_segment_the_snapshot_covers_is_not_hidden() {
        let d = TempDir::new().unwrap();
        store_with_snapshot(d.path());
        let p = segment_path(d.path(), 0);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[30] ^= 0xFF;
        std::fs::write(&p, &bytes).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Damaged, "{r:?}");
        assert!(matches!(
            r.segments[0].finding,
            Some(Finding::DamageBeforeData { at: 0, .. })
        ));
    }

    #[test]
    fn zeros_over_records_the_snapshot_points_at_are_rejected() {
        let d = TempDir::new().unwrap();
        store_with_snapshot(d.path());
        // The last segment's records zeroed: the scan sees preallocation, the
        // snapshot says records were there.
        let last = crate::segment::list_segments(d.path())
            .unwrap()
            .into_iter()
            .max()
            .unwrap();
        let p = segment_path(d.path(), last);
        let len = std::fs::metadata(&p).unwrap().len() as usize;
        std::fs::write(&p, vec![0u8; len]).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Damaged, "{r:?}");
        assert!(
            matches!(r.snapshot, SnapshotCheck::BeyondValid { segment, .. } if segment == last),
            "{:?}",
            r.snapshot
        );
    }

    #[test]
    fn zeros_over_the_end_of_a_sealed_segment_the_snapshot_points_into_are_rejected() {
        let d = TempDir::new().unwrap();
        store_with_snapshot(d.path());
        // Segment 0 is sealed, the snapshot's covered prefix is elsewhere:
        // only its entries can see the loss.
        let p = segment_path(d.path(), 0);
        let mut bytes = std::fs::read(&p).unwrap();
        let end = verify(d.path()).segments[0].records_end as usize;
        bytes[end - 256..end].fill(0);
        std::fs::write(&p, &bytes).unwrap();
        let r = verify(d.path());
        assert_eq!(
            r.segments[0].finding, None,
            "the scan alone sees preallocation"
        );
        assert_eq!(r.structure, Structure::Damaged, "{r:?}");
        assert!(
            matches!(r.snapshot, SnapshotCheck::BeyondValid { segment: 0, .. }),
            "{:?}",
            r.snapshot
        );
    }

    #[test]
    fn a_snapshot_covering_more_of_its_segment_than_was_read_is_rejected() {
        let d = TempDir::new().unwrap();
        segment(d.path(), 0, &four(1), Some(4096));
        // No entries: only the covered prefix says what should be there.
        crate::snapshot::write(d.path(), 0, 1024, 9, &[]).unwrap();
        let r = verify(d.path());
        assert_eq!(
            r.snapshot,
            SnapshotCheck::BeyondValid {
                segment: 0,
                offset: 1024
            }
        );
        assert_eq!(r.structure, Structure::Damaged);
    }

    #[test]
    fn a_snapshot_entry_inside_a_record_is_rejected() {
        let d = TempDir::new().unwrap();
        segment(d.path(), 0, &four(1), Some(4096));
        let inside = crate::index::IndexEntry {
            fingerprint: 0,
            segment_id: 0,
            _pad: 0,
            offset: 64,
            size: 128,
        };
        crate::snapshot::write(d.path(), 0, 512, 9, &[(b"k0".to_vec(), inside)]).unwrap();
        let r = verify(d.path());
        assert_eq!(
            r.snapshot,
            SnapshotCheck::NotARecord {
                segment: 0,
                offset: 64
            }
        );
        assert_eq!(r.structure, Structure::Damaged);
    }

    #[test]
    fn a_snapshot_entry_at_the_start_of_another_record_is_rejected() {
        for (key, size, what) in [
            (&b"k1"[..], 128, "another key"),
            (&b"k0"[..], 256, "another size"),
        ] {
            let d = TempDir::new().unwrap();
            segment(d.path(), 0, &four(1), Some(4096));
            let e = crate::index::IndexEntry {
                fingerprint: 0,
                segment_id: 0,
                _pad: 0,
                offset: 0,
                size,
            };
            crate::snapshot::write(d.path(), 0, 512, 9, &[(key.to_vec(), e)]).unwrap();
            let r = verify(d.path());
            assert_eq!(
                r.snapshot,
                SnapshotCheck::EntryMismatch {
                    segment: 0,
                    offset: 0
                },
                "{what}"
            );
            assert_eq!(r.structure, Structure::Damaged, "{what}");
        }
    }

    #[test]
    fn a_snapshot_agreeing_with_the_records_says_nothing_of_writes_after_it() {
        let d = TempDir::new().unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let v = crate::VLog::open(d.path()).await.unwrap();
            v.set(b"a", &[1; 40], crate::Durability::Kernel)
                .await
                .unwrap();
            v.write_snapshot().await.unwrap();
            v.set(b"b", &[2; 40], crate::Durability::Kernel)
                .await
                .unwrap();
        });
        let declared = BTreeMap::from([(0, verify(d.path()).segments[0].records_end)]);
        // `b`, written after the snapshot and confirmed, zeroed.
        let p = segment_path(d.path(), 0);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[128..256].fill(0);
        std::fs::write(&p, &bytes).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Intact, "{r:?}");
        assert!(
            matches!(r.snapshot, SnapshotCheck::Agrees { .. }),
            "{:?}",
            r.snapshot
        );
        assert_eq!(
            r.reaches(&declared),
            Err(Shortfall {
                segment: 0,
                declared: 256,
                found: 128
            })
        );
    }

    #[test]
    fn a_snapshot_resuming_inside_a_record_or_a_batch_is_rejected() {
        // Recovery resumes the scan at `hwm_offset`: it has to be where a
        // complete batch ends, however right the entries are.
        let begin = |n: u32, ts| encode_record(b"", &n.to_le_bytes(), RecordKind::BatchBegin, ts);
        let complete = vec![
            rec(b"a", b"1", 1),
            begin(2, 2),
            rec(b"m1", b"x", 3),
            rec(b"m2", b"y", 4),
            rec(b"b", b"2", 5),
        ];
        let torn = vec![
            rec(b"a", b"1", 1),
            begin(3, 2),
            rec(b"m1", b"x", 3),
            rec(b"m2", b"y", 4),
        ];
        let a = crate::index::IndexEntry {
            fingerprint: 0,
            segment_id: 0,
            _pad: 0,
            offset: 0,
            size: 128,
        };
        for (records, resume, want) in [
            (
                &complete,
                64,
                SnapshotCheck::BadResumePoint {
                    segment: 0,
                    offset: 64,
                },
            ),
            (
                &complete,
                384,
                SnapshotCheck::BadResumePoint {
                    segment: 0,
                    offset: 384,
                },
            ),
            (
                &torn,
                256,
                SnapshotCheck::BeyondValid {
                    segment: 0,
                    offset: 256,
                },
            ),
        ] {
            let d = TempDir::new().unwrap();
            segment(d.path(), 0, records, Some(4096));
            crate::snapshot::write(d.path(), 0, resume, 9, &[(b"a".to_vec(), a)]).unwrap();
            let r = verify(d.path());
            assert_eq!(r.snapshot, want, "resume at {resume}");
            assert_eq!(r.structure, Structure::Damaged, "resume at {resume}");
        }
        // Where a complete batch ends, and the start: accepted.
        for resume in [0, 128, 512, 640] {
            let d = TempDir::new().unwrap();
            segment(d.path(), 0, &complete, Some(4096));
            crate::snapshot::write(d.path(), 0, resume, 9, &[(b"a".to_vec(), a)]).unwrap();
            assert!(
                matches!(verify(d.path()).snapshot, SnapshotCheck::Agrees { .. }),
                "resume at {resume}"
            );
        }
    }

    #[test]
    fn a_snapshot_that_cannot_be_checked_or_read_fails_the_verification() {
        use super::{Access, arm, fired};
        for access in [Access::SnapshotExists, Access::SnapshotRead] {
            let d = TempDir::new().unwrap();
            store_with_snapshot(d.path());
            arm(access);
            let got = verify_store(d.path());
            assert!(fired(access), "{access:?} was never reached");
            assert!(
                got.is_err(),
                "{access:?}: an error became {:?}",
                got.map(|r| r.snapshot)
            );
        }
        // And a real one: a snapshot that cannot be read is not an absent
        // one. A directory in its place exists and fails the read, for every
        // user.
        let d = TempDir::new().unwrap();
        store_with_snapshot(d.path());
        let p = crate::snapshot::snapshot_path(d.path());
        std::fs::remove_file(&p).unwrap();
        std::fs::create_dir(&p).unwrap();
        let got = verify_store(d.path());
        assert!(got.is_err(), "{:?}", got.map(|r| r.snapshot));
    }

    #[test]
    fn an_undecodable_snapshot_is_indeterminate() {
        let d = TempDir::new().unwrap();
        store_with_snapshot(d.path());
        std::fs::write(crate::snapshot::snapshot_path(d.path()), b"not a snapshot").unwrap();
        let r = verify(d.path());
        assert_eq!(r.snapshot, SnapshotCheck::Unreadable);
        assert_eq!(r.structure, Structure::Indeterminate);
    }

    #[test]
    fn a_read_error_fails_the_whole_verification_and_changes_nothing() {
        let d = TempDir::new().unwrap();
        segment(d.path(), 0, &four(1), Some(4096));
        segment(d.path(), 1, &four(10), Some(4096));
        let (p0, p) = (segment_path(d.path(), 0), segment_path(d.path(), 1));
        let (before0, before) = (std::fs::read(&p0).unwrap(), std::fs::read(&p).unwrap());
        // Segment 1 swapped for a directory: listed, and its read fails for
        // every user.
        std::fs::remove_file(&p).unwrap();
        std::fs::create_dir(&p).unwrap();
        let err = verify_store(d.path());
        std::fs::remove_dir(&p).unwrap();
        std::fs::write(&p, &before).unwrap();
        assert!(err.is_err(), "no partial success: {err:?}");
        assert_eq!(std::fs::read(&p0).unwrap(), before0);
        assert_eq!(listing(d.path()).len(), 2);
    }
}

#[cfg(test)]
mod zeros_tests {
    use super::zeros_in;
    use skeg_platform::PlatformFile;

    const MB: u64 = 1 << 20;

    /// A sparse file of `len` with `writes` placed.
    fn sparse(dir: &std::path::Path, len: u64, writes: &[(u64, &[u8])]) -> PlatformFile {
        let path = dir.join("s");
        let pf = PlatformFile::create(&path).unwrap();
        pf.truncate_sync(len).unwrap();
        for (at, bytes) in writes {
            pf.write_at_sync(*at, bytes).unwrap();
        }
        pf
    }

    /// A hole reads as zeros by definition: a range of holes is all zeros
    /// with its data read, not its holes.
    #[test]
    fn a_hole_is_zeros_without_being_read() {
        let d = tempfile::TempDir::new().unwrap();
        let pf = sparse(d.path(), 64 * MB, &[(0, b"head")]);
        let before = pf.sync_read_count();
        assert!(zeros_in(&pf, 4096, 64 * MB, &mut Vec::new(), 1 << 20).unwrap());
        assert!(
            pf.sync_read_count() - before < 4,
            "read {} times for a hole",
            pf.sync_read_count() - before
        );
    }

    #[test]
    fn a_byte_past_a_hole_is_found_and_the_ends_still_hold() {
        let d = tempfile::TempDir::new().unwrap();
        let pf = sparse(d.path(), 64 * MB, &[(0, b"head"), (40 * MB, b"x")]);
        assert!(
            !zeros_in(&pf, 4096, 64 * MB, &mut Vec::new(), 1 << 20).unwrap(),
            "the byte after the hole"
        );
        assert!(zeros_in(&pf, 40 * MB + 1, 64 * MB, &mut Vec::new(), 1 << 20).unwrap());
        assert!(
            !zeros_in(&pf, 0, 4, &mut Vec::new(), 1 << 20).unwrap(),
            "data at the start"
        );
        assert!(
            zeros_in(&pf, 4, 4, &mut Vec::new(), 1 << 20).unwrap(),
            "an empty range"
        );
        let short = zeros_in(&pf, 60 * MB, 80 * MB, &mut Vec::new(), 1 << 20);
        assert!(
            short.is_err(),
            "a range past the end is not zeros: {short:?}"
        );
    }
}
