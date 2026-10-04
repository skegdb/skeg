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
            Finding::DamageBeforeData { .. } => Structure::Damaged,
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
    Agrees { entries: usize },
    /// An entry (or the covered prefix) points past what the scan read.
    BeyondValid { segment: u16, offset: u64 },
    UnknownSegment { segment: u16 },
    /// An entry inside what the scan read, at an offset where no record
    /// starts.
    NotARecord { segment: u16, offset: u64 },
    /// An entry at a record's start whose key or size is another's.
    EntryMismatch { segment: u16, offset: u64 },
    /// A covered prefix (`hwm_offset`) that recovery would resume from inside
    /// a record or between the members of a batch.
    BadResumePoint { segment: u16, offset: u64 },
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
    pub fn reaches(&self, declared: &std::collections::BTreeMap<u16, u64>) -> Result<(), Shortfall> {
        for (&segment, &end) in declared {
            let found = self.segments.iter().find(|s| s.id == segment).map_or(0, |s| s.batch_end);
            if found < end {
                return Err(Shortfall { segment, declared: end, found });
            }
        }
        Ok(())
    }
}

/// Whether `[from, to)` of the file holds only zero bytes.
/// Read through a buffer no wider than the range, and none for an empty one.
pub(crate) fn zeros(pf: &PlatformFile, from: u64, to: u64) -> io::Result<bool> {
    if from >= to {
        return Ok(true);
    }
    let mut at = from;
    let mut buf = vec![0u8; zero_check_bytes(from, to)];
    while at < to {
        let want = usize::try_from((to - at).min(buf.len() as u64)).expect("bounded by the buffer");
        let n = pf.pread_sync(at, &mut buf[..want])?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "segment shorter than its length"));
        }
        if buf[..n].iter().any(|&b| b != 0) {
            return Ok(false);
        }
        at += n as u64;
    }
    Ok(true)
}

/// The buffer [`zeros`] takes for `[from, to)`.
pub(crate) fn zero_check_bytes(from: u64, to: u64) -> usize {
    usize::try_from(to.saturating_sub(from).min(crate::segment::ZERO_CHECK as u64)).expect("bounded by the check")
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
            padded: u32::try_from(crate::record::padded_record_size(rec.key.len(), rec.value.len())).expect("a record fits a segment"),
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
        ScanStop::CrcMismatch { padded } | ScanStop::UnknownKind { padded } => Some(if after(padded as u64)? {
            Finding::UnreadableLastRecord { at: records_end, stop }
        } else {
            Finding::DamageBeforeData { at: records_end, stop }
        }),
        ScanStop::ImplausibleLength => Some(if after(HEADER_SIZE as u64)? {
            Finding::UnreadableLastRecord { at: records_end, stop }
        } else {
            Finding::DamageBeforeData { at: records_end, stop }
        }),
        ScanStop::IncompleteHeader | ScanStop::IncompleteRecord => Some(Finding::IncompleteTail { at: records_end, stop }),
        ScanStop::Caller | ScanStop::WindowRefused { .. } => unreachable!("the scan above never stops itself"),
    };
    let finding = finding.or((batch_end < records_end).then_some(Finding::IncompleteBatch { batch_start: batch_end, records_end }));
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
        return SnapshotCheck::BeyondValid { segment: snap.hwm, offset: snap.hwm_offset };
    }
    if hwm.resume_points.binary_search(&snap.hwm_offset).is_err() {
        return SnapshotCheck::BadResumePoint { segment: snap.hwm, offset: snap.hwm_offset };
    }
    for (key, e) in &snap.entries {
        let Some(s) = seg(e.segment_id) else {
            return SnapshotCheck::UnknownSegment { segment: e.segment_id };
        };
        let (at, end) = (u64::from(e.offset), u64::from(e.offset) + u64::from(e.size));
        if end > s.batch_end {
            return SnapshotCheck::BeyondValid { segment: e.segment_id, offset: at };
        }
        let Ok(i) = s.records.binary_search_by_key(&at, |r| r.offset) else {
            return SnapshotCheck::NotARecord { segment: e.segment_id, offset: at };
        };
        if s.records[i].key != *key || u64::from(s.records[i].padded) != u64::from(e.size) {
            return SnapshotCheck::EntryMismatch { segment: e.segment_id, offset: at };
        }
    }
    SnapshotCheck::Agrees { entries: snap.entries.len() }
}

/// Verify every segment of the store at `dir` and its snapshot, reading only.
/// The store must be quiescent: the caller hands over a copy, or a store no
/// process has open.
///
/// # Errors
///
/// Any I/O error fails the whole verification: there is no partial report.
pub fn verify_store(dir: &Path) -> io::Result<StoreReport> {
    let segments = list_segments(dir)?.into_iter().map(|id| verify_segment(dir, id)).collect::<io::Result<Vec<_>>>()?;
    let snapshot = check_snapshot(dir, &segments)?;
    let from_snapshot = match snapshot {
        SnapshotCheck::Absent | SnapshotCheck::Agrees { .. } => Structure::Intact,
        SnapshotCheck::Unreadable => Structure::Indeterminate,
        SnapshotCheck::BeyondValid { .. }
        | SnapshotCheck::UnknownSegment { .. }
        | SnapshotCheck::NotARecord { .. }
        | SnapshotCheck::EntryMismatch { .. }
        | SnapshotCheck::BadResumePoint { .. } => {
            Structure::Damaged
        }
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
    Ok(StoreReport { segments, snapshot, structure })
}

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
        (0..4).map(|i| rec(format!("k{i}").as_bytes(), &[i as u8 + 1; 40], ts0 + i)).collect()
    }

    /// Names, sizes and bytes of every file: a verification changes none.
    fn listing(dir: &Path) -> BTreeMap<String, Vec<u8>> {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap()))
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
        assert_eq!((s.physical_len, s.records_end, s.batch_end, s.examined_end), (4096, 512, 512, 4096));
        assert!(s.tail_zero && s.finding.is_none());
        assert_eq!(r.snapshot, SnapshotCheck::Absent);
        // Readable says nothing about completeness; a declared boundary does,
        // and only up to itself.
        assert_eq!(r.reaches(&BTreeMap::from([(0, 512)])), Ok(()));
        assert_eq!(r.reaches(&BTreeMap::from([(0, 640)])), Err(Shortfall { segment: 0, declared: 640, found: 512 }));
        assert_eq!(r.reaches(&BTreeMap::from([(1, 128)])), Err(Shortfall { segment: 1, declared: 128, found: 0 }));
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
        assert_eq!(r.segments[0].finding, Some(Finding::DamageBeforeData { at: 128, stop: ScanStop::CrcMismatch { padded: 128 } }));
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
            assert_eq!(r.segments[0].finding, Some(Finding::DamageBeforeData { at: 128, stop }));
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
        assert_eq!(r.segments[0].finding, Some(Finding::UnreadableLastRecord { at: 384, stop: ScanStop::CrcMismatch { padded: 128 } }));
    }

    #[test]
    fn a_record_cut_by_the_end_of_the_file_is_told_apart_from_damage() {
        // Cut inside the header, then inside the body: no preallocation, the
        // file simply ends.
        for (cut, stop) in [(10, ScanStop::IncompleteHeader), (60, ScanStop::IncompleteRecord)] {
            let d = TempDir::new().unwrap();
            let recs = four(1);
            let mut bytes: Vec<u8> = recs[..3].concat();
            bytes.extend_from_slice(&recs[3][..cut]);
            std::fs::write(segment_path(d.path(), 0), &bytes).unwrap();
            let r = verify(d.path());
            assert_eq!(r.structure, Structure::Indeterminate, "{r:?}");
            assert_eq!(r.segments[0].finding, Some(Finding::IncompleteTail { at: 384, stop }), "cut at {cut}");
        }
    }

    #[test]
    fn a_batch_with_members_missing_ends_before_the_last_record() {
        let d = TempDir::new().unwrap();
        let begin = encode_record(b"", &3u32.to_le_bytes(), RecordKind::BatchBegin, 2);
        let recs = vec![rec(b"a", b"1", 1), begin, rec(b"m1", b"x", 3), rec(b"m2", b"y", 4)];
        segment(d.path(), 0, &recs, Some(4096));
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Indeterminate, "{r:?}");
        let s = &r.segments[0];
        assert_eq!((s.records_end, s.batch_end), (512, 128));
        assert_eq!(s.finding, Some(Finding::IncompleteBatch { batch_start: 128, records_end: 512 }));
        // The batch's members are not the store's: a boundary past its header
        // is not reached.
        assert_eq!(r.reaches(&BTreeMap::from([(0, 512)])), Err(Shortfall { segment: 0, declared: 512, found: 128 }));
    }

    #[test]
    fn zeros_over_records_that_have_records_after_them_are_rejected() {
        let d = TempDir::new().unwrap();
        let mut bytes = segment(d.path(), 0, &four(1), Some(4096));
        bytes[128..256].fill(0);
        std::fs::write(segment_path(d.path(), 0), &bytes).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Damaged, "{r:?}");
        assert!(matches!(r.segments[0].finding, Some(Finding::DamageBeforeData { at: 128, .. })));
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
        assert_eq!(r.reaches(&BTreeMap::from([(0, 512)])), Err(Shortfall { segment: 0, declared: 512, found: 256 }));
    }

    fn store_with_snapshot(dir: &Path) {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let v = crate::VLog::open_with_max_segment(dir, 1024).await.unwrap();
            for i in 0..20u32 {
                v.set(format!("key{i:03}").as_bytes(), &[i as u8; 40], crate::Durability::Kernel).await.unwrap();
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
        assert!(matches!(r.segments[0].finding, Some(Finding::DamageBeforeData { at: 0, .. })));
    }

    #[test]
    fn zeros_over_records_the_snapshot_points_at_are_rejected() {
        let d = TempDir::new().unwrap();
        store_with_snapshot(d.path());
        // The last segment's records zeroed: the scan sees preallocation, the
        // snapshot says records were there.
        let last = crate::segment::list_segments(d.path()).unwrap().into_iter().max().unwrap();
        let p = segment_path(d.path(), last);
        let len = std::fs::metadata(&p).unwrap().len() as usize;
        std::fs::write(&p, vec![0u8; len]).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Damaged, "{r:?}");
        assert!(matches!(r.snapshot, SnapshotCheck::BeyondValid { segment, .. } if segment == last), "{:?}", r.snapshot);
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
        assert_eq!(r.segments[0].finding, None, "the scan alone sees preallocation");
        assert_eq!(r.structure, Structure::Damaged, "{r:?}");
        assert!(matches!(r.snapshot, SnapshotCheck::BeyondValid { segment: 0, .. }), "{:?}", r.snapshot);
    }

    #[test]
    fn a_snapshot_covering_more_of_its_segment_than_was_read_is_rejected() {
        let d = TempDir::new().unwrap();
        segment(d.path(), 0, &four(1), Some(4096));
        // No entries: only the covered prefix says what should be there.
        crate::snapshot::write(d.path(), 0, 1024, 9, &[]).unwrap();
        let r = verify(d.path());
        assert_eq!(r.snapshot, SnapshotCheck::BeyondValid { segment: 0, offset: 1024 });
        assert_eq!(r.structure, Structure::Damaged);
    }

    #[test]
    fn a_snapshot_entry_inside_a_record_is_rejected() {
        let d = TempDir::new().unwrap();
        segment(d.path(), 0, &four(1), Some(4096));
        let inside = crate::index::IndexEntry { fingerprint: 0, segment_id: 0, _pad: 0, offset: 64, size: 128 };
        crate::snapshot::write(d.path(), 0, 512, 9, &[(b"k0".to_vec(), inside)]).unwrap();
        let r = verify(d.path());
        assert_eq!(r.snapshot, SnapshotCheck::NotARecord { segment: 0, offset: 64 });
        assert_eq!(r.structure, Structure::Damaged);
    }

    #[test]
    fn a_snapshot_entry_at_the_start_of_another_record_is_rejected() {
        for (key, size, what) in [(&b"k1"[..], 128, "another key"), (&b"k0"[..], 256, "another size")] {
            let d = TempDir::new().unwrap();
            segment(d.path(), 0, &four(1), Some(4096));
            let e = crate::index::IndexEntry { fingerprint: 0, segment_id: 0, _pad: 0, offset: 0, size };
            crate::snapshot::write(d.path(), 0, 512, 9, &[(key.to_vec(), e)]).unwrap();
            let r = verify(d.path());
            assert_eq!(r.snapshot, SnapshotCheck::EntryMismatch { segment: 0, offset: 0 }, "{what}");
            assert_eq!(r.structure, Structure::Damaged, "{what}");
        }
    }

    #[test]
    fn a_snapshot_agreeing_with_the_records_says_nothing_of_writes_after_it() {
        let d = TempDir::new().unwrap();
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let v = crate::VLog::open(d.path()).await.unwrap();
            v.set(b"a", &[1; 40], crate::Durability::Kernel).await.unwrap();
            v.write_snapshot().await.unwrap();
            v.set(b"b", &[2; 40], crate::Durability::Kernel).await.unwrap();
        });
        let declared = BTreeMap::from([(0, verify(d.path()).segments[0].records_end)]);
        // `b`, written after the snapshot and confirmed, zeroed.
        let p = segment_path(d.path(), 0);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[128..256].fill(0);
        std::fs::write(&p, &bytes).unwrap();
        let r = verify(d.path());
        assert_eq!(r.structure, Structure::Intact, "{r:?}");
        assert!(matches!(r.snapshot, SnapshotCheck::Agrees { .. }), "{:?}", r.snapshot);
        assert_eq!(r.reaches(&declared), Err(Shortfall { segment: 0, declared: 256, found: 128 }));
    }

    #[test]
    fn a_snapshot_resuming_inside_a_record_or_a_batch_is_rejected() {
        // Recovery resumes the scan at `hwm_offset`: it has to be where a
        // complete batch ends, however right the entries are.
        let begin = |n: u32, ts| encode_record(b"", &n.to_le_bytes(), RecordKind::BatchBegin, ts);
        let complete = vec![rec(b"a", b"1", 1), begin(2, 2), rec(b"m1", b"x", 3), rec(b"m2", b"y", 4), rec(b"b", b"2", 5)];
        let torn = vec![rec(b"a", b"1", 1), begin(3, 2), rec(b"m1", b"x", 3), rec(b"m2", b"y", 4)];
        let a = crate::index::IndexEntry { fingerprint: 0, segment_id: 0, _pad: 0, offset: 0, size: 128 };
        for (records, resume, want) in [
            (&complete, 64, SnapshotCheck::BadResumePoint { segment: 0, offset: 64 }),
            (&complete, 384, SnapshotCheck::BadResumePoint { segment: 0, offset: 384 }),
            (&torn, 256, SnapshotCheck::BeyondValid { segment: 0, offset: 256 }),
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
            assert!(matches!(verify(d.path()).snapshot, SnapshotCheck::Agrees { .. }), "resume at {resume}");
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
            assert!(got.is_err(), "{access:?}: an error became {:?}", got.map(|r| r.snapshot));
        }
        // And a real one: a snapshot that cannot be opened is not an absent one.
        use std::os::unix::fs::PermissionsExt;
        let d = TempDir::new().unwrap();
        store_with_snapshot(d.path());
        let p = crate::snapshot::snapshot_path(d.path());
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o000)).unwrap();
        let got = verify_store(d.path());
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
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
        use std::os::unix::fs::PermissionsExt;
        let d = TempDir::new().unwrap();
        segment(d.path(), 0, &four(1), Some(4096));
        segment(d.path(), 1, &four(10), Some(4096));
        let p = segment_path(d.path(), 1);
        let before = std::fs::read(&p).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o000)).unwrap();
        let err = verify_store(d.path());
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(err.is_err(), "no partial success: {err:?}");
        assert_eq!(std::fs::read(&p).unwrap(), before);
        assert_eq!(listing(d.path()).len(), 2);
    }
}
