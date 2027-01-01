// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The delta WAL: the record framing, the two on-disk formats and the
//! payload reference they carry.
//!
//! Extracted from `vamana.rs` unchanged. It owns its own format versions,
//! which is why it went first: a mistake here is visible immediately.

use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use crc32c::crc32c;

use super::VectorVersion;

/// Append-only WAL of delta inserts/deletes (replayed on open).
pub(super) const DELTA_LOG_FILE: &str = "delta.log";
/// The file that is about to replace it.
pub(super) const COMPACT_LOG_FILE: &str = "delta.log.compact";
/// V2 vector WAL header.
const DELTA_WAL_V2_MAGIC: &[u8] = b"SKWL\x02";
/// V3 vector WAL header: every record carries the row's
/// [`VectorVersion`], and an insert carries a [`PayloadRef`].
pub(super) const DELTA_WAL_V3_MAGIC: &[u8] = b"SKWL\x03";

/// What an insert record says about the row's payload blob.
///
/// RESERVED by this commit and always written as `Unchanged`. The vector /
/// payload transaction is the next piece of work and it needs a commit point
/// that names the blob; putting the field in the record now means that change
/// does not have to bump the format again, and a decoder that already accepts
/// all three tags is what turns it into a pure behaviour change.
///
/// A delete carries no reference: the row is gone, and so is anything hanging
/// off it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PayloadRef {
    /// The record says nothing about the payload: whatever the row had, it
    /// keeps. Every record this version writes.
    #[default]
    Unchanged,
    /// The row has no payload any more.
    Cleared,
    /// The row's payload is the blob at this sequence.
    Blob(u64),
}

impl PayloadRef {
    const TAG_UNCHANGED: u8 = 0;
    const TAG_CLEARED: u8 = 1;
    const TAG_BLOB: u8 = 2;

    /// Encoded length: the tag, plus a sequence for a blob.
    const fn encoded_len(self) -> usize {
        match self {
            Self::Unchanged | Self::Cleared => 1,
            Self::Blob(_) => 1 + 8,
        }
    }

    fn encode(self, out: &mut Vec<u8>) {
        match self {
            Self::Unchanged => out.push(Self::TAG_UNCHANGED),
            Self::Cleared => out.push(Self::TAG_CLEARED),
            Self::Blob(seq) => {
                out.push(Self::TAG_BLOB);
                out.extend_from_slice(&seq.to_le_bytes());
            }
        }
    }

    /// Decode from the head of `bytes`, returning the reference and how many
    /// bytes it took.
    ///
    /// `Ok(None)` means TRUNCATED - the record is short, which a crash during
    /// the final append produces and the caller treats as "no complete record
    /// here". `Err` means CORRUPT - a tag naming nothing, which a short record
    /// cannot produce and a guess would silently mis-decode.
    fn decode(bytes: &[u8]) -> io::Result<Option<(Self, usize)>> {
        let Some(&tag) = bytes.first() else {
            return Ok(None);
        };
        match tag {
            Self::TAG_UNCHANGED => Ok(Some((Self::Unchanged, 1))),
            Self::TAG_CLEARED => Ok(Some((Self::Cleared, 1))),
            Self::TAG_BLOB => match bytes.get(1..9) {
                Some(w) => Ok(Some((
                    Self::Blob(u64::from_le_bytes(
                        w.try_into().expect("8-byte window by construction"),
                    )),
                    9,
                ))),
                None => Ok(None),
            },
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown vector WAL payload reference {other}"),
            )),
        }
    }
}

/// V1 is headerless. V2 has per-record CRC32C. V3 adds the row version and the
/// payload reference to every record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DeltaWalFormat {
    LegacyV1,
    FramedV2,
    V3Versioned,
}

#[derive(Debug)]
pub(super) enum DeltaWalOp {
    Insert {
        id: u64,
        version: VectorVersion,
        payload_ref: PayloadRef,
        vector: crate::source::SharedRow,
    },
    Delete {
        id: u64,
        version: VectorVersion,
    },
}

/// Whether the delta log in `dir` records row versions, read from its
/// header alone: what an open of the index would find, without opening it.
/// An absent log, which an open starts as a headerless one, does not.
pub fn delta_log_records_versions(dir: &Path) -> io::Result<bool> {
    use std::io::Read;
    let file = match std::fs::File::open(dir.join(DELTA_LOG_FILE)) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let mut head = Vec::with_capacity(DELTA_WAL_V3_MAGIC.len());
    file.take(DELTA_WAL_V3_MAGIC.len() as u64)
        .read_to_end(&mut head)?;
    Ok(head == DELTA_WAL_V3_MAGIC)
}

impl DeltaWalFormat {
    fn detect(bytes: &[u8]) -> io::Result<(Self, &[u8])> {
        if bytes.starts_with(DELTA_WAL_V3_MAGIC) {
            return Ok((Self::V3Versioned, &bytes[DELTA_WAL_V3_MAGIC.len()..]));
        }
        if bytes.starts_with(DELTA_WAL_V2_MAGIC) {
            return Ok((Self::FramedV2, &bytes[DELTA_WAL_V2_MAGIC.len()..]));
        }
        // Never parse a malformed V2/V3 header as V1.
        if bytes.starts_with(b"SKWL") || bytes.first().is_some_and(|b| *b > 1) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid vector delta WAL header",
            ));
        }
        Ok((Self::LegacyV1, bytes))
    }

    /// The header this format writes at the head of a fresh file.
    fn magic(self) -> &'static [u8] {
        match self {
            Self::LegacyV1 => b"",
            Self::FramedV2 => DELTA_WAL_V2_MAGIC,
            Self::V3Versioned => DELTA_WAL_V3_MAGIC,
        }
    }

    /// Bytes before the operation-specific part: the opcode and the id, plus
    /// the version in V3.
    const fn record_head(self) -> usize {
        match self {
            Self::LegacyV1 | Self::FramedV2 => 1 + 8,
            Self::V3Versioned => 1 + 8 + 8,
        }
    }

    /// Trailing per-record checksum, absent in the headerless V1.
    const fn checksum_len(self) -> usize {
        match self {
            Self::LegacyV1 => 0,
            Self::FramedV2 | Self::V3Versioned => 4,
        }
    }
}

/// Length of the record body starting at `tail`, or `None` when `tail` is too
/// short to tell - a torn final append, which the caller stops at.
///
/// Only V3 needs to look past the opcode: an insert's payload reference is
/// variable-length, so the length of the record is not a function of `dim`
/// alone any more.
fn wal_record_body_len(
    format: DeltaWalFormat,
    op: u8,
    dim: usize,
    tail: &[u8],
) -> io::Result<Option<usize>> {
    let too_large = || io::Error::new(io::ErrorKind::InvalidData, "vector WAL record too large");
    let head = format.record_head();
    match op {
        0 => {
            let vector_bytes = dim.checked_mul(4).ok_or_else(too_large)?;
            let ref_len = if format == DeltaWalFormat::V3Versioned {
                match PayloadRef::decode(tail.get(head..).unwrap_or(&[]))? {
                    Some((_, n)) => n,
                    None => return Ok(None),
                }
            } else {
                0
            };
            Ok(Some(
                head.checked_add(ref_len)
                    .and_then(|n| n.checked_add(vector_bytes))
                    .ok_or_else(too_large)?,
            ))
        }
        1 => Ok(Some(head)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown vector WAL operation {op}"),
        )),
    }
}

fn decode_wal_op(format: DeltaWalFormat, body: &[u8]) -> DeltaWalOp {
    let id = u64::from_le_bytes(body[1..9].try_into().expect("record body length checked"));
    let head = format.record_head();
    // V1 and V2 rows predate versioning: they come back as legacy, which loses
    // against every allocated version and ties with itself.
    let version = if format == DeltaWalFormat::V3Versioned {
        VectorVersion::new(u64::from_le_bytes(
            body[9..17].try_into().expect("record body length checked"),
        ))
    } else {
        VectorVersion::LEGACY
    };
    match body[0] {
        0 => {
            let (payload_ref, ref_len) = if format == DeltaWalFormat::V3Versioned {
                PayloadRef::decode(&body[head..])
                    .expect("payload reference validated before decoding")
                    .expect("record body length checked")
            } else {
                (PayloadRef::Unchanged, 0)
            };
            DeltaWalOp::Insert {
                id,
                version,
                payload_ref,
                vector: Arc::new(
                    body[head + ref_len..]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                ),
            }
        }
        1 => DeltaWalOp::Delete { id, version },
        _ => unreachable!("operation byte validated before decoding"),
    }
}

/// The records of `payload`, and how many of its bytes they take.
///
/// Only a final record cut short ends the decode early: one too short to
/// size, or shorter than its size, or, in a checksummed format, one whose
/// bytes from some point on, its whole checksum included, are zero to the end
/// of the log (a power cut that kept the length and lost the last page).
/// Those bytes are what an interrupted append leaves, and they are not
/// counted. Anything else that does not decode - an opcode or a payload tag
/// naming nothing, a checksum that does not match - is an error, wherever it
/// is.
pub(super) fn decode_wal_payload(
    format: DeltaWalFormat,
    payload: &[u8],
    dim: usize,
) -> io::Result<(Vec<DeltaWalOp>, usize)> {
    let mut ops = Vec::new();
    let mut pos = 0;
    while pos < payload.len() {
        let op = payload[pos];
        let Some(body_len) = wal_record_body_len(format, op, dim, &payload[pos..])? else {
            break; // torn final append: not enough bytes to even size the record
        };
        let record_len = body_len.checked_add(format.checksum_len()).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "vector WAL record too large")
        })?;
        if payload.len() - pos < record_len {
            break; // crash during the final append: no complete record to apply
        }
        let body = &payload[pos..pos + body_len];
        if format.checksum_len() != 0 {
            let stored = u32::from_le_bytes(
                payload[pos + body_len..pos + record_len]
                    .try_into()
                    .expect("checksum window length checked"),
            );
            let actual = crc32c(body);
            if stored != actual {
                // A power cut can keep the log's length and lose its last page:
                // the final append reads as zeros from some byte on. That is a
                // torn append, cut like a short one, only when the zeros run
                // from inside this record, over its whole checksum, to the end
                // of the log. Anything else that does not match - a flipped
                // byte, zeros followed by more records - stays an error.
                if payload[pos + body_len..].iter().all(|&b| b == 0) {
                    break;
                }
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("vector WAL checksum mismatch at byte {pos}"),
                ));
            }
        }
        ops.push(decode_wal_op(format, body));
        pos += record_len;
    }
    Ok((ops, pos))
}

/// A whole log: its format, its records, and the offset in `bytes`, header
/// included, where its complete records end. Bytes past that offset are an
/// incomplete final record.
pub(super) fn decode_wal(
    bytes: &[u8],
    dim: usize,
) -> io::Result<(DeltaWalFormat, Vec<DeltaWalOp>, usize)> {
    let (format, payload) = DeltaWalFormat::detect(bytes)?;
    let (ops, used) = decode_wal_payload(format, payload, dim)?;
    Ok((format, ops, format.magic().len() + used))
}

/// Encode `op` in `format`.
///
/// A store still on V1 or V2 keeps being appended to in its own format, so a
/// version written into one is DROPPED until the store is promoted. That is
/// deliberate: promotion happens where the whole file is rewritten - a fold or
/// a WAL compaction - and never at open, which is only asked to read.
fn encode_wal_body(format: DeltaWalFormat, op: &DeltaWalOp) -> Vec<u8> {
    let versioned = format == DeltaWalFormat::V3Versioned;
    match op {
        DeltaWalOp::Insert {
            id,
            version,
            payload_ref,
            vector,
        } => {
            let ref_len = if versioned {
                payload_ref.encoded_len()
            } else {
                0
            };
            let mut body = Vec::with_capacity(
                format.record_head() + ref_len + vector.len() * 4 + format.checksum_len(),
            );
            body.push(0);
            body.extend_from_slice(&id.to_le_bytes());
            if versioned {
                body.extend_from_slice(&version.get().to_le_bytes());
                payload_ref.encode(&mut body);
            }
            for &x in vector.iter() {
                body.extend_from_slice(&x.to_le_bytes());
            }
            body
        }
        DeltaWalOp::Delete { id, version } => {
            let mut body = Vec::with_capacity(format.record_head() + format.checksum_len());
            body.push(1);
            body.extend_from_slice(&id.to_le_bytes());
            if versioned {
                body.extend_from_slice(&version.get().to_le_bytes());
            }
            body
        }
    }
}

/// The most bytes `encode_wal_record` allocates for an insert of `dim`
/// floats, in any format a log is written in; `None` on overflow.
#[must_use]
pub fn insert_record_bytes(dim: usize) -> Option<usize> {
    let fmt = DeltaWalFormat::V3Versioned;
    dim.checked_mul(4)?
        .checked_add(fmt.record_head() + PayloadRef::Blob(0).encoded_len() + fmt.checksum_len())
}

pub(super) fn encode_wal_record(format: DeltaWalFormat, op: &DeltaWalOp) -> Vec<u8> {
    let mut record = encode_wal_body(format, op);
    if format.checksum_len() != 0 {
        record.extend_from_slice(&crc32c(&record).to_le_bytes());
    }
    record
}

/// The buffer a whole WAL is written through.
pub(super) const WAL_WRITE_BUFFER: usize = 256 << 10;

/// Bytes of a new WAL written between two syncs. What is not on disk yet is
/// memory the system cannot take back, and a WAL can be most of the memory a
/// container has.
const WAL_SYNC_BLOCK: usize = 8 << 20;

/// Write a whole WAL from scratch. This is the ONE place a fresh file is
/// created, so it is also where the format a store writes in is decided:
/// everything written from now on is V3. Not all of it is synced: each caller
/// makes the file and its name durable at the point its own protocol needs.
pub(super) fn write_framed_wal(path: &Path, ops: &[DeltaWalOp]) -> io::Result<()> {
    const FORMAT: DeltaWalFormat = DeltaWalFormat::V3Versioned;
    let mut file = BufWriter::with_capacity(WAL_WRITE_BUFFER, super::fsx::create(path)?);
    file.write_all(FORMAT.magic())?;
    let mut unsynced = 0;
    for op in ops {
        let record = encode_wal_record(FORMAT, op);
        file.write_all(&record)?;
        unsynced += record.len();
        if unsynced >= WAL_SYNC_BLOCK {
            file.flush()?;
            file.get_ref().sync_all()?;
            unsynced = 0;
        }
    }
    file.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    // The fixtures these tests were written against live in the parent's
    // test module, shared with the other groups still to be extracted.
    use crate::vamana::tests::*;
    use crate::vamana::{DiskVamanaIndex, VamanaConfig, VamanaIndex};

    #[test]
    fn an_insert_record_is_allocated_once_within_its_bound() {
        let refs = [
            PayloadRef::Unchanged,
            PayloadRef::Cleared,
            PayloadRef::Blob(9),
        ];
        for format in [
            DeltaWalFormat::LegacyV1,
            DeltaWalFormat::FramedV2,
            DeltaWalFormat::V3Versioned,
        ] {
            for dim in [1, 3, 128, 1536] {
                for payload_ref in refs {
                    let op = DeltaWalOp::Insert {
                        id: 7,
                        version: VectorVersion::new(3),
                        payload_ref,
                        vector: Arc::new(vec![0.5; dim].into()),
                    };
                    let rec = encode_wal_record(format, &op);
                    assert_eq!(
                        rec.capacity(),
                        rec.len(),
                        "{format:?} dim {dim} {payload_ref:?}"
                    );
                    assert!(
                        rec.capacity() <= insert_record_bytes(dim).unwrap(),
                        "{format:?} dim {dim}"
                    );
                }
            }
        }
        assert_eq!(insert_record_bytes(usize::MAX / 2), None);
    }

    /// The header alone answers what the open answers, in every shape a
    /// log can be found in.
    #[test]
    fn the_header_says_what_the_open_says() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
        idx.insert(7, &[1.0; 4]).unwrap();
        drop(idx);
        let log = tmp.path().join(DELTA_LOG_FILE);
        let v3 = std::fs::read(&log).unwrap();
        let shapes: [(&str, Option<&[u8]>); 5] = [
            ("V3", Some(&v3)),
            ("V2", Some(DELTA_WAL_V2_MAGIC)),
            ("empty", Some(b"")),
            ("absent", None),
            ("V3 header only", Some(DELTA_WAL_V3_MAGIC)),
        ];
        for (shape, bytes) in shapes {
            match bytes {
                Some(b) => std::fs::write(&log, b).unwrap(),
                None => {
                    let _ = std::fs::remove_file(&log);
                }
            }
            let header = delta_log_records_versions(tmp.path()).unwrap();
            let opened = DiskVamanaIndex::open(tmp.path())
                .unwrap()
                .records_versions();
            assert_eq!(header, opened, "{shape}");
            assert_eq!(header, shape.starts_with("V3"), "{shape}");
        }
    }

    #[test]
    fn shutdown_wal_sync_is_fallible_and_typed() {
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
        idx.insert(7, &[1.0; 4]).unwrap();

        crate::failpoint::arm(crate::failpoint::WriteFailpoint::DeltaWalSync);
        let err = idx.sync_wal().unwrap_err();
        crate::failpoint::disarm_all();
        assert!(crate::failpoint::fired(
            crate::failpoint::WriteFailpoint::DeltaWalSync
        ));
        assert!(err.to_string().contains("delta WAL sync"));
        idx.sync_wal().expect("disarmed barrier succeeds");
    }

    const FORMATS: [DeltaWalFormat; 3] = [
        DeltaWalFormat::LegacyV1,
        DeltaWalFormat::FramedV2,
        DeltaWalFormat::V3Versioned,
    ];

    fn insert_op(id: u64, x: f32) -> DeltaWalOp {
        DeltaWalOp::Insert {
            id,
            version: VectorVersion::new(id),
            payload_ref: PayloadRef::Blob(id),
            vector: Arc::new(vec![x; 4].into()),
        }
    }

    /// An empty dim-4 index whose delta log is `bytes`.
    fn index_with_wal(bytes: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
        let tmp = tempfile::TempDir::new().unwrap();
        drop(DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap());
        let log = tmp.path().join(DELTA_LOG_FILE);
        std::fs::write(&log, bytes).unwrap();
        (tmp, log)
    }

    fn open_read_only(dir: &Path) -> io::Result<DiskVamanaIndex> {
        let tier = crate::vamana::read_tier(dir)?;
        DiskVamanaIndex::open_with_tier_full_read_only(dir, tier, false, false)
    }

    /// Recovery, then a write, then a second recovery, with the last record
    /// cut at every length short of whole: the opcode alone, the id, the
    /// version, the payload reference, the vector, the checksum. The first
    /// open must drop the incomplete record before it appends, or the second
    /// reads the new record as the rest of the old one.
    #[test]
    fn a_torn_tail_is_cut_before_the_next_append_in_every_format() {
        use crate::failpoint::{WriteFailpoint, take_passed};
        for format in FORMATS {
            for last in [
                insert_op(2, 2.0),
                DeltaWalOp::Delete {
                    id: 1,
                    version: VectorVersion::new(5),
                },
            ] {
                let mut head = format.magic().to_vec();
                head.extend_from_slice(&encode_wal_record(format, &insert_op(1, 1.0)));
                let torn = encode_wal_record(format, &last);
                for keep in 1..torn.len() {
                    let what = format!("{format:?} {last:?} keep {keep}/{}", torn.len());
                    let mut bytes = head.clone();
                    bytes.extend_from_slice(&torn[..keep]);
                    let (tmp, log) = index_with_wal(&bytes);
                    let _ = take_passed(WriteFailpoint::DeltaWalRepairSync);
                    let mut idx = DiskVamanaIndex::open(tmp.path()).expect(&what);
                    assert!(
                        take_passed(WriteFailpoint::DeltaWalRepairSync),
                        "{what}: the cut is synced at open"
                    );
                    idx.insert(3, &[3.0; 4]).expect(&what);
                    drop(idx);
                    let idx = DiskVamanaIndex::open(tmp.path())
                        .unwrap_or_else(|e| panic!("{what}: second recovery: {e}"));
                    assert!(idx.get(1).unwrap().is_some(), "{what}: the complete record");
                    assert!(idx.get(2).unwrap().is_none(), "{what}: the incomplete one");
                    assert_eq!(
                        idx.get(3).unwrap(),
                        Some(vec![3.0; 4]),
                        "{what}: the new one"
                    );
                    assert_eq!(idx.wal_records(), 2, "{what}");
                    let three = DeltaWalOp::Insert {
                        id: 3,
                        version: idx.version_of(3),
                        payload_ref: PayloadRef::Unchanged,
                        vector: Arc::new(vec![3.0; 4].into()),
                    };
                    let mut want = head.clone();
                    want.extend_from_slice(&encode_wal_record(format, &three));
                    assert_eq!(
                        std::fs::read(&log).unwrap(),
                        want,
                        "{what}: nothing of the cut record is left"
                    );
                }
            }
        }
    }

    /// A power cut can leave the log's length on disk and not its last
    /// page: the final record, from some byte on, and everything after it
    /// read as zeros. That is an append that did not land, cut like a short
    /// one, in every checksummed format, whether the zeros start at the
    /// record's first byte or inside it, and whatever zeros follow it.
    #[test]
    fn a_final_record_left_zero_by_a_power_cut_is_cut_like_a_short_one() {
        for format in FORMATS.into_iter().filter(|f| f.checksum_len() != 0) {
            let mut head = format.magic().to_vec();
            head.extend_from_slice(&encode_wal_record(format, &insert_op(1, 1.0)));
            let full = encode_wal_record(format, &insert_op(2, 2.0));
            for zero_from in [0, 1, full.len() / 2, full.len() - format.checksum_len()] {
                for trailing in [0, 1, 4096] {
                    let what = format!(
                        "{format:?} zeros from {zero_from}/{} then {trailing}",
                        full.len()
                    );
                    let mut bytes = head.clone();
                    bytes.extend_from_slice(&full[..zero_from]);
                    bytes.resize(head.len() + full.len() + trailing, 0);
                    let (tmp, log) = index_with_wal(&bytes);
                    let idx = open_read_only(tmp.path())
                        .unwrap_or_else(|e| panic!("{what}: read-only open: {e}"));
                    assert!(idx.get(1).unwrap().is_some(), "{what}: the complete record");
                    assert!(
                        idx.get(2).unwrap().is_none(),
                        "{what}: the record that did not land"
                    );
                    drop(idx);
                    let mut idx = DiskVamanaIndex::open(tmp.path())
                        .unwrap_or_else(|e| panic!("{what}: open: {e}"));
                    idx.insert(3, &[3.0; 4]).expect(&what);
                    drop(idx);
                    let idx = DiskVamanaIndex::open(tmp.path())
                        .unwrap_or_else(|e| panic!("{what}: second open: {e}"));
                    assert_eq!(
                        idx.get(3).unwrap(),
                        Some(vec![3.0; 4]),
                        "{what}: the new append"
                    );
                    assert!(idx.get(2).unwrap().is_none(), "{what}");
                    let mut want = head.clone();
                    want.extend_from_slice(&encode_wal_record(
                        format,
                        &DeltaWalOp::Insert {
                            id: 3,
                            version: idx.version_of(3),
                            payload_ref: PayloadRef::Unchanged,
                            vector: Arc::new(vec![3.0; 4].into()),
                        },
                    ));
                    assert_eq!(
                        std::fs::read(&log).unwrap(),
                        want,
                        "{what}: nothing of the zeros is left"
                    );
                }
            }
        }
    }

    /// What a power cut cannot leave stays an error, and the open leaves the
    /// log as it was: zeros or a flipped byte in a record followed by a good
    /// one, and a final record whose zeros stop short of its checksum.
    #[test]
    fn damage_before_the_tail_is_refused_even_where_it_reads_as_zeros() {
        for format in FORMATS.into_iter().filter(|f| f.checksum_len() != 0) {
            let one = encode_wal_record(format, &insert_op(1, 1.0));
            let two = encode_wal_record(format, &insert_op(2, 2.0));
            let three = encode_wal_record(format, &insert_op(3, 3.0));
            let log = |mid: &[u8], last: &[u8]| {
                let mut b = format.magic().to_vec();
                b.extend_from_slice(&one);
                b.extend_from_slice(mid);
                b.extend_from_slice(last);
                b
            };
            let mut flipped = two.clone();
            flipped[format.record_head() + 2] ^= 0x40;
            let mut body_zero = two.clone();
            let body_len = two.len() - format.checksum_len();
            body_zero[..body_len].fill(0);
            let cases = [
                (
                    "a zeroed record before a good one",
                    log(&vec![0; two.len()], &three),
                ),
                ("a flipped byte before a good one", log(&flipped, &three)),
                (
                    "a final record zero but for its checksum",
                    log(&body_zero, &[]),
                ),
            ];
            for (what, bytes) in cases {
                let what = format!("{format:?} {what}");
                let (tmp, log) = index_with_wal(&bytes);
                assert!(
                    open_read_only(tmp.path()).is_err(),
                    "{what}: read-only open accepted it"
                );
                assert!(
                    DiskVamanaIndex::open(tmp.path()).is_err(),
                    "{what}: open accepted it"
                );
                assert_eq!(
                    std::fs::read(&log).unwrap(),
                    bytes,
                    "{what}: the log was changed"
                );
            }
        }
    }

    /// A header alone, and an empty file: nothing to cut, the append lands
    /// right after it.
    #[test]
    fn an_empty_log_takes_its_first_append_whole() {
        for format in FORMATS {
            let (tmp, _) = index_with_wal(format.magic());
            let mut idx = DiskVamanaIndex::open(tmp.path()).unwrap();
            idx.insert(3, &[3.0; 4]).unwrap();
            drop(idx);
            let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert_eq!(idx.get(3).unwrap(), Some(vec![3.0; 4]), "{format:?}");
        }
    }

    /// What is not a short final record is an error at open, writable or
    /// not, and the open leaves every byte where it was: a wrong checksum, an
    /// opcode or a payload tag that names nothing, a header cut or mangled.
    ///
    /// A V1 log has no checksum: a flipped byte inside its records is not
    /// detectable, and nothing here claims it is.
    #[test]
    fn a_corrupt_log_is_refused_and_left_as_it_was() {
        let mut cases: Vec<(String, Vec<u8>)> = Vec::new();
        for format in FORMATS {
            let mut good = format.magic().to_vec();
            good.extend_from_slice(&encode_wal_record(format, &insert_op(1, 1.0)));
            let mut last = encode_wal_record(format, &insert_op(2, 2.0));
            let mut opcode = good.clone();
            opcode.push(7);
            cases.push((format!("{format:?} unknown opcode at the tail"), opcode));
            if format.checksum_len() != 0 {
                *last.last_mut().unwrap() ^= 1;
                let mut crc = good.clone();
                crc.extend_from_slice(&last);
                cases.push((format!("{format:?} checksum of the last record"), crc));
            }
            if format == DeltaWalFormat::V3Versioned {
                let mut tag = good.clone();
                let mut rec = encode_wal_record(format, &insert_op(2, 2.0));
                rec[format.record_head()] = 9;
                tag.extend_from_slice(&rec);
                cases.push((format!("{format:?} unknown payload tag"), tag));
            }
        }
        for cut in [b"S".as_slice(), b"SKW", b"SKWL", b"SKWL\x07"] {
            cases.push((format!("header {cut:?}"), cut.to_vec()));
        }
        for (what, bytes) in cases {
            let (tmp, log) = index_with_wal(&bytes);
            for read_only in [false, true] {
                let r = if read_only {
                    open_read_only(tmp.path())
                } else {
                    DiskVamanaIndex::open(tmp.path())
                };
                let Err(e) = r else {
                    panic!("{what}, read_only {read_only}: opened")
                };
                assert_eq!(e.kind(), io::ErrorKind::InvalidData, "{what}: {e}");
                assert_eq!(
                    std::fs::read(&log).unwrap(),
                    bytes,
                    "{what}, read_only {read_only}: bytes changed"
                );
            }
        }
    }

    /// A read-only open of a log with a torn tail reads its complete records
    /// and writes nothing.
    #[test]
    fn a_read_only_open_reads_past_a_torn_tail_and_writes_nothing() {
        for format in FORMATS {
            let mut bytes = format.magic().to_vec();
            bytes.extend_from_slice(&encode_wal_record(format, &insert_op(1, 1.0)));
            let torn = encode_wal_record(format, &insert_op(2, 2.0));
            bytes.extend_from_slice(&torn[..torn.len() - 1]);
            let (tmp, log) = index_with_wal(&bytes);
            let idx = open_read_only(tmp.path()).unwrap();
            assert!(
                idx.get(1).unwrap().is_some() && idx.get(2).unwrap().is_none(),
                "{format:?}"
            );
            drop(idx);
            assert_eq!(std::fs::read(&log).unwrap(), bytes, "{format:?}");
        }
    }

    /// The cut at open goes through before anything is appended: when it
    /// fails, the open fails and the file is as it was.
    #[test]
    fn an_open_whose_cut_fails_refuses_and_appends_nothing() {
        use crate::failpoint::{WriteFailpoint, arm, disarm_all, fired};
        let mut bytes = DELTA_WAL_V3_MAGIC.to_vec();
        bytes.extend_from_slice(&encode_wal_record(
            DeltaWalFormat::V3Versioned,
            &insert_op(1, 1.0),
        ));
        bytes.push(0);
        let (tmp, log) = index_with_wal(&bytes);
        arm(WriteFailpoint::DeltaWalRepair);
        let r = DiskVamanaIndex::open(tmp.path());
        disarm_all();
        assert!(fired(WriteFailpoint::DeltaWalRepair));
        assert!(r.is_err());
        assert_eq!(std::fs::read(&log).unwrap(), bytes);
    }

    /// An append that fails after part of its record reached the file is
    /// rolled back to where it began, on the insert and the delete path:
    /// the next append is the next record, and a reopen sees no trace.
    #[test]
    fn a_failed_append_is_rolled_back_before_the_next_one() {
        use crate::failpoint::{WriteFailpoint, arm, disarm_all, fired, take_passed};
        for delete in [false, true] {
            let tmp = tempfile::TempDir::new().unwrap();
            let log = tmp.path().join(DELTA_LOG_FILE);
            let mut idx = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
            idx.insert(1, &[1.0; 4]).unwrap();
            let before = std::fs::read(&log).unwrap();
            arm(WriteFailpoint::DeltaWalAppendTorn);
            let _ = take_passed(WriteFailpoint::DeltaWalRollbackSync);
            let r = if delete {
                idx.delete(1).map(drop)
            } else {
                idx.insert(2, &[2.0; 4])
            };
            disarm_all();
            assert!(
                fired(WriteFailpoint::DeltaWalAppendTorn) && r.is_err(),
                "delete {delete}"
            );
            assert!(
                take_passed(WriteFailpoint::DeltaWalRollbackSync),
                "delete {delete}: the rollback is synced"
            );
            assert_eq!(
                std::fs::read(&log).unwrap(),
                before,
                "delete {delete}: rolled back"
            );
            assert!(
                idx.get(1).unwrap().is_some(),
                "delete {delete}: the failed write is not applied"
            );
            idx.insert(3, &[3.0; 4]).unwrap();
            drop(idx);
            let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert!(
                idx.get(1).unwrap().is_some() && idx.get(2).unwrap().is_none(),
                "delete {delete}"
            );
            assert_eq!(idx.get(3).unwrap(), Some(vec![3.0; 4]), "delete {delete}");
        }
    }

    /// When the rollback itself fails, the index refuses every later append,
    /// insert and delete alike, with an error that says so; a reopen cuts the
    /// incomplete record and writes again.
    #[test]
    fn an_append_whose_rollback_fails_refuses_every_later_append() {
        use crate::failpoint::{WriteFailpoint, arm, disarm_all, fired};
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
        idx.insert(1, &[1.0; 4]).unwrap();
        arm(WriteFailpoint::DeltaWalAppendTorn);
        arm(WriteFailpoint::DeltaWalRollback);
        assert!(idx.insert(2, &[2.0; 4]).is_err());
        disarm_all();
        assert!(
            fired(WriteFailpoint::DeltaWalAppendTorn) && fired(WriteFailpoint::DeltaWalRollback)
        );
        let e = idx.insert(3, &[3.0; 4]).unwrap_err();
        assert!(e.to_string().contains("not rolled back"), "{e}");
        assert!(
            idx.delete(1)
                .unwrap_err()
                .to_string()
                .contains("not rolled back")
        );
        assert!(idx.get(1).unwrap().is_some() && idx.get(3).unwrap().is_none());
        drop(idx);
        let mut idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(idx.get(1).unwrap().is_some() && idx.get(2).unwrap().is_none());
        idx.insert(3, &[3.0; 4]).unwrap();
        drop(idx);
        assert_eq!(
            DiskVamanaIndex::open(tmp.path()).unwrap().get(3).unwrap(),
            Some(vec![3.0; 4])
        );
    }

    /// The cut at open went through and its sync failed: the open is
    /// refused, nothing is appended, and the next open finds the cut file.
    #[test]
    fn an_open_whose_cut_does_not_sync_refuses_and_appends_nothing() {
        use crate::failpoint::{WriteFailpoint, arm, disarm_all, fired};
        let mut head = DELTA_WAL_V3_MAGIC.to_vec();
        head.extend_from_slice(&encode_wal_record(
            DeltaWalFormat::V3Versioned,
            &insert_op(1, 1.0),
        ));
        let mut bytes = head.clone();
        bytes.push(0);
        let (tmp, log) = index_with_wal(&bytes);
        arm(WriteFailpoint::DeltaWalRepairSync);
        let r = DiskVamanaIndex::open(tmp.path());
        disarm_all();
        assert!(fired(WriteFailpoint::DeltaWalRepairSync));
        assert!(r.is_err(), "an open whose cut is not durable");
        assert_eq!(
            std::fs::read(&log).unwrap(),
            head,
            "cut, and nothing appended"
        );
        let mut idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(idx.get(1).unwrap().is_some());
        idx.insert(3, &[3.0; 4]).unwrap();
        drop(idx);
        assert_eq!(
            DiskVamanaIndex::open(tmp.path()).unwrap().get(3).unwrap(),
            Some(vec![3.0; 4])
        );
    }

    /// The rollback's cut went through and its sync failed: the same refusal
    /// as a failed cut, for inserts and deletes.
    #[test]
    fn a_rollback_that_does_not_sync_refuses_every_later_append() {
        use crate::failpoint::{WriteFailpoint, arm, disarm_all, fired};
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
        idx.insert(1, &[1.0; 4]).unwrap();
        arm(WriteFailpoint::DeltaWalAppendTorn);
        arm(WriteFailpoint::DeltaWalRollbackSync);
        assert!(idx.insert(2, &[2.0; 4]).is_err());
        disarm_all();
        assert!(fired(WriteFailpoint::DeltaWalRollbackSync));
        let e = idx.insert(3, &[3.0; 4]).unwrap_err();
        assert!(e.to_string().contains("not rolled back"), "{e}");
        assert!(
            idx.delete(1)
                .unwrap_err()
                .to_string()
                .contains("not rolled back")
        );
    }

    /// After a rollback failed, a WAL replacement that fails before its
    /// rename keeps appends refused; one that commits admits them again, and
    /// a failed append after it is rolled back to the new file's end.
    #[test]
    fn a_wal_replacement_readmits_appends_only_once_it_commits() {
        use crate::failpoint::{WriteFailpoint, arm, disarm_all, fired};
        let tmp = tempfile::TempDir::new().unwrap();
        let log = tmp.path().join(DELTA_LOG_FILE);
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
        idx.insert(1, &[1.0; 4]).unwrap();
        arm(WriteFailpoint::DeltaWalAppendTorn);
        arm(WriteFailpoint::DeltaWalRollback);
        assert!(idx.insert(2, &[2.0; 4]).is_err());
        disarm_all();
        let job = idx.flush_begin().unwrap().expect("a delta to flush");
        let built = job.build(tmp.path()).unwrap();
        arm(WriteFailpoint::WalReplaceBeforeRename);
        let failed = idx.flush_finish(built);
        disarm_all();
        assert!(fired(WriteFailpoint::WalReplaceBeforeRename) && failed.is_err());
        let e = idx.insert(3, &[3.0; 4]).unwrap_err();
        assert!(
            e.to_string().contains("not rolled back"),
            "a failed replacement readmitted appends: {e}"
        );
        let job = idx.flush_begin().unwrap().expect("the rows given back");
        idx.flush_finish(job.build(tmp.path()).unwrap())
            .unwrap()
            .expect_clean();
        idx.insert(3, &[3.0; 4])
            .expect("the replacement readmits appends");
        let before = std::fs::read(&log).unwrap();
        arm(WriteFailpoint::DeltaWalAppendTorn);
        assert!(idx.insert(4, &[4.0; 4]).is_err());
        disarm_all();
        assert_eq!(
            std::fs::read(&log).unwrap(),
            before,
            "rolled back to the new file's end"
        );
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert!(idx.get(1).unwrap().is_some() && idx.get(2).unwrap().is_none());
        assert_eq!(idx.get(3).unwrap(), Some(vec![3.0; 4]));
        assert!(idx.get(4).unwrap().is_none());
    }

    /// Bridge from an external crash model:
    /// every file state it lets a crash leave, opened by the engine.
    ///
    /// Each state must decode as the model's mirror of the decoder says:
    /// refused with `InvalidData` and the file untouched, read-only or not; or
    /// opened, read-only and writable alike, with exactly the live rows the
    /// decoded records leave - their number, vectors, versions and payload
    /// references - and, writable, take an append and reopen with all of it.
    ///
    /// This shows the engine and the mirror agree. Whether those records
    /// are the ones a crash may leave is the model's judgement, not this.
    ///
    /// `SKEG_WAL_CRASH_STATES=<states.txt>`: the header
    /// `# wal-crash-states 2 <count>`, then `<hex|-> err` or
    /// `<hex|-> ok <n>` and n records `<ins|del>:<id>:<version>:<vector hex|->:<u|c|b<seq>|->`.
    #[test]
    #[ignore = "needs SKEG_WAL_CRASH_STATES from an external crash model"]
    fn crash_states_open_as_the_model_decodes() {
        type Row = (Vec<f32>, VectorVersion, PayloadRef);
        let path = std::env::var("SKEG_WAL_CRASH_STATES").expect("SKEG_WAL_CRASH_STATES");
        let text = std::fs::read_to_string(path).unwrap();
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().expect("a header").split(' ').collect();
        assert_eq!(
            header[..3],
            ["#", "wal-crash-states", "2"],
            "header {header:?}"
        );
        assert_eq!(header.len(), 4, "header {header:?}");
        let count: usize = header[3].parse().unwrap();
        fn rows_of(
            idx: &DiskVamanaIndex,
            live: &std::collections::BTreeMap<u64, Row>,
            line: &str,
            when: &str,
        ) {
            assert_eq!(idx.len(), live.len(), "{line}: {when}: live rows");
            for (&id, (vector, version, payload_ref)) in live {
                assert_eq!(
                    idx.get(id).unwrap().as_ref(),
                    Some(vector),
                    "{line}: {when}: vector of {id}"
                );
                assert_eq!(
                    idx.version_of(id),
                    *version,
                    "{line}: {when}: version of {id}"
                );
                assert_eq!(
                    idx.payload_ref_of(id),
                    *payload_ref,
                    "{line}: {when}: payload of {id}"
                );
            }
            for id in [0, 1, 2, 3, 9] {
                if !live.contains_key(&id) {
                    assert!(
                        idx.get(id).unwrap().is_none(),
                        "{line}: {when}: row {id} is not live"
                    );
                }
            }
        }
        let mut checked = 0usize;
        for line in lines {
            let mut words = line.split(' ');
            let hex = words.next().unwrap();
            let bytes: Vec<u8> = if hex == "-" {
                Vec::new()
            } else {
                assert!(hex.len() % 2 == 0, "{line}: odd hex");
                (0..hex.len())
                    .step_by(2)
                    .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                    .collect()
            };
            let decoded = words.next().unwrap();
            let mut live: std::collections::BTreeMap<u64, Row> = std::collections::BTreeMap::new();
            match decoded {
                "err" => assert!(words.next().is_none(), "{line}: fields after err"),
                "ok" => {
                    let n: usize = words.next().expect("a record count").parse().unwrap();
                    let recs: Vec<&str> = words.collect();
                    assert_eq!(recs.len(), n, "{line}: record count");
                    for rec in recs {
                        let f: Vec<&str> = rec.split(':').collect();
                        assert_eq!(f.len(), 5, "{line}: record {rec}");
                        let id: u64 = f[1].parse().unwrap();
                        let version = VectorVersion::new(f[2].parse().unwrap());
                        match f[0] {
                            "ins" => {
                                let bits = u32::from_str_radix(f[3], 16).unwrap().swap_bytes();
                                let payload_ref = match f[4] {
                                    "u" => PayloadRef::Unchanged,
                                    "c" => PayloadRef::Cleared,
                                    b => PayloadRef::Blob(
                                        b.strip_prefix('b')
                                            .expect("a payload reference")
                                            .parse()
                                            .unwrap(),
                                    ),
                                };
                                live.insert(id, (vec![f32::from_bits(bits)], version, payload_ref));
                            }
                            "del" => {
                                assert_eq!((f[3], f[4]), ("-", "-"), "{line}: delete fields");
                                live.remove(&id);
                            }
                            other => panic!("{line}: operation {other}"),
                        }
                    }
                }
                other => panic!("{line}: tag {other}"),
            }
            let tmp = tempfile::TempDir::new().unwrap();
            drop(DiskVamanaIndex::create_empty(tmp.path(), 1, 64).unwrap());
            let log = tmp.path().join(DELTA_LOG_FILE);
            std::fs::write(&log, &bytes).unwrap();
            if decoded == "err" {
                for read_only in [true, false] {
                    let r = if read_only {
                        open_read_only(tmp.path())
                    } else {
                        DiskVamanaIndex::open(tmp.path())
                    };
                    let Err(e) = r else {
                        panic!("{line}: opened, the model refuses it")
                    };
                    assert_eq!(e.kind(), io::ErrorKind::InvalidData, "{line}: {e}");
                    assert_eq!(
                        std::fs::read(&log).unwrap(),
                        bytes,
                        "{line}: a refused open changed the file"
                    );
                }
            } else {
                let ro =
                    open_read_only(tmp.path()).unwrap_or_else(|e| panic!("{line}: read-only: {e}"));
                rows_of(&ro, &live, line, "read-only");
                drop(ro);
                assert_eq!(
                    std::fs::read(&log).unwrap(),
                    bytes,
                    "{line}: a read-only open wrote"
                );
                let mut idx =
                    DiskVamanaIndex::open(tmp.path()).unwrap_or_else(|e| panic!("{line}: {e}"));
                rows_of(&idx, &live, line, "writable");
                idx.insert(99, &[99.0]).unwrap();
                let appended = (vec![99.0], idx.version_of(99), PayloadRef::Unchanged);
                drop(idx);
                let idx = DiskVamanaIndex::open(tmp.path())
                    .unwrap_or_else(|e| panic!("{line}: after an append: {e}"));
                live.insert(99, appended);
                rows_of(&idx, &live, line, "after an append");
            }
            checked += 1;
        }
        assert_eq!(checked, count, "states consumed against the header's count");
        println!("crash states checked: {checked}");
    }

    #[test]
    fn disk_reopen_after_flush_recovers_via_wal() {
        let (dim, n) = (16, 5000);
        let tmp = tempfile::TempDir::new().unwrap();
        let vectors = {
            let mut disk = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
            let v = fill_past_flush(&mut disk, n, dim);
            assert!(!disk.runs.is_empty(), "flushed before drop");
            assert_eq!(disk.wal_records(), n);
            v
        }; // dropped: in-RAM runs gone, only the WAL + stale run dirs on disk

        let disk = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(disk.len(), n, "WAL replay restores every flushed vector");
        assert_eq!(disk.wal_records(), n);
        let q = &vectors[100 * dim..101 * dim];
        assert_eq!(
            disk.search(q, 1).unwrap()[0].0,
            100,
            "recovered vector is searchable"
        );
        let stale = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with("run-"))
            .count();
        assert_eq!(stale, 0, "stale run dirs are cleaned on open");
    }

    #[test]
    fn disk_wal_cleared_after_consolidation() {
        let dim = 16;
        let n = 150;
        let vectors = random_vectors(n, dim, 8);
        let ids: Vec<u64> = (0..n as u64).collect();
        let index = VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default());
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();

        let mut disk = DiskVamanaIndex::open(tmp.path()).unwrap();
        for j in 0..20u64 {
            disk.insert(9000 + j, &random_vectors(1, dim, 100 + j))
                .unwrap();
        }
        assert_eq!(disk.wal_records(), 20);
        disk.consolidate().unwrap().expect_clean();
        assert_eq!(disk.wal_records(), 0);
        // Consolidation leaves only the V3 header.
        let wal = std::fs::read(tmp.path().join("delta.log")).unwrap();
        assert_eq!(
            wal, DELTA_WAL_V3_MAGIC,
            "consolidation leaves a V3 WAL header with no records"
        );
        let reopened = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(reopened.len(), n + 20);
        assert_eq!(reopened.delta_len(), 0, "reopen replays an empty WAL");
        assert_eq!(reopened.wal_records(), 0);
    }

    /// A flush's WAL replacement, as recorded on the real path: the
    /// temporary, known by inode, gets its bytes, is synced exactly once
    /// after its last write and before the rename that commits it, and the
    /// directory is synced after that rename. Writing the WAL syncs nothing
    /// itself. A trace with an operation the recorder cannot place fails.
    #[test]
    fn a_flush_syncs_its_new_wal_once_between_its_writes_and_its_rename() {
        use crate::vamana::crash_model::Op;
        use crate::vamana::fsx::record;
        let tmp = tempfile::TempDir::new().unwrap();
        let mut idx = DiskVamanaIndex::create_empty(tmp.path(), 4, 64).unwrap();
        idx.set_auto_flush(false);
        for id in 0..8u64 {
            idx.insert(id, &[id as f32 + 1.0; 4]).unwrap();
        }
        idx.delete(3).unwrap();
        let built = idx
            .flush_begin()
            .unwrap()
            .expect("a delta to flush")
            .build(tmp.path())
            .unwrap();
        let rec = record(tmp.path());
        let done = idx.flush_finish(built);
        let trace = rec.finish();
        done.unwrap().expect_clean();
        let ops = trace
            .ops()
            .unwrap_or_else(|e| panic!("the replacement is not fully observed: {e}"));
        let temp = DELTA_LOG_FILE.to_string() + ".compact";
        let at = |want: &dyn Fn(&Op) -> bool| ops.iter().position(want);
        let created = at(&|o| matches!(o, Op::Create { dir: 0, name, .. } if *name == temp))
            .unwrap_or_else(|| {
                panic!("the temporary WAL was not created through the recorder: {ops:?}")
            });
        let Op::Create { ino, .. } = ops[created] else {
            unreachable!()
        };
        let writes: Vec<usize> = (0..ops.len())
            .filter(|&i| matches!(&ops[i], Op::Write { ino: w, .. } if *w == ino))
            .collect();
        let last_write = *writes
            .last()
            .unwrap_or_else(|| panic!("no write reached the temporary WAL: {ops:?}"));
        let mut bytes = Vec::new();
        for &i in &writes {
            let Op::Write { off, data, .. } = &ops[i] else {
                unreachable!()
            };
            assert_eq!(*off, bytes.len(), "the temporary WAL written out of order");
            bytes.extend_from_slice(data);
        }
        let syncs: Vec<usize> = (0..ops.len())
            .filter(|&i| ops[i] == Op::SyncFile { ino })
            .collect();
        assert_eq!(
            syncs.len(),
            1,
            "the temporary WAL must be synced exactly once, found {}: {ops:?}",
            syncs.len()
        );
        let renamed = at(&|o| matches!(o, Op::Rename { dir: 0, from, to } if *from == temp && to == DELTA_LOG_FILE))
            .unwrap_or_else(|| panic!("the rename that commits the WAL was not recorded: {ops:?}"));
        assert!(
            last_write < syncs[0] && syncs[0] < renamed,
            "the sync is not between the last write and the rename: {ops:?}"
        );
        assert!(
            ops[renamed..].contains(&Op::SyncDir { ino: 0 }),
            "the directory is not synced after the rename: {ops:?}"
        );
        assert_eq!(
            std::fs::read(tmp.path().join(DELTA_LOG_FILE)).unwrap(),
            bytes,
            "the recorded writes are not the WAL left on disk"
        );
    }

    /// An index with `n` rows in its delta, and the model of it.
    fn delta_of(dir: &Path, n: u64) -> (DiskVamanaIndex, crate::vamana::ref_model::Model) {
        let mut idx = DiskVamanaIndex::create_empty(dir, 4, 64).unwrap();
        idx.set_auto_flush(false);
        let mut model = crate::vamana::ref_model::Model::new([]);
        for id in 0..n {
            model.insert(&mut idx, id, &row(id, 1), 1);
        }
        (idx, model)
    }

    fn row(id: u64, ver: u64) -> [f32; 4] {
        [id as f32 + 1.0, ver as f32, (id % 7) as f32, 1.0]
    }

    fn assert_is(idx: &DiskVamanaIndex, model: &crate::vamana::ref_model::Model, when: &str) {
        assert_eq!(idx.len(), model.live.len(), "{when}: live rows");
        for id in 0..400 {
            let want = model.live.get(&id);
            assert_eq!(
                idx.get(id).unwrap().as_ref(),
                want.map(|(_, v)| v),
                "{when}: row {id}"
            );
            if let Some((ver, _)) = want {
                assert_eq!(idx.version_of(id).get(), *ver, "{when}: version of {id}");
            }
        }
    }

    /// Every write made while part of the delta is flushed: to rows the flush
    /// took, to rows it left, and new ones.
    fn write_all_kinds(idx: &mut DiskVamanaIndex, model: &mut crate::vamana::ref_model::Model) {
        for id in (0..300).step_by(5) {
            model.insert(idx, id, &row(id, 2), 2);
        }
        for id in (1..300).step_by(5) {
            model.delete(idx, id, 3);
        }
        for id in (1..300).step_by(15) {
            model.insert(idx, id, &row(id, 4), 4);
        }
        for id in 300..340 {
            model.insert(idx, id, &row(id, 1), 1);
        }
    }

    /// The finish holds the index: it must write what came during the build,
    /// not every row the flush left in the delta.
    #[test]
    fn a_part_flush_writes_the_rows_it_leaves_before_its_finish() {
        use crate::vamana::crash_model::Op;
        use crate::vamana::fsx::{Event, record};
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, mut model) = delta_of(tmp.path(), 300);
        model.delete(&mut idx, 7, 2);
        let job = idx.flush_begin_at_most(40).unwrap().unwrap();
        let before = idx.wal_records();
        write_all_kinds(&mut idx, &mut model);
        let late = idx.wal_records() - before;
        let built = job.build(tmp.path()).unwrap();
        let left = idx.delta.len();
        let rec = record(tmp.path());
        let done = idx.flush_finish(built);
        let trace = rec.finish();
        done.unwrap().expect_clean();
        // A WAL written whole starts from a new file; records added to the one
        // the job wrote are appended.
        assert!(
            !trace.events.iter().any(
                |e| matches!(e, Event::Did(Op::Create { name, .. }) if name == COMPACT_LOG_FILE)
            ),
            "{left} rows written under the lock for {late} that came: {:?}",
            trace.events.len()
        );
        // 299 rows less the 40 taken, and one tombstone; then what came.
        assert_eq!(idx.wal_records(), 259 + 1 + late);
        assert_is(&idx, &model, "after the finish");
        model.insert(&mut idx, 399, &row(399, 1), 1);
        let records = idx.wal_records();
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_is(&idx, &model, "after a reopen");
        assert_eq!(idx.wal_records(), records, "the count is the file's");
        assert!(!tmp.path().join(COMPACT_LOG_FILE).exists());
        assert!(!tmp.path().join("run-0").join(DELTA_LOG_FILE).exists());
    }

    /// A consolidate that finishes while the flush builds replaces the WAL,
    /// and the one the flush wrote describes a file that is gone.
    #[test]
    fn a_part_flush_drops_the_wal_it_wrote_when_another_job_replaced_it() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, mut model) = delta_of(tmp.path(), 200);
        let fold = idx.consolidate_begin().unwrap().unwrap();
        for id in 200..300 {
            model.insert(&mut idx, id, &row(id, 1), 1);
        }
        let flush = idx.flush_begin_at_most(40).unwrap().unwrap();
        write_all_kinds(&mut idx, &mut model);
        let folded = fold.build(tmp.path()).unwrap();
        idx.consolidate_finish(folded).unwrap().expect_clean();
        model.delete(&mut idx, 299, 9);
        if let Ok(built) = flush.build(tmp.path()) {
            let _ = idx.flush_finish(built);
        }
        assert_is(&idx, &model, "after both");
        drop(idx);
        let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_is(&idx, &model, "after a reopen");
        for e in std::fs::read_dir(tmp.path()).unwrap() {
            let p = e.unwrap().path();
            assert!(
                !p.is_dir() || !p.join(DELTA_LOG_FILE).exists(),
                "{}",
                p.display()
            );
        }
    }

    /// A WAL larger than a block goes to disk while it is written.
    #[test]
    fn a_large_wal_is_not_left_whole_in_the_file_cache() {
        use crate::vamana::fsx::{Fault, fail_next, record};
        let tmp = tempfile::TempDir::new().unwrap();
        let dim = 1024;
        let op = |id| DeltaWalOp::Insert {
            id,
            version: VectorVersion::new(1),
            payload_ref: PayloadRef::Unchanged,
            vector: Arc::new(vec![0.5; dim].into()),
        };
        let block = (WAL_SYNC_BLOCK / (dim * 4)) as u64;
        let ops: Vec<_> = (0..2 * block + 9).map(op).collect();
        let path = tmp.path().join(DELTA_LOG_FILE);
        let synced = |ops: &[DeltaWalOp]| {
            let rec = record(tmp.path());
            fail_next(Fault::Sync);
            let r = write_framed_wal(&path, ops);
            drop(rec);
            r.is_err()
        };
        assert!(!synced(&ops[..block as usize / 2]));
        assert!(synced(&ops));
        write_framed_wal(&path, &ops).unwrap();
        let (_, read, _) = decode_wal(&std::fs::read(&path).unwrap(), dim).unwrap();
        assert_eq!(read.len(), ops.len());
    }

    /// The rows of a run flushed inline are in the WAL alone until the run has
    /// its marker, and the WAL a part flush leaves lacks them.
    #[test]
    fn a_part_flush_marks_the_runs_whose_rows_its_wal_lacks() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, mut model) = delta_of(tmp.path(), 100);
        idx.flush().unwrap();
        for id in 100..200 {
            model.insert(&mut idx, id, &row(id, 1), 1);
        }
        let job = idx.flush_begin_at_most(40).unwrap().unwrap();
        idx.flush_finish(job.build(tmp.path()).unwrap())
            .unwrap()
            .expect_clean();
        assert_eq!(idx.wal_records(), 60);
        drop(idx);
        assert_is(
            &DiskVamanaIndex::open(tmp.path()).unwrap(),
            &model,
            "after a reopen",
        );
    }

    /// Refused before its rename, the replacement leaves the WAL and the rows
    /// as they were, and the next flush goes through.
    #[test]
    fn a_part_flush_whose_wal_is_refused_loses_nothing() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, mut model) = delta_of(tmp.path(), 300);
        let job = idx.flush_begin_at_most(40).unwrap().unwrap();
        write_all_kinds(&mut idx, &mut model);
        let built = job.build(tmp.path()).unwrap();
        let log = std::fs::read(tmp.path().join(DELTA_LOG_FILE)).unwrap();
        let refused = crate::failpoint::WriteFailpoint::WalReplaceBeforeRename;
        crate::failpoint::arm(refused);
        let done = idx.flush_finish(built);
        crate::failpoint::disarm(refused);
        assert!(done.is_err());
        assert_eq!(std::fs::read(tmp.path().join(DELTA_LOG_FILE)).unwrap(), log);
        assert_is(&idx, &model, "after the refusal");
        let built = idx
            .flush_begin_at_most(40)
            .unwrap()
            .unwrap()
            .build(tmp.path())
            .unwrap();
        idx.flush_finish(built).unwrap().expect_clean();
        drop(idx);
        assert_is(
            &DiskVamanaIndex::open(tmp.path()).unwrap(),
            &model,
            "after a reopen",
        );
    }

    /// Parts, one after the other, with writes during each: the delta ends in
    /// runs and nothing is lost on the way or at a reopen.
    #[test]
    fn a_delta_flushed_in_parts_under_writes_is_whole() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, mut model) = delta_of(tmp.path(), 300);
        for ver in 0..8u64 {
            let Some(job) = idx.flush_begin_at_most(70).unwrap() else {
                break;
            };
            for id in (ver..340).step_by(11) {
                model.insert(&mut idx, id, &row(id, 10 + ver), 10 + ver);
            }
            model.delete(&mut idx, ver * 13, 30);
            let built = job.build(tmp.path()).unwrap();
            idx.flush_finish(built).unwrap().expect_clean();
            assert_is(&idx, &model, "between parts");
            drop(idx);
            idx = DiskVamanaIndex::open(tmp.path()).unwrap();
            idx.set_auto_flush(false);
            assert_is(&idx, &model, "reopened between parts");
        }
        assert!(!idx.runs.is_empty());
    }

    /// Writes, part flushes, consolidates and reopens in any order, jobs
    /// overlapping: every row stays what the model says it is.
    #[test]
    fn part_flushes_among_writes_and_folds_in_any_order_lose_nothing() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let (mut adopted, mut replaced) = (0, 0);
        for seed in 0..16u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let tmp = tempfile::TempDir::new().unwrap();
            let (mut idx, mut model) = delta_of(tmp.path(), 60);
            let (mut flush, mut fold) = (None, None);
            for ver in 2..160u64 {
                let id = rng.random_range(0..90);
                match rng.random_range(0..20) {
                    0..=9 => model.insert(&mut idx, id, &row(id, ver), ver),
                    10..=12 => model.delete(&mut idx, id, ver),
                    13 | 14 if flush.is_none() => {
                        let most = rng.random_range(1..30);
                        if let Ok(Some(job)) = idx.flush_begin_at_most(most) {
                            flush = Some((job, idx.wal_epoch));
                        }
                    }
                    15 | 16 => {
                        if let Some((job, epoch)) = flush.take() {
                            let part = job.rest.is_some();
                            let current = epoch == idx.wal_epoch;
                            let done = job.build(tmp.path()).and_then(|b| idx.flush_finish(b));
                            if part && done.is_ok() {
                                adopted += usize::from(current);
                                replaced += usize::from(!current);
                            }
                        }
                    }
                    17 if fold.is_none() => fold = idx.consolidate_begin().ok().flatten(),
                    18 => {
                        if let Some(job) = fold.take() {
                            let _ = job
                                .build(tmp.path())
                                .and_then(|b| idx.consolidate_finish(b));
                        }
                    }
                    19 if rng.random_bool(0.4) => {
                        (flush, fold) = (None, None);
                        let records = idx.wal_records();
                        drop(idx);
                        idx = DiskVamanaIndex::open(tmp.path()).unwrap();
                        idx.set_auto_flush(false);
                        assert_eq!(idx.wal_records(), records, "seed {seed} step {ver}");
                    }
                    _ => {}
                }
                assert_is(&idx, &model, &format!("seed {seed} step {ver}"));
            }
            drop((flush, fold, idx));
            let idx = DiskVamanaIndex::open(tmp.path()).unwrap();
            assert_is(&idx, &model, &format!("seed {seed} at the end"));
        }
        assert!(
            adopted > 10 && replaced > 0,
            "adopted {adopted}, replaced {replaced}"
        );
    }

    /// The rows a flush holds for the log it leaves stay counted when a fold
    /// ends first and reads them back as new copies.
    #[test]
    fn rows_a_flush_holds_stay_counted_when_a_fold_ends_first() {
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, mut model) = delta_of(tmp.path(), 40);
        let fold = idx.consolidate_begin().unwrap().unwrap();
        for id in 100..140 {
            model.insert(&mut idx, id, &row(id, 2), 2);
        }
        let flush = idx.flush_begin_at_most(5).unwrap().unwrap();
        let held = flush.rest.as_ref().unwrap().ops.len();
        let built = fold.build(tmp.path()).unwrap();
        idx.consolidate_finish(built).unwrap().expect_clean();
        assert!(held >= 35 && idx.shed_rows() >= held, "{}", idx.shed_rows());
        assert_is(&idx, &model, "after the fold");
        drop(flush);
        assert_eq!(idx.shed_rows(), 0);
    }

    /// Everything a rebuild made is on disk before its finish locks the index.
    #[test]
    fn a_rebuild_syncs_its_files_before_its_finish() {
        use crate::vamana::fsx::{Fault, fail_next, record};
        let tmp = tempfile::TempDir::new().unwrap();
        let (mut idx, model) = delta_of(tmp.path(), 120);
        let refused = |build: &mut dyn FnMut() -> io::Result<()>| {
            let rec = record(tmp.path());
            fail_next(Fault::Sync);
            let r = build();
            drop(rec);
            assert!(
                r.is_err(),
                "a sync that failed in the build went unreported"
            );
        };
        let mut job = idx.flush_begin().unwrap();
        refused(&mut || job.take().unwrap().build(tmp.path()).map(|_| ()));
        let mut job = idx.consolidate_begin().unwrap();
        refused(&mut || job.take().unwrap().build(tmp.path()).map(|_| ()));
        assert_is(&idx, &model, "after both refusals");
    }

    /// A base with some rows deleted (tombstones that mask base rows), and
    /// rows inserted and deleted again in the delta: the WAL carries every
    /// one of those writes. Compacted, it keeps only what a reopen needs.
    #[test]
    fn a_compacted_wal_keeps_only_the_tombstones_that_mask_a_row() {
        let (dim, n) = (16, 150);
        let index = VamanaIndex::build(
            random_vectors(n, dim, 8),
            (0..n as u64).collect(),
            dim,
            &VamanaConfig::default(),
        );
        let tmp = tempfile::TempDir::new().unwrap();
        index.save(tmp.path()).unwrap();
        let mut disk = DiskVamanaIndex::open(tmp.path()).unwrap();
        disk.set_auto_flush(false);
        for id in 0..10u64 {
            assert!(disk.delete(id).unwrap());
        }
        for id in 9000..9100u64 {
            disk.insert(id, &random_vectors(1, dim, id)).unwrap();
            assert!(disk.delete(id).unwrap());
        }
        assert_eq!(
            (disk.wal_records(), disk.tombstone_count()),
            (210, 110),
            "fixture"
        );
        disk.compact_wal_when_idle()
            .expect("idle")
            .unwrap()
            .expect_clean();
        assert_eq!((disk.wal_records(), disk.tombstone_count()), (10, 10));
        drop(disk);
        let disk = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(disk.len(), n - 10);
        assert_eq!(disk.wal_records(), 10);
        for id in (0..10u64).chain(9000..9100) {
            assert_eq!(disk.get(id).unwrap(), None, "deleted row {id} came back");
        }
        assert!(disk.get(10).unwrap().is_some());
    }

    /// A flush or a heavy job in flight holds rows and tombstones the WAL
    /// must keep until its own finish: the compaction waits.
    #[test]
    fn the_wal_is_not_compacted_while_a_job_is_in_flight() {
        let dim = 16;
        let tmp = tempfile::TempDir::new().unwrap();
        let mut disk = DiskVamanaIndex::create_empty(tmp.path(), dim, 64).unwrap();
        disk.set_auto_flush(false);
        for id in 0..40u64 {
            disk.insert(id, &random_vectors(1, dim, id)).unwrap();
        }
        for id in 0..20u64 {
            assert!(disk.delete(id).unwrap());
        }
        let records = disk.wal_records();
        let flush = disk.flush_begin().unwrap().expect("a flush job");
        assert!(
            disk.compact_wal_when_idle().is_none(),
            "compacted under a flush"
        );
        assert_eq!(disk.wal_records(), records);
        drop(flush);
        disk.compact_wal_when_idle()
            .expect("idle once the job is gone")
            .unwrap()
            .expect_clean();
        assert_eq!(disk.len(), 20, "the dropped flush gave its rows back");
        for id in 20..25u64 {
            assert!(disk.delete(id).unwrap());
        }
        let fold = disk.consolidate_begin().unwrap().expect("a fold job");
        let records = disk.wal_records();
        assert!(
            disk.compact_wal_when_idle().is_none(),
            "compacted under a fold"
        );
        assert_eq!(disk.wal_records(), records);
        drop(fold);
        drop(disk);
        let disk = DiskVamanaIndex::open(tmp.path()).unwrap();
        assert_eq!(disk.len(), 15);
        for id in 0..25u64 {
            assert_eq!(disk.get(id).unwrap(), None);
        }
    }
}
