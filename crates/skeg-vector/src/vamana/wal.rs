//! The delta WAL: the record framing, the two on-disk formats and the
//! payload reference they carry.
//!
//! Extracted from `vamana.rs` unchanged. It owns its own format versions,
//! which is why it went first: a mistake here is visible immediately.

use std::io;
use std::path::Path;

use crc32c::crc32c;

use super::VectorVersion;

/// Append-only WAL of delta inserts/deletes (replayed on open).
pub(super) const DELTA_LOG_FILE: &str = "delta.log";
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
            PayloadRef::Unchanged | PayloadRef::Cleared => 1,
            PayloadRef::Blob(_) => 1 + 8,
        }
    }

    fn encode(self, out: &mut Vec<u8>) {
        match self {
            PayloadRef::Unchanged => out.push(Self::TAG_UNCHANGED),
            PayloadRef::Cleared => out.push(Self::TAG_CLEARED),
            PayloadRef::Blob(seq) => {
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
            Self::TAG_UNCHANGED => Ok(Some((PayloadRef::Unchanged, 1))),
            Self::TAG_CLEARED => Ok(Some((PayloadRef::Cleared, 1))),
            Self::TAG_BLOB => match bytes.get(1..9) {
                Some(w) => Ok(Some((
                    PayloadRef::Blob(u64::from_le_bytes(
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
        vector: Vec<f32>,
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
                vector: body[head + ref_len..]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            }
        }
        1 => DeltaWalOp::Delete { id, version },
        _ => unreachable!("operation byte validated before decoding"),
    }
}

/// A short tail is ignored. A bad V2 checksum fails recovery.
pub(super) fn decode_wal_payload(
    format: DeltaWalFormat,
    payload: &[u8],
    dim: usize,
) -> io::Result<Vec<DeltaWalOp>> {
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
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("vector WAL checksum mismatch at byte {pos}"),
                ));
            }
        }
        ops.push(decode_wal_op(format, body));
        pos += record_len;
    }
    Ok(ops)
}

pub(super) fn decode_wal(
    bytes: &[u8],
    dim: usize,
) -> io::Result<(DeltaWalFormat, Vec<DeltaWalOp>)> {
    let (format, payload) = DeltaWalFormat::detect(bytes)?;
    Ok((format, decode_wal_payload(format, payload, dim)?))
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
            for &x in vector {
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

/// The most bytes [`encode_wal_record`] allocates for an insert of `dim`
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

/// Write a whole WAL from scratch. This is the ONE place a fresh file is
/// created, so it is also where the format a store writes in is decided:
/// everything written from now on is V3. Not synced: each caller makes the
/// file and its name durable at the point its own protocol needs.
pub(super) fn write_framed_wal(path: &Path, ops: &[DeltaWalOp]) -> io::Result<()> {
    const FORMAT: DeltaWalFormat = DeltaWalFormat::V3Versioned;
    let mut bytes = FORMAT.magic().to_vec();
    for op in ops {
        bytes.extend_from_slice(&encode_wal_record(FORMAT, op));
    }
    super::fsx::write(path, &bytes)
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
                        vector: vec![0.5; dim],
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
            let opened = DiskVamanaIndex::open(tmp.path()).unwrap().records_versions();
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
}
