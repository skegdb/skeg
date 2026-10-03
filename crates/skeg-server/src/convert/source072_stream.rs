//! The source's segments and logs read as facts, in windows: the same
//! checks and the same decisions as [`decode_base`], [`with_versions`] and
//! [`decode_wal`], without holding a file or a vector.
//!
//! A segment's headers and lengths are checked before any row is read; its
//! ids and versions are then read side by side, each row a [`Fact::Row`].
//! Its vectors are not read here: a live row's are fetched by position. A
//! duplicate id within a segment shows when the facts are grouped by id.
//!
//! A log is read one record at a time. Every buffer is charged to the run's
//! budget before it exists: the read windows up front, the record buffer as
//! it grows to the largest record actually met - a log of deletes never
//! holds a vector's worth.

use std::io::{self, BufReader, Read};
use std::path::Path;

use super::*;
use crate::convert::budget::{Budget, Charge, Refusal};
use crate::convert::fold::Fact;

/// Why a streamed read stopped short of a decision about the source.
#[derive(Debug)]
pub(crate) enum StreamError {
    Io(io::Error),
    Refused(Refusal),
}

impl From<io::Error> for StreamError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// What a segment's headers say, its files' lengths agreeing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SegmentShape {
    pub rows: u64,
    pub dim: u32,
}

/// As many bytes as `buf` holds or the end of the input, interruptions
/// retried: the count read.
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut at = 0;
    while at < buf.len() {
        match r.read(&mut buf[at..]) {
            Ok(0) => break,
            Ok(n) => at += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(at)
}

/// The first bytes of `f`, as many as `buf` holds or the file has.
///
/// # Errors
/// An I/O error.
pub(crate) fn read_prefix(mut f: impl Read, buf: &mut [u8]) -> io::Result<usize> {
    read_full(&mut f, buf)
}

fn changed(file: &Path) -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, format!("{} changed while it was read", file.display()))
}

fn header(file: &Path, f: &mut impl Read, magic: u32) -> io::Result<Result<(usize, usize), Defect>> {
    let mut h = [0u8; HEADER_LEN];
    if read_full(f, &mut h)? < HEADER_LEN {
        return Ok(Err(defect(file, Some(0), DefectKind::BadHeader, "not a version-1 header of this file")));
    }
    Ok(base_header(file, &h, magic))
}

/// The facts of one segment of an index - its base (`run: None`) or a run -
/// in row order, each with its row. `window` bytes are read at a time from
/// its id file and, if it has one, its version file; both charged first.
///
/// # Errors
/// An I/O error, never taken for the end of a file; the budget refusing the
/// windows; whatever `emit` returns.
pub(crate) fn segment_facts(
    locks: &SourceLocks,
    dir: &Path,
    run: Option<u64>,
    budget: &Budget,
    window: usize,
    defects: &mut Vec<Defect>,
    mut emit: impl FnMut(u64, u64, Fact) -> Result<(), StreamError>,
) -> Result<Option<SegmentShape>, StreamError> {
    let (gp, vp, sp) = (dir.join(GRAPH), dir.join(VECTORS), dir.join(VERSIONS));
    let open = |p: &Path| match locks.open(p) {
        Ok(f) => Ok(Some(f)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    };
    let Some(mut graph) = open(&gp)? else {
        defects.push(defect(&gp, None, DefectKind::MissingFile, "a segment always has it"));
        return Ok(None);
    };
    let Some(mut vectors) = open(&vp)? else {
        defects.push(defect(&vp, None, DefectKind::MissingFile, "a segment always has it"));
        return Ok(None);
    };
    let versions = open(&sp)?;
    let (glen, vlen) = (graph.metadata()?.len(), vectors.metadata()?.len());
    let (n, dim) = match header(&gp, &mut graph, GRAPH_MAGIC)? {
        Ok(h) => h,
        Err(d) => {
            defects.push(d);
            return Ok(None);
        }
    };
    let (vn, vdim) = match header(&vp, &mut vectors, VECTORS_MAGIC)? {
        Ok(h) => h,
        Err(d) => {
            defects.push(d);
            return Ok(None);
        }
    };
    if vdim != dim {
        defects.push(defect(&vp, Some(12), DefectKind::DimMismatch, format!("dim {vdim}, the graph's {dim}")));
        return Ok(None);
    }
    if vn != n {
        defects.push(defect(&vp, Some(8), DefectKind::CountMismatch, format!("{vn} rows, the graph's {n}")));
        return Ok(None);
    }
    for (file, len, want) in [
        (&gp, glen, exact_len(&[(n, 8), (n, NODE_LEN)])),
        (&vp, vlen, dim.checked_mul(4).and_then(|row| exact_len(&[(n, row)]))),
    ] {
        if want.map(|w| w as u64) != Some(len) {
            defects.push(defect(file, None, DefectKind::SizeMismatch, format!("{len} bytes, its header implies {want:?}")));
            return Ok(None);
        }
    }
    let shape = SegmentShape { rows: n as u64, dim: dim as u32 };
    if let Some(f) = &versions {
        let len = f.metadata()?.len();
        if Some(len) != shape.rows.checked_mul(8) {
            defects.push(defect(&sp, None, DefectKind::VersionsMismatch, format!("{len} bytes for {} rows", shape.rows)));
            return Ok(None);
        }
    }
    let windows = if versions.is_some() { 2 } else { 1 };
    let _charge = budget
        .charge_size("a segment's read windows", (window as u64).checked_mul(windows))
        .map_err(StreamError::Refused)?;
    let mut versions = versions.map(|f| BufReader::with_capacity(window, f));
    // The ids follow the graph's header, the versions start their file.
    let mut ids = BufReader::with_capacity(window, graph);
    for row in 0..shape.rows {
        let mut id = [0u8; 8];
        if read_full(&mut ids, &mut id)? < 8 {
            return Err(changed(&gp).into());
        }
        let version = match versions.as_mut() {
            None => 0,
            Some(r) => {
                let mut v = [0u8; 8];
                if read_full(r, &mut v)? < 8 {
                    return Err(changed(&sp).into());
                }
                u64::from_le_bytes(v)
            }
        };
        emit(u64::from_le_bytes(id), row, Fact::Row { run, row, version })?;
    }
    Ok(Some(shape))
}

/// The largest record a log of `dim` holds, with its checksum.
#[must_use]
pub(crate) fn wal_record_max(dim: u32) -> Option<usize> {
    (dim as usize).checked_mul(4)?.checked_add(1 + 8 + 8 + 9 + CRC_LEN)
}

/// What a streamed log was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LogShape {
    pub format: WalFormat,
    pub records: u64,
    /// `(offset, len)` of an incomplete last record.
    pub torn_tail: Option<(u64, u64)>,
}

/// The buffer of one record, grown only to a record actually met and
/// charged before it grows.
struct RecordBuf {
    bytes: Vec<u8>,
    charge: Charge,
    window: u64,
}

impl RecordBuf {
    fn fit(&mut self, len: usize) -> Result<&mut [u8], StreamError> {
        if self.bytes.len() < len {
            // The old record is not needed: freed first, so a growth never
            // holds two buffers, and the new one is exactly `len` - never
            // the doubling a growing `Vec` would allocate past its credit.
            self.bytes = Vec::new();
            self.charge
                .resize(self.window.checked_add(len as u64).ok_or_else(|| {
                    StreamError::Refused(Refusal::Overflow { what: "a log record's buffer".to_owned() })
                })?)
                .map_err(StreamError::Refused)?;
            self.bytes = vec![0; len];
        }
        Ok(&mut self.bytes[..len])
    }
}

/// A log's records as facts, in order, each with its index; a record cut
/// short at the end is reported, not a fact; any other damage refuses the
/// log, as [`decode_wal`] does. `total` is the log's length when opened.
///
/// # Errors
/// An I/O error, never taken for the end of the log; the log shorter than
/// `total`; the budget refusing a buffer; whatever `emit` returns.
pub(crate) fn log_facts<R: Read>(
    file: &Path,
    f: R,
    total: u64,
    dim: u32,
    budget: &Budget,
    window: usize,
    mut emit: impl FnMut(u64, u64, Fact) -> Result<(), StreamError>,
) -> Result<Result<LogShape, Defect>, StreamError> {
    if wal_record_max(dim).is_none() {
        return Ok(Err(defect(file, Some(0), DefectKind::BadHeader, "dim too large")));
    }
    let charge = budget.charge("a log's read window", window as u64).map_err(StreamError::Refused)?;
    let mut rec = RecordBuf { bytes: Vec::new(), charge, window: window as u64 };
    let mut r = BufReader::with_capacity(window, f);
    // The header, or the first bytes of a headerless log's first record.
    let mut start = [0u8; 5];
    let got = read_full(&mut r, &mut start[..total.min(5) as usize])?;
    if (got as u64) < total.min(5) {
        return Err(changed(file).into());
    }
    let start = &start[..got];
    let (format, mut pos, mut carried): (WalFormat, u64, &[u8]) = if start.starts_with(WAL_V3_HEADER) {
        (WalFormat::V3, WAL_V3_HEADER.len() as u64, &[])
    } else if start.starts_with(WAL_V2_HEADER) {
        (WalFormat::V2, WAL_V2_HEADER.len() as u64, &[])
    } else if start.starts_with(b"SKWL") || start.first().is_some_and(|b| *b > WAL_DELETE) {
        return Ok(Err(defect(file, Some(0), DefectKind::WalBadHeader, "neither a framed log nor a headerless one")));
    } else {
        (WalFormat::V1, 0, start)
    };
    let v3 = format == WalFormat::V3;
    let lead = if v3 { 1 + 8 + 8 } else { 1 + 8 };
    let crc = if format == WalFormat::V1 { 0 } else { CRC_LEN };
    let mut records = 0u64;
    // Exactly `out.len()` bytes: first what the header read took of a
    // headerless log, then the stream.
    let mut take = |r: &mut BufReader<R>, out: &mut [u8]| -> io::Result<()> {
        let from_carried = carried.len().min(out.len());
        out[..from_carried].copy_from_slice(&carried[..from_carried]);
        carried = &carried[from_carried..];
        if read_full(r, &mut out[from_carried..])? < out.len() - from_carried {
            return Err(changed(file));
        }
        Ok(())
    };
    while pos < total {
        let left = total - pos;
        // The op, the id, the version and, for a V3 insert, the reference
        // tag: enough to know the record's length.
        let mut probe = [0u8; 1 + 8 + 8 + 1];
        let probed = (lead + usize::from(v3)).min(left as usize);
        take(&mut r, &mut probe[..probed])?;
        let body = match probe[0] {
            WAL_INSERT => {
                let reference = if !v3 {
                    0
                } else if left as usize <= lead {
                    return Ok(Ok(LogShape { format, records, torn_tail: Some((pos, left)) }));
                } else {
                    match probe[lead] {
                        WAL_REF_UNCHANGED | WAL_REF_CLEARED => 1,
                        WAL_REF_BLOB => 9,
                        tag => {
                            return Ok(Err(defect(file, Some(pos as usize + lead), DefectKind::WalUnknownRef, format!("tag {tag}"))));
                        }
                    }
                };
                dim as usize * 4 + lead + reference
            }
            WAL_DELETE => lead,
            op => return Ok(Err(defect(file, Some(pos as usize), DefectKind::WalUnknownOp, format!("op {op}")))),
        };
        let len = body + crc;
        if left < len as u64 {
            return Ok(Ok(LogShape { format, records, torn_tail: Some((pos, left)) }));
        }
        let buf = rec.fit(len)?;
        buf[..probed].copy_from_slice(&probe[..probed]);
        take(&mut r, &mut buf[probed..len])?;
        if crc > 0 && crc32c::crc32c(&buf[..body]) != u32_at(buf, body) {
            return Ok(Err(defect(file, Some(pos as usize), DefectKind::WalChecksum, "checksum mismatch")));
        }
        let id = u64_at(buf, 1);
        let version = if v3 { u64_at(buf, 9) } else { 0 };
        let fact = if buf[0] == WAL_INSERT {
            let payload = v3.then(|| match buf[lead] {
                WAL_REF_UNCHANGED => PayloadRef::Unchanged,
                WAL_REF_CLEARED => PayloadRef::Cleared,
                _ => PayloadRef::Blob(u64_at(buf, lead + 1)),
            });
            Fact::Insert { offset: pos, version, payload }
        } else {
            Fact::Delete { version }
        };
        emit(id, records, fact)?;
        records += 1;
        pos += len as u64;
    }
    Ok(Ok(LogShape { format, records, torn_tail: None }))
}

#[cfg(test)]
#[path = "source072_stream_tests.rs"]
mod tests;
