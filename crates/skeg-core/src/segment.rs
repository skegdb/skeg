#![deny(unsafe_code)]

//! Segment files: naming, listing, and sequential recovery scan.
//!
//! A segment is a plain file of back-to-back padded records. Writes go through
//! [`crate::group_commit::GroupCommitter`]; reads use `PlatformFile::pread`.
//! This module only owns the parts that are not write-path: filename layout,
//! directory listing, and the recovery scan.

use std::io;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use skeg_platform::PlatformFile;

use crate::record::{HEADER_SIZE, Record, RecordRef, decode_record_ref, padded_record_size};

/// Maximum segment file size before rotation (512 MiB).
pub const MAX_SEGMENT_SIZE: u64 = 512 * 1024 * 1024;

/// How much of a segment a scan reads at a time.
///
/// Segments carry `F_NOCACHE` on macOS, so a read is a trip to the device
/// whatever its size: the cost of a scan follows the number of reads, not the
/// number of bytes. One megabyte holds thousands of records and costs one trip.
const SCAN_CHUNK: usize = 1 << 20;

/// Path of a segment file given its directory and ID.
#[must_use]
pub fn segment_path(dir: &Path, id: u16) -> PathBuf {
    dir.join(format!("{id:010}.seg"))
}

/// List all segment IDs present in `dir`, sorted ascending.
///
/// # Errors
///
/// Returns an IO error if the directory cannot be read.
pub fn list_segments(dir: &Path) -> io::Result<Vec<u16>> {
    let mut ids = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if let Some(stem) = s.strip_suffix(".seg")
            && let Ok(id) = stem.parse::<u16>()
        {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    Ok(ids)
}

/// Scan a segment file from offset 0, invoking `f(offset, record)` for every
/// valid record. Stops at the first record that cannot be read - a truncated
/// tail or a CRC failure - which is the expected crash-recovery boundary.
///
/// Returns the offset just past the last valid record (the truncation point).
///
/// # Errors
///
/// Returns an IO error on read failure. CRC mismatches are *not* errors; they
/// terminate the scan cleanly.
///
/// # Panics
///
/// Panics only if header slicing invariants are violated after a length check
/// (cannot happen in practice).
pub fn scan_file(pf: &PlatformFile, f: impl FnMut(u64, Record)) -> io::Result<u64> {
    scan_file_from(pf, 0, f)
}

/// Like [`scan_file`] but resumes at `start`, for recovery that already has a
/// snapshot covering the prefix. `start` must be a record boundary; a wrong one
/// yields a bad header and stops the scan, so callers pass an offset they wrote
/// themselves.
pub fn scan_file_from(
    pf: &PlatformFile,
    start: u64,
    mut f: impl FnMut(u64, Record),
) -> io::Result<u64> {
    for_each_record(pf, start, |off, rec| {
        f(off, rec.to_owned());
        ControlFlow::Continue(())
    })
}

/// Read records forward from `start`, handing each one to `f` without copying
/// its key or value. `f` says whether to go on: a caller that fills a buffer
/// stops when the buffer is full, and the returned offset is where the next
/// call resumes.
///
/// # Errors
///
/// Returns an IO error if a read fails. A partial header, an implausible
/// length or a CRC failure is not an error: it is the end of what this file
/// holds, and the offset returned is where that end is.
/// Padded size of the record whose header starts at `buf`, if the header is
/// there and plausible.
///
/// The two lengths are raw `u32`s read before the CRC that would reject them,
/// so a bit-flip can claim gigabytes: a size no segment could hold is not a
/// size, it is the end of what this file holds.
pub(crate) fn record_size_at(buf: &[u8]) -> Option<usize> {
    if buf.len() < HEADER_SIZE {
        return None;
    }
    let ksz = u32::from_le_bytes(buf[12..16].try_into().expect("4 bytes")) as usize;
    let vsz = u32::from_le_bytes(buf[16..20].try_into().expect("4 bytes")) as usize;
    let padded = padded_record_size(ksz, vsz);
    (padded as u64 <= MAX_SEGMENT_SIZE).then_some(padded)
}

/// Key length of the record whose header starts at `buf`, if the header is
/// there and the record is plausible.
///
/// The key is the one part of a relocated record that has to be copied out of
/// it: the index is keyed by those bytes and finds a slot by comparing them.
/// Knowing the length before reading the record is what lets the copy be
/// charged before it exists.
pub(crate) fn key_size_at(buf: &[u8]) -> Option<usize> {
    record_size_at(buf)?;
    Some(u32::from_le_bytes(buf[12..16].try_into().expect("4 bytes")) as usize)
}

/// Walk the records held in `buf`, which are the bytes of the segment at
/// `base`. Returns the offset after the last record it handed over: bytes left
/// behind are a record the buffer cut in half, which the next buffer carries
/// whole.
/// Bytes of whole records this buffer holds.
///
/// Not the buffer's length: a segment is preallocated to its rotation cap, so
/// a read at its tail comes back padded with zeros that are not records, and a
/// receipt that counted them would report reading a segment nobody wrote.
pub(crate) fn records_len(buf: &[u8]) -> u64 {
    let mut at = 0usize;
    while let Some(padded) = record_size_at(&buf[at..]) {
        if at + padded > buf.len() || decode_record_ref(&buf[at..at + padded]).is_err() {
            break;
        }
        at += padded;
    }
    at as u64
}

pub(crate) fn for_each_record_in(
    buf: &[u8],
    base: u64,
    mut f: impl FnMut(u64, RecordRef<'_>) -> ControlFlow<()>,
) -> u64 {
    let mut at = 0usize;
    while let Some(padded) = record_size_at(&buf[at..]) {
        if at + padded > buf.len() {
            break; // cut in half by the end of the buffer
        }
        let Ok(rec) = decode_record_ref(&buf[at..at + padded]) else {
            break; // CRC failure / corrupt kind -> the end of what is here
        };
        if f(base + at as u64, rec).is_break() {
            break;
        }
        at += padded;
    }
    base + at as u64
}

pub(crate) fn for_each_record(
    pf: &PlatformFile,
    start: u64,
    mut f: impl FnMut(u64, RecordRef<'_>) -> ControlFlow<()>,
) -> io::Result<u64> {
    let mut offset = start;
    // Bytes of the file at `[window, window + buf.len())`, refilled forward.
    let mut buf: Vec<u8> = Vec::new();
    let mut window = start;

    // Read `want` bytes at `at` into `buf`, keeping `window` the offset those
    // bytes live at. Returns how many arrived, which is short only at EOF.
    let refill = |buf: &mut Vec<u8>, window: &mut u64, at: u64, want: usize| -> io::Result<()> {
        buf.resize(want, 0);
        let n = pf.pread_sync(at, buf)?;
        buf.truncate(n);
        *window = at;
        Ok(())
    };

    // How many of the bytes at `offset` the window still holds.
    fn held(offset: u64, window: u64, buf: &[u8]) -> usize {
        let Some(ahead) = offset.checked_sub(window) else {
            return 0;
        };
        usize::try_from(ahead)
            .ok()
            .and_then(|ahead| buf.len().checked_sub(ahead))
            .unwrap_or(0)
    }

    loop {
        if held(offset, window, &buf) < HEADER_SIZE {
            refill(&mut buf, &mut window, offset, SCAN_CHUNK)?;
            if buf.len() < HEADER_SIZE {
                break; // EOF or partial header
            }
        }
        let at = usize::try_from(offset - window).expect("offset is inside the window");
        let header = &buf[at..at + HEADER_SIZE];

        let ksz = u32::from_le_bytes(header[12..16].try_into().expect("4 bytes")) as usize;
        let vsz = u32::from_le_bytes(header[16..20].try_into().expect("4 bytes")) as usize;
        let padded = padded_record_size(ksz, vsz);

        // `ksz`/`vsz` are two raw u32s straight off disk, read *before* the CRC
        // that would reject them. A bit-flip (or a crafted file) can drive
        // `padded` toward 8 GiB, so the allocation below OOM-aborts the whole
        // process at startup. A record can never exceed the segment ceiling -
        // treat an implausible length as the corrupt-tail recovery boundary.
        if padded as u64 > MAX_SEGMENT_SIZE {
            break;
        }

        if held(offset, window, &buf) < padded {
            // A record wider than the chunk gets a read of its own size, so a
            // single giant key costs one trip rather than one per chunk.
            refill(&mut buf, &mut window, offset, padded.max(SCAN_CHUNK))?;
            if buf.len() < padded {
                break; // truncated record
            }
        }
        let at = usize::try_from(offset - window).expect("offset is inside the window");

        match decode_record_ref(&buf[at..at + padded]) {
            Ok(rec) => {
                // A caller that stops resumes AT the record it stopped on: it
                // said the record did not fit, not that it was handled.
                if f(offset, rec).is_break() {
                    break;
                }
                offset += u64::try_from(padded).expect("padded fits u64");
            }
            Err(_) => break, // CRC failure / corrupt kind -> recovery boundary
        }

        // A record wider than the chunk left an outsized buffer behind; the
        // scan must not carry it for the rest of the file.
        if buf.len() > SCAN_CHUNK && held(offset, window, &buf) < HEADER_SIZE {
            buf = Vec::new();
            window = offset;
        }
    }

    Ok(offset)
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{RecordKind, encode_record};
    use std::io::Write as _;
    use tempfile::TempDir;

    #[test]
    fn test_segment_path_format() {
        let path = segment_path(Path::new("/data"), 1);
        assert_eq!(
            path.file_name().unwrap().to_str().unwrap(),
            "0000000001.seg"
        );
    }

    #[test]
    fn test_list_segments_sorted() {
        let dir = TempDir::new().unwrap();
        for id in [3u16, 1, 7] {
            std::fs::File::create(segment_path(dir.path(), id)).unwrap();
        }
        assert_eq!(list_segments(dir.path()).unwrap(), vec![1, 3, 7]);
    }

    /// A scan reads the file, not the records: on macOS every segment carries
    /// `F_NOCACHE`, so a read per record is a trip to the device per record.
    /// Reading forward in chunks is what keeps a cold start proportional to
    /// the bytes on disk instead of to the number of keys in them.
    #[test]
    fn a_scan_reads_the_file_in_chunks_not_once_per_record() {
        let dir = TempDir::new().unwrap();
        let path = segment_path(dir.path(), 0);
        let records = 4_000u64;
        {
            let mut file = std::fs::File::create(&path).unwrap();
            for i in 0..records {
                let rec = encode_record(
                    format!("key{i:08}").as_bytes(),
                    b"a-value",
                    RecordKind::Scalar,
                    i,
                );
                file.write_all(&rec).unwrap();
            }
        }
        let bytes = std::fs::metadata(&path).unwrap().len();
        let file = PlatformFile::open(&path).unwrap();
        let mut seen = 0u64;
        let end = scan_file(&file, |_, _| seen += 1).unwrap();
        assert_eq!(seen, records, "every record still arrives");
        assert_eq!(end, bytes, "the scan still ends at the last valid record");

        // One read per chunk, plus one that finds the end.
        let allowed = bytes.div_ceil(SCAN_CHUNK as u64) + 1;
        assert!(
            file.sync_read_count() <= allowed,
            "{records} records over {bytes} bytes took {} reads, more than the \
             {allowed} a chunked scan needs",
            file.sync_read_count()
        );
    }

    #[test]
    fn test_scan_file_reads_all_records() {
        let dir = TempDir::new().unwrap();
        let path = segment_path(dir.path(), 0);
        {
            let mut file = std::fs::File::create(&path).unwrap();
            for i in 0u64..5 {
                let rec = encode_record(
                    format!("key{i}").as_bytes(),
                    format!("val{i}").as_bytes(),
                    RecordKind::Scalar,
                    i,
                );
                file.write_all(&rec).unwrap();
            }
        }

        let pf = PlatformFile::open(&path).unwrap();
        let mut records = Vec::new();
        let last = scan_file(&pf, |_, r| records.push(r)).unwrap();
        assert_eq!(records.len(), 5);
        assert_eq!(last, pf.size().unwrap());
        for (i, r) in records.iter().enumerate() {
            assert_eq!(r.key, format!("key{i}").as_bytes());
        }
    }

    #[test]
    fn test_scan_file_stops_at_corruption() {
        let dir = TempDir::new().unwrap();
        let path = segment_path(dir.path(), 0);
        let good_len;
        {
            let mut file = std::fs::File::create(&path).unwrap();
            let rec = encode_record(b"good", b"record", RecordKind::Scalar, 1);
            good_len = rec.len() as u64;
            file.write_all(&rec).unwrap();
            // Partial garbage tail - simulates a crash mid-write.
            file.write_all(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        }

        let pf = PlatformFile::open(&path).unwrap();
        let mut records = Vec::new();
        let last = scan_file(&pf, |_, r| records.push(r)).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(last, good_len, "scan stops before the partial tail");
    }

    #[test]
    fn test_scan_file_empty() {
        let dir = TempDir::new().unwrap();
        let path = segment_path(dir.path(), 0);
        std::fs::File::create(&path).unwrap();
        let pf = PlatformFile::open(&path).unwrap();
        let mut count = 0;
        let last = scan_file(&pf, |_, _| count += 1).unwrap();
        assert_eq!(count, 0);
        assert_eq!(last, 0);
    }
}
