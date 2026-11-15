// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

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

/// The most a scan's window holds for records no larger than its chunk: the
/// chunk, allocated at its exact size. A record larger than the chunk takes
/// a window of its own size instead, asked of the caller before it is
/// allocated ([`for_each_record_within`]).
pub const SCAN_WINDOW: usize = SCAN_CHUNK;

/// The buffer a scan reads a segment's tail into to tell preallocation from
/// damage.
pub const ZERO_CHECK: usize = 1 << 20;

/// Path of a segment file given its directory and ID.
#[must_use]
pub fn segment_path(dir: &Path, id: u16) -> PathBuf {
    dir.join(format!("{id:010}.seg"))
}

/// The file name of segment `id`, as [`segment_path`] names it.
#[must_use]
pub fn segment_file_name(id: u16) -> String {
    format!("{id:010}.seg")
}

/// The segment a directory entry named `name` is, as [`list_segments`]
/// reads names; `None` for any other entry.
#[must_use]
pub fn segment_id_of(name: &[u8]) -> Option<u16> {
    std::str::from_utf8(name.strip_suffix(b".seg")?)
        .ok()?
        .parse()
        .ok()
}

/// [`list_segments`] of a directory held open: an entry named like a
/// segment that is not a regular file is an error, not a segment and not
/// skipped.
///
/// # Errors
///
/// Returns an IO error if the directory cannot be read, or for an entry
/// named like a segment that is not a regular file.
pub fn list_segments_beneath(dir: &skeg_platform::Dir) -> io::Result<Vec<u16>> {
    let mut ids = Vec::new();
    dir.for_each_entry(|name, kind| {
        if let Some(id) = segment_id_of(name) {
            if kind != skeg_platform::Kind::File {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("segment {id} is not a regular file"),
                ));
            }
            ids.push(id);
        }
        Ok(())
    })?;
    ids.sort_unstable();
    Ok(ids)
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

/// [`scan_file_from`], also saying why the scan stopped, and whether it
/// reached the end of what the file holds: the end of the file, or only zero
/// bytes (the preallocation) after the stop.
pub(crate) fn scan_file_to_end(
    pf: &PlatformFile,
    start: u64,
    mut f: impl FnMut(u64, Record),
) -> io::Result<(u64, bool)> {
    let (offset, stop) = for_each_record_until(pf, start, |off, rec| {
        f(off, rec.to_owned());
        ControlFlow::Continue(())
    })?;
    let at_end = stop == ScanStop::EndOfFile || crate::verify::zeros(pf, offset, pf.size()?)?;
    Ok((offset, at_end))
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

/// Why a scan of a segment stopped where it did. Recovery treats every
/// cause alike, as the end of what the file holds; a verification needs to
/// tell them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanStop {
    /// No byte left after the last record.
    EndOfFile,
    /// Fewer bytes left than a header.
    IncompleteHeader,
    /// A header whose lengths no segment could hold.
    ImplausibleLength,
    /// A header whose record the file does not hold whole.
    IncompleteRecord,
    /// A whole record with an unknown kind byte.
    UnknownKind { padded: usize },
    /// A whole record whose checksum does not match. Zero bytes read as a
    /// header decode this way: preallocation ends a scan here too.
    CrcMismatch { padded: usize },
    /// The caller asked to stop.
    Caller,
    /// The window the scan needed - `window` bytes, its chunk or a wider
    /// record's - was refused by the caller before it was allocated.
    WindowRefused { window: usize },
}

pub(crate) fn for_each_record(
    pf: &PlatformFile,
    start: u64,
    f: impl FnMut(u64, RecordRef<'_>) -> ControlFlow<()>,
) -> io::Result<u64> {
    for_each_record_until(pf, start, f).map(|(offset, _)| offset)
}

/// [`for_each_record`], also saying why it stopped.
pub(crate) fn for_each_record_until(
    pf: &PlatformFile,
    start: u64,
    f: impl FnMut(u64, RecordRef<'_>) -> ControlFlow<()>,
) -> io::Result<(u64, ScanStop)> {
    for_each_record_within(pf, start, |_| ControlFlow::Continue(()), f)
}

/// [`for_each_record_until`], asking `grow` before the window grows past
/// what it holds - its first chunk included: the bytes it would hold, for a
/// record wider than the chunk what its header gave, before any of them is
/// allocated and before the record is found to decode or not. A `Break` stops the scan at that record
/// ([`ScanStop::WindowRefused`]). The window holds at most what was asked:
/// the old buffer goes before the new one is taken, at its exact size.
pub(crate) fn for_each_record_within(
    pf: &PlatformFile,
    start: u64,
    grow: impl FnMut(usize) -> ControlFlow<()>,
    f: impl FnMut(u64, RecordRef<'_>) -> ControlFlow<()>,
) -> io::Result<(u64, ScanStop)> {
    for_each_record_chunked(pf, start, SCAN_CHUNK, grow, f)
}

/// [`for_each_record_within`], reading chunks of at most `chunk` bytes (a
/// header's at least) rather than [`SCAN_CHUNK`].
pub(crate) fn for_each_record_chunked(
    pf: &PlatformFile,
    start: u64,
    chunk: usize,
    grow: impl FnMut(usize) -> ControlFlow<()>,
    f: impl FnMut(u64, RecordRef<'_>) -> ControlFlow<()>,
) -> io::Result<(u64, ScanStop)> {
    for_each_record_chunked_in(&mut Vec::new(), pf, start, chunk, grow, f)
}

/// [`for_each_record_chunked`] through `buf`, left holding the window it
/// stopped in: a caller reading on from the stop reads through it rather
/// than taking a second one.
pub(crate) fn for_each_record_chunked_in(
    buf: &mut Vec<u8>,
    pf: &PlatformFile,
    start: u64,
    chunk: usize,
    mut grow: impl FnMut(usize) -> ControlFlow<()>,
    mut f: impl FnMut(u64, RecordRef<'_>) -> ControlFlow<()>,
) -> io::Result<(u64, ScanStop)> {
    let chunk_max = chunk.max(HEADER_SIZE);
    let mut offset = start;
    // Bytes of the file at `[window, window + buf.len())`, refilled forward.
    buf.clear();
    let mut window = start;

    // Read `want` bytes at `at` into `buf`, keeping `window` the offset those
    // bytes live at. Returns how many arrived, which is short only at EOF.
    let refill = |buf: &mut Vec<u8>, window: &mut u64, at: u64, want: usize| -> io::Result<()> {
        if want > buf.capacity() {
            *buf = Vec::new();
            buf.reserve_exact(want);
        }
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

    // The chunk at `at`: no wider than what is left of the file, nothing
    // past its end.
    let chunk = |at: u64| -> io::Result<usize> {
        Ok(
            usize::try_from(pf.size()?.saturating_sub(at).min(chunk_max as u64))
                .expect("bounded by the chunk"),
        )
    };

    let stop = loop {
        if held(offset, window, buf) < HEADER_SIZE {
            let want = chunk(offset)?;
            if want == 0 {
                break ScanStop::EndOfFile;
            }
            if want > buf.capacity() && grow(want).is_break() {
                break ScanStop::WindowRefused { window: want };
            }
            refill(&mut *buf, &mut window, offset, want)?;
            if buf.is_empty() {
                break ScanStop::EndOfFile;
            }
            if buf.len() < HEADER_SIZE {
                break ScanStop::IncompleteHeader;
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
            break ScanStop::ImplausibleLength;
        }

        if held(offset, window, buf) < padded {
            // A record wider than the chunk gets a read of its own size, so a
            // single giant key costs one trip rather than one per chunk -
            // once the caller has allowed a window that wide.
            let left = chunk(offset)?;
            // A record the file cannot hold is cut short: no window for it.
            if (padded as u64) > pf.size()?.saturating_sub(offset) {
                break ScanStop::IncompleteRecord;
            }
            let want = padded.max(left);
            if want > buf.capacity() && grow(want).is_break() {
                break ScanStop::WindowRefused { window: want };
            }
            refill(&mut *buf, &mut window, offset, want)?;
            if buf.len() < padded {
                break ScanStop::IncompleteRecord;
            }
        }
        let at = usize::try_from(offset - window).expect("offset is inside the window");

        match decode_record_ref(&buf[at..at + padded]) {
            Ok(rec) => {
                // A caller that stops resumes AT the record it stopped on: it
                // said the record did not fit, not that it was handled.
                if f(offset, rec).is_break() {
                    break ScanStop::Caller;
                }
                offset += u64::try_from(padded).expect("padded fits u64");
            }
            // CRC failure / corrupt kind -> recovery boundary
            Err(crate::Error::UnknownKind { .. }) => break ScanStop::UnknownKind { padded },
            Err(_) => break ScanStop::CrcMismatch { padded },
        }

        // A record wider than the chunk left an outsized buffer behind; the
        // scan must not carry it for the rest of the file.
        if buf.len() > chunk_max && held(offset, window, buf) < HEADER_SIZE {
            *buf = Vec::new();
            window = offset;
        }
    };

    Ok((offset, stop))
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
    /// What a window holds, counted at its four boundaries.
    ///
    /// The count decides the receipt, and it is taken on the thread that read
    /// the window rather than the one answering requests - so the boundaries
    /// have to be exactly what the walk that follows will find, or the receipt
    /// and the work would describe different segments.
    #[test]
    fn a_count_stops_where_the_walk_stops() {
        let one = encode_record(b"k", b"value", RecordKind::Scalar, 7);
        let two = encode_record(b"other", b"value", RecordKind::Scalar, 8);
        let whole = one.len() + two.len();

        let mut both = one.clone();
        both.extend_from_slice(&two);
        assert_eq!(records_len(&both), whole as u64, "two whole records");

        // Preallocated tail: zeros are not records.
        let mut padded = both.clone();
        padded.extend_from_slice(&[0u8; 4096]);
        assert_eq!(
            records_len(&padded),
            whole as u64,
            "the padding of a preallocated segment was counted as records"
        );

        // A record the buffer cut in half belongs to the next window.
        let cut = &padded[..whole - 8];
        assert_eq!(
            records_len(cut),
            one.len() as u64,
            "a record cut by the end of the buffer was counted whole"
        );

        // A bad CRC ends the buffer, exactly as the walk ends there.
        let mut corrupt = both.clone();
        corrupt[one.len() + 30] ^= 0xff;
        assert_eq!(
            records_len(&corrupt),
            one.len() as u64,
            "a record that does not decode was counted"
        );

        // A length no segment could hold is not a length.
        let mut absurd = both.clone();
        absurd[one.len() + 16..one.len() + 20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            records_len(&absurd),
            one.len() as u64,
            "an implausible length was taken at face value"
        );

        // And the walk agrees, record for record - on the truncated buffer
        // too, which is the one case where the count could have been read
        // without asking whether the walk stops in the same place.
        for buffer in [&both[..], &padded[..], cut, &corrupt[..], &absurd[..]] {
            let mut walked = 0u64;
            for_each_record_in(buffer, 0, |_, rec| {
                walked += padded_record_size(rec.key.len(), rec.value.len()) as u64;
                ControlFlow::Continue(())
            });
            assert_eq!(
                walked,
                records_len(buffer),
                "the count and the walk disagree about this buffer"
            );
        }
    }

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
