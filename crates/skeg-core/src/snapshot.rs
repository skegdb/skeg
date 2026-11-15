// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![deny(unsafe_code)]

//! Index snapshot: a serialized copy of the in-RAM index for fast recovery.
//!
//! Without a snapshot, opening a `VLog` rescans every segment - O(n) in the
//! whole dataset (~110 us/record). With a snapshot, recovery loads the index
//! directly and rescans only the segments written since the snapshot was
//! taken (those with id >= the high-water mark).
//!
//! File layout (`index.snapshot`), little-endian:
//! ```text
//!   magic       u32   = 0x534B5350 ("SKSP")
//!   version     u8    = 1
//!   hwm         u16   active segment id when the snapshot was written
//!   max_ts      u64   clock value to resume from
//!   n_entries   u32
//!   entries     n_entries x { klen u32, key[klen], fingerprint u32,
//!                             segment_id u16, offset u32, size u32 }
//!   crc32c      u32   over every preceding byte
//! ```
//!
//! Written atomically: `index.snapshot.tmp` -> fsync -> rename.

use std::io::Write;
use std::path::{Path, PathBuf};

use crc32c::{crc32c, crc32c_append};

use crate::index::IndexEntry;
use crate::partition::{BucketCounts, KeyPartition};
use xxhash_rust::xxh3::Xxh3;

const MAGIC: u32 = 0x534B_5350;
/// v2 adds `hwm_offset`: how many bytes of the hwm segment the snapshot covers.
/// v1 only had `hwm`, a segment id, and recovery skipped whole segments with a
/// LOWER id. With a single segment there is no lower id, so the whole active
/// segment was rescanned however recent the snapshot was: on a 512 MB segment
/// that is the entire cost of opening. A v1 file is simply ignored (a rescan is
/// correct, only slow), so there is no migration.
const VERSION: u8 = 2;
const HEADER_LEN: usize = 4 + 1 + 2 + 8 + 8 + 4; // magic+version+hwm+hwm_offset+max_ts+n_entries

/// Path of the committed snapshot file.
#[must_use]
pub fn snapshot_path(dir: &Path) -> PathBuf {
    dir.join("index.snapshot")
}

fn snapshot_tmp_path(dir: &Path) -> PathBuf {
    dir.join("index.snapshot.tmp")
}

/// A decoded index snapshot.
pub struct Snapshot {
    /// Active segment id when the snapshot was taken; segments with a lower id
    /// are fully captured here and need not be rescanned.
    pub hwm: u16,
    /// Bytes of segment `hwm` already reflected in `entries`. Recovery resumes
    /// scanning that segment from here instead of from zero.
    pub hwm_offset: u64,
    /// Logical clock value to resume from.
    pub max_ts: u64,
    /// `(key, entry)` pairs of the index at snapshot time.
    pub entries: Vec<(Vec<u8>, IndexEntry)>,
}

/// Serialize `entries` into the snapshot wire format.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn encode(
    hwm: u16,
    hwm_offset: u64,
    max_ts: u64,
    entries: &[(Vec<u8>, IndexEntry)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + entries.len() * 32 + 4);
    // Infallible: a `Vec` never refuses bytes.
    stream(&mut out, hwm, hwm_offset, max_ts, entries).expect("a Vec accepts every write");
    out
}

/// How much of a snapshot is held in memory while it is written.
///
/// Not the whole file: twenty thousand keys of 128 bytes would build a five
/// megabyte buffer before a single byte reached the disk, and the number would
/// grow with the store. What has to be held is a buffer, and a buffer does not
/// have to be the file.
pub(crate) const STREAM_BUFFER: usize = 256 << 10;

/// Write the snapshot to `out`, holding [`STREAM_BUFFER`] bytes at a time.
///
/// The bytes are exactly [`encode`]'s - it is this function - and the CRC is
/// carried forward over them as they go, rather than computed over a copy of
/// the file that had to exist first.
///
/// # Errors
///
/// Whatever `out` returns. A failed write leaves the snapshot unwritten: the
/// caller is writing to a temporary file that is only renamed on success.
pub fn stream<W: Write>(
    out: &mut W,
    hwm: u16,
    hwm_offset: u64,
    max_ts: u64,
    entries: &[(Vec<u8>, IndexEntry)],
) -> std::io::Result<()> {
    let mut buf: Vec<u8> = Vec::with_capacity(STREAM_BUFFER);
    let mut crc = 0u32;

    // Bytes go in as much as there is room for, and what is full leaves. A
    // field is not an amount of room: a key can be megabytes, and copying it
    // whole before asking would make the buffer as large as the largest key -
    // which is the thing this exists to avoid. `clear` keeps the capacity, so
    // one oversized copy would stay for the rest of the file.
    let feed = |buf: &mut Vec<u8>, crc: &mut u32, out: &mut W, mut data: &[u8]| {
        while !data.is_empty() {
            let room = STREAM_BUFFER - buf.len();
            let take = room.min(data.len());
            buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            if buf.len() == STREAM_BUFFER {
                *crc = crc32c_append(*crc, buf);
                out.write_all(buf)?;
                buf.clear();
            }
        }
        Ok::<(), std::io::Error>(())
    };

    feed(&mut buf, &mut crc, out, &MAGIC.to_le_bytes())?;
    feed(&mut buf, &mut crc, out, &[VERSION])?;
    feed(&mut buf, &mut crc, out, &hwm.to_le_bytes())?;
    feed(&mut buf, &mut crc, out, &hwm_offset.to_le_bytes())?;
    feed(&mut buf, &mut crc, out, &max_ts.to_le_bytes())?;
    feed(
        &mut buf,
        &mut crc,
        out,
        &(entries.len() as u32).to_le_bytes(),
    )?;
    for (key, e) in entries {
        // An entry that fits goes in whole, without asking six times whether
        // there is room for the next few bytes: the answer is the same for all
        // of them, and at two hundred thousand entries that question is most
        // of the cost. One that does not fit - because the buffer is nearly
        // full, or because the key is larger than the buffer - takes the
        // piecewise path, which is the only one that can split it.
        let fits = 4 + key.len() + 4 + 2 + 4 + 4;
        if buf.len() + fits <= STREAM_BUFFER {
            buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
            buf.extend_from_slice(key);
            buf.extend_from_slice(&e.fingerprint.to_le_bytes());
            buf.extend_from_slice(&e.segment_id.to_le_bytes());
            buf.extend_from_slice(&e.offset.to_le_bytes());
            buf.extend_from_slice(&e.size.to_le_bytes());
            if buf.len() == STREAM_BUFFER {
                crc = crc32c_append(crc, &buf);
                out.write_all(&buf)?;
                buf.clear();
            }
            continue;
        }
        feed(&mut buf, &mut crc, out, &(key.len() as u32).to_le_bytes())?;
        feed(&mut buf, &mut crc, out, key)?;
        feed(&mut buf, &mut crc, out, &e.fingerprint.to_le_bytes())?;
        feed(&mut buf, &mut crc, out, &e.segment_id.to_le_bytes())?;
        feed(&mut buf, &mut crc, out, &e.offset.to_le_bytes())?;
        feed(&mut buf, &mut crc, out, &e.size.to_le_bytes())?;
    }
    crc = crc32c_append(crc, &buf);
    out.write_all(&buf)?;
    // The CRC covers everything before it, and nothing covers the CRC.
    out.write_all(&crc.to_le_bytes())
}

/// Decode a snapshot buffer. Returns `None` if the buffer is malformed,
/// truncated, has a bad magic/version, or fails the CRC check.
#[must_use]
pub fn decode(buf: &[u8]) -> Option<Snapshot> {
    if buf.len() < HEADER_LEN + 4 {
        return None;
    }
    let crc_stored = u32::from_le_bytes(buf[buf.len() - 4..].try_into().ok()?);
    if crc32c(&buf[..buf.len() - 4]) != crc_stored {
        return None;
    }
    if u32::from_le_bytes(buf[0..4].try_into().ok()?) != MAGIC {
        return None;
    }
    if buf[4] != VERSION {
        return None;
    }
    let hwm = u16::from_le_bytes(buf.get(5..7)?.try_into().ok()?);
    let hwm_offset = u64::from_le_bytes(buf.get(7..15)?.try_into().ok()?);
    let max_ts = u64::from_le_bytes(buf.get(15..23)?.try_into().ok()?);
    let n = u32::from_le_bytes(buf.get(23..27)?.try_into().ok()?) as usize;

    let end = buf.len() - 4;
    // The structure first, holding nothing: every entry where its length
    // says, and the last one ending where the checksum begins. `n` is
    // untrusted and the checksum is unkeyed, so nothing is allocated for a
    // file that turns out not to be a snapshot - the caller holds the file,
    // and that is all a refusal costs.
    let mut pos = HEADER_LEN;
    for _ in 0..n {
        let klen = u32::from_le_bytes(buf.get(pos..pos + 4)?.try_into().ok()?) as usize;
        pos = pos.checked_add(4)?.checked_add(klen)?.checked_add(14)?;
        if pos > end {
            return None;
        }
    }
    if pos != end {
        return None;
    }
    let mut entries = Vec::with_capacity(n);
    let mut pos = HEADER_LEN;
    for _ in 0..n {
        let klen = u32::from_le_bytes(buf[pos..pos + 4].try_into().ok()?) as usize;
        pos += 4;
        let key = buf[pos..pos + klen].to_vec();
        pos += klen;
        let fingerprint = u32::from_le_bytes(buf[pos..pos + 4].try_into().ok()?);
        let segment_id = u16::from_le_bytes(buf[pos + 4..pos + 6].try_into().ok()?);
        let offset = u32::from_le_bytes(buf[pos + 6..pos + 10].try_into().ok()?);
        let size = u32::from_le_bytes(buf[pos + 10..pos + 14].try_into().ok()?);
        pos += 14;
        entries.push((
            key,
            IndexEntry {
                fingerprint,
                segment_id,
                _pad: 0,
                offset,
                size,
            },
        ));
    }
    Some(Snapshot {
        hwm,
        hwm_offset,
        max_ts,
        entries,
    })
}

/// Write a snapshot atomically to `dir/index.snapshot`.
///
/// Writes to a `.tmp` file, fsyncs it, then renames over the old snapshot.
/// A crash before the rename leaves the previous snapshot (or none) intact.
///
/// # Errors
///
/// Returns an IO error if the file cannot be written.
/// Make a snapshot write to one directory fail once it has written `bytes`.
///
/// A temporary file that cannot even be opened proves nothing about a snapshot
/// half on disk: the interesting failure is the one that arrives with bytes
/// already written, and this is how a test arranges it.
///
/// Armed against the DIRECTORY being written, not the process: a snapshot is
/// written from a blocking worker, so a thread-local would miss it, and a
/// single global would fail every other store in the process - including the
/// ones another test is using at that moment.
#[cfg(any(test, feature = "failpoints"))]
pub mod fail_after {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static ARMED: Mutex<Option<HashMap<PathBuf, usize>>> = Mutex::new(None);

    /// Arm the failure for `dir`; it disarms when the guard drops.
    pub fn bytes(dir: &Path, after: usize) -> Armed {
        let mut armed = ARMED
            .lock()
            .expect("the snapshot failpoint is not poisoned");
        armed
            .get_or_insert_with(HashMap::new)
            .insert(dir.to_path_buf(), after);
        Armed {
            dir: dir.to_path_buf(),
        }
    }

    pub struct Armed {
        dir: PathBuf,
    }

    impl Drop for Armed {
        fn drop(&mut self) {
            if let Ok(mut armed) = ARMED.lock()
                && let Some(map) = armed.as_mut()
            {
                map.remove(&self.dir);
            }
        }
    }

    /// What `dir`'s next write is allowed to put on disk.
    pub(super) fn limit_for(dir: &Path) -> usize {
        ARMED
            .lock()
            .ok()
            .and_then(|armed| armed.as_ref().and_then(|map| map.get(dir).copied()))
            .unwrap_or(usize::MAX)
    }
}

/// A writer that refuses once it has passed its limit, having written
/// everything up to it.
struct Limited<W> {
    inner: W,
    left: usize,
}

impl<W: Write> Write for Limited<W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.left == 0 {
            return Err(std::io::Error::other("snapshot write limit reached"));
        }
        // Spend what the writer took, after it took it. Charging for the bytes
        // offered would make the limit depend on how the caller happened to
        // split them - four bytes would not fit in four if they arrived one at
        // a time - and an error would consume credit for bytes nobody wrote.
        let offered = data.len().min(self.left);
        let written = self.inner.write(&data[..offered])?;
        self.left -= written;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn write_limit(dir: &Path) -> usize {
    #[cfg(any(test, feature = "failpoints"))]
    {
        fail_after::limit_for(dir)
    }
    #[cfg(not(any(test, feature = "failpoints")))]
    {
        let _ = dir;
        usize::MAX
    }
}

pub fn write(
    dir: &Path,
    hwm: u16,
    hwm_offset: u64,
    max_ts: u64,
    entries: &[(Vec<u8>, IndexEntry)],
) -> std::io::Result<()> {
    let tmp = snapshot_tmp_path(dir);
    {
        // The snapshot holds tenant key names and fingerprints; create it
        // owner-only rather than inheriting the umask (typically world-readable).
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).truncate(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let f = opts.open(&tmp)?;
        // Straight to the file, a buffer at a time: the snapshot of a large
        // store is larger than anything this should hold at once.
        let mut f = Limited {
            inner: f,
            left: write_limit(dir),
        };
        stream(&mut f, hwm, hwm_offset, max_ts, entries)?;
        f.inner.sync_all()?;
    }
    std::fs::rename(&tmp, snapshot_path(dir))?;
    // Persist the rename so the snapshot is not lost on power failure.
    skeg_platform::sync_dir(dir)?;
    Ok(())
}

/// Read and decode `dir/index.snapshot`, or `None` if absent or corrupt.
#[must_use]
pub fn read(dir: &Path) -> Option<Snapshot> {
    let raw = std::fs::read(snapshot_path(dir)).ok()?;
    decode(&raw)
}

/// A snapshot as [`read`] would take it, without holding it: its entry
/// count, the bytes of its keys, the highest segment an entry names and its
/// coverage, from one pass over the file through a small buffer. `None` for
/// a file [`read`] would refuse (absent, short, another version, a checksum
/// that does not match, an entry past the end).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stats {
    pub file_bytes: u64,
    pub entries: u64,
    pub key_bytes: u64,
    pub hwm: u16,
    pub hwm_offset: u64,
    /// Every segment id an entry names, once each, ascending.
    pub segments: Vec<u16>,
}

/// [`Stats`] of the snapshot in `dir`.
///
/// # Errors
///
/// An I/O error other than the file being absent.
pub fn stats(dir: &Path) -> std::io::Result<Option<Stats>> {
    match std::fs::File::open(snapshot_path(dir)) {
        Ok(f) => stats_of(f, 0, &mut |_| std::ops::ControlFlow::Continue(()), None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// What [`stats`] holds while it reads, beside the segments it names: its
/// read buffer and its bitmap of segment ids.
pub const STATS_WORKING: u64 = (STATS_BUFFER + 8 * 1024) as u64;
const STATS_BUFFER: usize = 64 << 10;

/// [`stats`] of the snapshot beneath a directory held open: no link on the
/// way, a regular file or an error, never waited on.
///
/// # Errors
///
/// An I/O error other than the file being absent; a snapshot that is not a
/// regular file.
pub fn stats_beneath(dir: &skeg_platform::Dir) -> std::io::Result<Option<Stats>> {
    stats_beneath_held(dir, 0, &mut |_| std::ops::ControlFlow::Continue(()), None)
}

/// [`stats_beneath`], asking `hold` before it holds anything: the total it
/// is about to hold, `held` included - its working memory before the read,
/// the named segments' list once they are counted. Refused, an
/// [`std::io::ErrorKind::OutOfMemory`] error. With `buckets`, each entry's
/// key is counted in its [`crate::partition`] bucket; of a file that turns
/// out not to be a snapshot, what was counted is of no snapshot.
///
/// # Errors
///
/// As [`stats_beneath`]; a hold refused.
pub fn stats_beneath_held(
    dir: &skeg_platform::Dir,
    held: u64,
    hold: &mut dyn FnMut(u64) -> std::ops::ControlFlow<()>,
    buckets: Option<&mut BucketCounts>,
) -> std::io::Result<Option<Stats>> {
    match open_beneath(dir)? {
        Some(f) => stats_of(f, held, hold, buckets),
        None => Ok(None),
    }
}

/// [`stats_beneath_held`] by path.
///
/// # Errors
///
/// As [`stats`]; a hold refused.
pub fn stats_held(
    dir: &Path,
    held: u64,
    hold: &mut dyn FnMut(u64) -> std::ops::ControlFlow<()>,
    buckets: Option<&mut BucketCounts>,
) -> std::io::Result<Option<Stats>> {
    match std::fs::File::open(snapshot_path(dir)) {
        Ok(f) => stats_of(f, held, hold, buckets),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn refused(bytes: u64) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::OutOfMemory,
        format!("holding {bytes} bytes was refused"),
    )
}

/// The snapshot beneath `dir`, opened; `None` when there is none.
///
/// # Errors
///
/// An I/O error other than the file being absent; a snapshot that is not a
/// regular file.
pub fn open_beneath(dir: &skeg_platform::Dir) -> std::io::Result<Option<std::fs::File>> {
    match dir.open_beneath(Path::new("index.snapshot")) {
        Ok(f) => Ok(Some(f)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// [`read`] of the snapshot beneath a directory held open. A snapshot that
/// does not decode is `Ok(None)`, as [`read`] has it; one that is not a
/// regular file is an error.
///
/// # Errors
///
/// As [`open_beneath`], and the read's own error.
pub fn read_beneath(dir: &skeg_platform::Dir) -> std::io::Result<Option<Snapshot>> {
    use std::io::Read;
    let Some(mut f) = open_beneath(dir)? else {
        return Ok(None);
    };
    // Exactly the file, as `std::fs::read` sizes it: no growth on the way.
    let len = usize::try_from(f.metadata()?.len()).map_err(std::io::Error::other)?;
    let mut raw = Vec::with_capacity(len);
    f.read_to_end(&mut raw)?;
    Ok(decode(&raw))
}

fn stats_of(
    mut f: std::fs::File,
    held: u64,
    hold: &mut dyn FnMut(u64) -> std::ops::ControlFlow<()>,
    mut buckets: Option<&mut BucketCounts>,
) -> std::io::Result<Option<Stats>> {
    use std::io::Read;
    let file_bytes = f.metadata()?.len();
    if file_bytes < (HEADER_LEN + 4) as u64 {
        return Ok(None);
    }
    let body = file_bytes - 4;
    let working = held.saturating_add(STATS_WORKING);
    if hold(working).is_break() {
        return Err(refused(working));
    }
    let mut reader = std::io::BufReader::with_capacity(STATS_BUFFER, &mut f);
    let mut crc = 0u32;
    let mut at = 0u64;
    let mut take = |reader: &mut std::io::BufReader<&mut std::fs::File>,
                    buf: &mut [u8]|
     -> std::io::Result<bool> {
        if at + buf.len() as u64 > body {
            return Ok(false);
        }
        reader.read_exact(buf)?;
        crc = crc32c_append(crc, buf);
        at += buf.len() as u64;
        Ok(true)
    };
    let mut head = [0u8; HEADER_LEN];
    if !take(&mut reader, &mut head)? {
        return Ok(None);
    }
    if u32::from_le_bytes(head[0..4].try_into().expect("4 bytes")) != MAGIC || head[4] != VERSION {
        return Ok(None);
    }
    let hwm = u16::from_le_bytes(head[5..7].try_into().expect("2 bytes"));
    let hwm_offset = u64::from_le_bytes(head[7..15].try_into().expect("8 bytes"));
    let n = u64::from(u32::from_le_bytes(
        head[23..27].try_into().expect("4 bytes"),
    ));
    let mut key_bytes = 0u64;
    // One bit per segment id: fixed, whatever the entries.
    let mut named = vec![0u64; 1 << 10];
    let mut chunk = [0u8; 4096];
    for _ in 0..n {
        let mut klen = [0u8; 4];
        if !take(&mut reader, &mut klen)? {
            return Ok(None);
        }
        let klen = u64::from(u32::from_le_bytes(klen));
        let mut left = klen;
        key_bytes += left;
        let mut hash = Xxh3::new();
        while left > 0 {
            let part = left.min(chunk.len() as u64) as usize;
            if !take(&mut reader, &mut chunk[..part])? {
                return Ok(None);
            }
            if buckets.is_some() {
                hash.update(&chunk[..part]);
            }
            left -= part as u64;
        }
        if let Some(b) = buckets.as_deref_mut() {
            crate::partition::count(b, hash.digest(), klen);
        }
        let mut tail = [0u8; 14];
        if !take(&mut reader, &mut tail)? {
            return Ok(None);
        }
        let seg = u16::from_le_bytes(tail[4..6].try_into().expect("2 bytes"));
        named[usize::from(seg) / 64] |= 1 << (seg % 64);
    }
    if at != body {
        return Ok(None);
    }
    let mut stored = [0u8; 4];
    reader.read_exact(&mut stored)?;
    if u32::from_le_bytes(stored) != crc {
        return Ok(None);
    }
    let count = named.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    let listed = working.saturating_add(2 * count as u64);
    if hold(listed).is_break() {
        return Err(refused(listed));
    }
    let mut segments = Vec::with_capacity(count);
    segments
        .extend((0..=u16::MAX).filter(|&id| named[usize::from(id) / 64] & (1 << (id % 64)) != 0));
    Ok(Some(Stats {
        file_bytes,
        entries: n,
        key_bytes,
        hwm,
        hwm_offset,
        segments,
    }))
}

/// The snapshot `f` holds, its header: `(hwm, hwm_offset)`, or `None`
/// when the file is too short to have one or names another format. Whether
/// the whole file is a snapshot is [`for_each_entry_at`]'s to say.
///
/// # Errors
///
/// A read's error.
pub(crate) fn header_at(f: &std::fs::File) -> std::io::Result<Option<(u16, u64)>> {
    use std::os::unix::fs::FileExt;
    let mut head = [0u8; HEADER_LEN];
    if f.metadata()?.len() < (HEADER_LEN + 4) as u64 {
        return Ok(None);
    }
    f.read_exact_at(&mut head, 0)?;
    if u32::from_le_bytes(head[0..4].try_into().expect("4 bytes")) != MAGIC || head[4] != VERSION {
        return Ok(None);
    }
    Ok(Some((
        u16::from_le_bytes(head[5..7].try_into().expect("2 bytes")),
        u64::from_le_bytes(head[7..15].try_into().expect("8 bytes")),
    )))
}

/// Every entry of the snapshot `f`, in the file's order, read through a
/// fixed buffer and nothing kept: `each` gets its ordinal, where its key
/// lies in the file and how long it is, its segment, offset and size. True
/// once the whole file is found a snapshot - its header, every entry where
/// its length says, the last one ending at the checksum, the checksum
/// right; `each` has then seen every entry. False otherwise: what `each`
/// saw is of no snapshot.
///
/// # Errors
///
/// A read's error, or `each`'s.
pub(crate) fn for_each_entry_at(
    f: &std::fs::File,
    each: &mut dyn FnMut(u64, u64, u32, u16, u32, u32) -> std::io::Result<()>,
) -> std::io::Result<bool> {
    Ok(walk(f, false, &mut |e| {
        each(e.ordinal, e.key_at, e.klen, e.segment, e.offset, e.size)
    })?
    .is_some())
}

/// One entry as [`walk`] finds it.
struct Walked {
    ordinal: u64,
    key_at: u64,
    klen: u32,
    /// `xxh3_64` of the key, when the walk hashes.
    hash: u64,
    fingerprint: u32,
    segment: u16,
    offset: u32,
    size: u32,
}

/// [`for_each_entry_at`]'s walk: the header once the whole file is found a
/// snapshot, `None` otherwise. With `hashing`, each key is hashed as it
/// passes through the buffer.
fn walk(
    f: &std::fs::File,
    hashing: bool,
    each: &mut dyn FnMut(Walked) -> std::io::Result<()>,
) -> std::io::Result<Option<[u8; HEADER_LEN]>> {
    use std::io::Read;
    let file_bytes = f.metadata()?.len();
    if file_bytes < (HEADER_LEN + 4) as u64 {
        return Ok(None);
    }
    let body = file_bytes - 4;
    let mut reader = std::io::BufReader::with_capacity(STATS_BUFFER, f);
    let mut crc = 0u32;
    let mut at = 0u64;
    let mut take = |reader: &mut std::io::BufReader<&std::fs::File>,
                    buf: &mut [u8]|
     -> std::io::Result<bool> {
        if at + buf.len() as u64 > body {
            return Ok(false);
        }
        reader.read_exact(buf)?;
        crc = crc32c_append(crc, buf);
        at += buf.len() as u64;
        Ok(true)
    };
    let mut head = [0u8; HEADER_LEN];
    if !take(&mut reader, &mut head)? {
        return Ok(None);
    }
    if u32::from_le_bytes(head[0..4].try_into().expect("4 bytes")) != MAGIC || head[4] != VERSION {
        return Ok(None);
    }
    let n = u64::from(u32::from_le_bytes(
        head[23..27].try_into().expect("4 bytes"),
    ));
    let mut chunk = [0u8; 4096];
    // Where the next entry starts, kept beside the reader's own count.
    let mut entry_at = HEADER_LEN as u64;
    for ordinal in 0..n {
        let mut klen = [0u8; 4];
        if !take(&mut reader, &mut klen)? {
            return Ok(None);
        }
        let key_at = entry_at + 4;
        let klen = u32::from_le_bytes(klen);
        entry_at = key_at + u64::from(klen) + 14;
        let mut left = u64::from(klen);
        let mut hash = Xxh3::new();
        while left > 0 {
            let part = left.min(chunk.len() as u64) as usize;
            if !take(&mut reader, &mut chunk[..part])? {
                return Ok(None);
            }
            if hashing {
                hash.update(&chunk[..part]);
            }
            left -= part as u64;
        }
        let mut tail = [0u8; 14];
        if !take(&mut reader, &mut tail)? {
            return Ok(None);
        }
        each(Walked {
            ordinal,
            key_at,
            klen,
            hash: if hashing { hash.digest() } else { 0 },
            fingerprint: u32::from_le_bytes(tail[0..4].try_into().expect("4 bytes")),
            segment: u16::from_le_bytes(tail[4..6].try_into().expect("2 bytes")),
            offset: u32::from_le_bytes(tail[6..10].try_into().expect("4 bytes")),
            size: u32::from_le_bytes(tail[10..14].try_into().expect("4 bytes")),
        })?;
    }
    if at != body {
        return Ok(None);
    }
    let mut stored = [0u8; 4];
    reader.read_exact(&mut stored)?;
    Ok((u32::from_le_bytes(stored) == crc).then_some(head))
}

/// What [`read_part`] holds beside the entries it keeps: its read buffer and
/// its chunk.
pub const READ_PART_WORKING: u64 = (STATS_BUFFER + 4096) as u64;

/// The snapshot `f` holds, only the entries whose key `part` holds, in the
/// file's order: read through a fixed buffer, each kept key read again from
/// the file once its hash places it. `None` for a file [`decode`] refuses,
/// and for one with an entry naming a segment `segment_ok` refuses, as
/// recovery drops a snapshot that names a segment gone. Room for `expected`
/// entries is taken first; an entry past them is an error, nothing grown.
///
/// # Errors
///
/// A read's error; more entries than `expected`.
pub fn read_part(
    f: &std::fs::File,
    part: KeyPartition,
    expected: usize,
    segment_ok: &dyn Fn(u16) -> bool,
) -> std::io::Result<Option<Snapshot>> {
    use std::os::unix::fs::FileExt;
    let mut entries: Vec<(Vec<u8>, IndexEntry)> = Vec::with_capacity(expected);
    let mut usable = true;
    let head = walk(f, part != KeyPartition::WHOLE, &mut |e| {
        usable &= segment_ok(e.segment);
        if !usable || (part != KeyPartition::WHOLE && !part.holds_hash(e.hash)) {
            return Ok(());
        }
        if entries.len() == expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "a snapshot holds more than the {expected} entries measured in its partition"
                ),
            ));
        }
        let mut key = vec![0u8; e.klen as usize];
        f.read_exact_at(&mut key, e.key_at)?;
        entries.push((
            key,
            IndexEntry {
                fingerprint: e.fingerprint,
                segment_id: e.segment,
                _pad: 0,
                offset: e.offset,
                size: e.size,
            },
        ));
        Ok(())
    })?;
    let Some(head) = head.filter(|_| usable) else {
        return Ok(None);
    };
    Ok(Some(Snapshot {
        hwm: u16::from_le_bytes(head[5..7].try_into().expect("2 bytes")),
        hwm_offset: u64::from_le_bytes(head[7..15].try_into().expect("8 bytes")),
        max_ts: u64::from_le_bytes(head[15..23].try_into().expect("8 bytes")),
        entries,
    }))
}

/// Remove the snapshot file, if present. Used to invalidate a snapshot that a
/// compaction has made stale.
///
/// # Errors
///
/// Returns an IO error other than "not found".
pub fn remove(dir: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(snapshot_path(dir)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "snapshot_format_tests.rs"]
mod format_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// A snapshot as the format lays it out, `entries` keys of `key` bytes,
    /// declaring `declared` of them, `tail` bytes after the last, its
    /// checksum right.
    fn crafted(declared: u32, entries: usize, key: usize, tail: usize) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&MAGIC.to_le_bytes());
        b.push(VERSION);
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&declared.to_le_bytes());
        for _ in 0..entries {
            b.extend_from_slice(&(key as u32).to_le_bytes());
            b.extend(std::iter::repeat_n(7u8, key));
            b.extend_from_slice(&[0u8; 14]);
        }
        b.extend(std::iter::repeat_n(0u8, tail));
        let crc = crc32c(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        b
    }

    /// What `decode` held at most, beyond what it returned.
    fn decoding(buf: &[u8]) -> (Option<Snapshot>, isize) {
        use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
        let before = live_bytes();
        reset_peak();
        let out = decode(buf);
        (out, peak_bytes() - before)
    }

    #[test]
    fn a_snapshot_whose_entries_run_short_is_refused_before_anything_is_allocated() {
        // The checksum is right, the structure is not: one entry declared
        // and missing, after 300,000 that are there.
        let buf = crafted(300_001, 300_000, 0, 0);
        let (out, held) = decoding(&buf);
        assert!(out.is_none());
        assert!(held < 1024, "decoding a refused snapshot held {held} bytes");
        // Long keys, the last entry cut in its key.
        let mut buf = crafted(1_001, 1_001, 4096, 0);
        let cut = buf.len() - 4 - 14 - 2048;
        buf.truncate(cut);
        let crc = crc32c(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        let (out, held) = decoding(&buf);
        assert!(out.is_none());
        assert!(held < 1024, "decoding a refused snapshot held {held} bytes");
    }

    #[test]
    fn a_snapshot_with_bytes_after_its_last_entry_is_refused_as_stats_refuses_it() {
        let buf = crafted(10, 10, 5, 3);
        assert!(decode(&buf).is_none(), "decode accepted what stats refuses");
        let ok = crafted(10, 10, 5, 0);
        let s = decode(&ok).expect("a whole snapshot");
        assert_eq!(s.entries.len(), 10);
        assert_eq!(s.entries.capacity(), 10, "allocated past what it holds");
    }

    #[test]
    fn audit_snapshot_failure_does_not_reach_an_unrelated_writer() {
        let armed_dir = TempDir::new().unwrap();
        let _armed = fail_after::bytes(armed_dir.path(), 0);
        let result = std::thread::spawn(|| {
            let dir = TempDir::new().unwrap();
            write(dir.path(), 1, 0, 0, &[])
        })
        .join()
        .unwrap();
        assert!(
            result.is_ok(),
            "an unrelated snapshot inherited the failpoint: {result:?}"
        );
    }

    #[test]
    fn audit_write_limit_counts_only_bytes_accepted_by_a_short_writer() {
        struct Short;
        impl Write for Short {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                Ok(bytes.len().min(1))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut writer = Limited {
            inner: Short,
            left: 4,
        };
        assert!(
            writer.write_all(b"abcd").is_ok(),
            "four accepted bytes must fit a four-byte limit"
        );
    }

    /// The file on disk is the bytes `encode` describes, at every shape that
    /// could put a boundary in a different place.
    #[test]
    fn what_is_written_is_what_the_format_says() {
        let shapes: Vec<Vec<(Vec<u8>, IndexEntry)>> = vec![
            // Empty.
            Vec::new(),
            // One key of a few bytes.
            vec![(b"k".to_vec(), entry(1, 128))],
            // A key larger than the whole buffer.
            vec![(vec![b'k'; STREAM_BUFFER * 3], entry(2, 256))],
            // Enough small keys to cross the buffer boundary many times, and
            // to land a record across one.
            (0..4_000u32)
                .map(|i| (format!("key-{i:09}").into_bytes(), entry(3, i * 128)))
                .collect(),
        ];
        for entries in shapes {
            let dir = TempDir::new().unwrap();
            write(dir.path(), 7, 4096, 99, &entries).unwrap();
            let on_disk = std::fs::read(snapshot_path(dir.path())).unwrap();
            assert_eq!(
                on_disk,
                encode(7, 4096, 99, &entries),
                "{} entries wrote something other than the format",
                entries.len()
            );
            let back = decode(&on_disk).expect("and it decodes");
            assert_eq!(back.entries.len(), entries.len());
        }
    }

    /// Writing the snapshot holds a buffer, not the snapshot.
    #[test]
    fn writing_a_snapshot_holds_a_buffer_and_not_the_file() {
        let entries: Vec<(Vec<u8>, IndexEntry)> = (0..20_000u32)
            .map(|i| (vec![b'k'; 128], entry(1, i * 128)))
            .collect();
        let mut sink = std::io::sink();

        let before = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        stream(&mut sink, 1, 0, 0, &entries).unwrap();
        let peak = crate::counting_allocator::peak_bytes() - before;

        let file_would_be = encode(1, 0, 0, &entries).len();
        println!("snapshot peak: {peak} for a {file_would_be} byte snapshot");
        assert!(
            peak < isize::try_from(STREAM_BUFFER * 4).unwrap(),
            "writing a {file_would_be} byte snapshot peaked {peak}, which is the \
             file and not a buffer"
        );
    }

    /// A large key is already owned by the capture; streaming must not copy
    /// it whole into a second allocation before flushing the buffer.
    #[test]
    fn audit_streaming_a_large_key_keeps_the_same_buffer_bound() {
        let entries = vec![(vec![b'k'; 8 << 20], entry(1, 128))];
        let before = crate::counting_allocator::live_bytes();
        crate::counting_allocator::reset_peak();
        stream(&mut std::io::sink(), 1, 0, 0, &entries).unwrap();
        let peak = crate::counting_allocator::peak_bytes() - before;
        assert!(
            peak < isize::try_from(STREAM_BUFFER * 4).unwrap(),
            "streaming one large key allocated {peak} bytes beyond the capture; \
             the buffer must not grow with the key"
        );
    }

    /// The format, written out by hand, against what the code produces.
    ///
    /// Comparing `write` with `encode` proves they agree with each other -
    /// they are the same function now - not that either still writes the
    /// format the files already on disk are in.
    #[test]
    fn the_bytes_are_the_format_a_reader_expects() {
        let entries = vec![
            (b"alpha".to_vec(), entry(3, 256)),
            (b"".to_vec(), entry(9, 128)),
        ];
        let mut want: Vec<u8> = Vec::new();
        want.extend_from_slice(&MAGIC.to_le_bytes());
        want.push(VERSION);
        want.extend_from_slice(&7u16.to_le_bytes());
        want.extend_from_slice(&4096u64.to_le_bytes());
        want.extend_from_slice(&99u64.to_le_bytes());
        want.extend_from_slice(&2u32.to_le_bytes());
        for (key, e) in &entries {
            want.extend_from_slice(&(key.len() as u32).to_le_bytes());
            want.extend_from_slice(key);
            want.extend_from_slice(&e.fingerprint.to_le_bytes());
            want.extend_from_slice(&e.segment_id.to_le_bytes());
            want.extend_from_slice(&e.offset.to_le_bytes());
            want.extend_from_slice(&e.size.to_le_bytes());
        }
        want.extend_from_slice(&crc32c(&want).to_le_bytes());

        let dir = TempDir::new().unwrap();
        write(dir.path(), 7, 4096, 99, &entries).unwrap();
        let on_disk = std::fs::read(snapshot_path(dir.path())).unwrap();
        assert_eq!(on_disk, want, "the snapshot is no longer in the format");

        // And every field comes back, not only how many.
        let back = decode(&on_disk).expect("it decodes");
        assert_eq!((back.hwm, back.hwm_offset, back.max_ts), (7, 4096, 99));
        assert_eq!(back.entries.len(), entries.len());
        for ((got_key, got), (key, want)) in back.entries.iter().zip(&entries) {
            assert_eq!(got_key, key);
            assert_eq!(got.fingerprint, want.fingerprint);
            assert_eq!(got.segment_id, want.segment_id);
            assert_eq!(got.offset, want.offset);
            assert_eq!(got.size, want.size);
        }
    }

    /// A writer that refuses says so, and nothing is left claiming to be a
    /// snapshot.
    #[test]
    fn a_writer_that_fails_leaves_no_snapshot() {
        struct Refuses {
            after: usize,
            written: usize,
        }
        impl Write for Refuses {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                // Counted only when accepted: adding the refused bytes would
                // let a writer that never wrote anything claim it had.
                if self.written + data.len() > self.after {
                    return Err(std::io::Error::other("the disk said no"));
                }
                self.written += data.len();
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        // Enough to fill the buffer several times over, whatever it is set
        // to: a fixture that never spills cannot test a failure after one.
        let entries: Vec<(Vec<u8>, IndexEntry)> = (0..(STREAM_BUFFER / 8) as u32)
            .map(|i| (format!("key-{i:09}").into_bytes(), entry(1, i * 128)))
            .collect();
        // Refuses only after a buffer has already gone out: a failure at the
        // first byte would say nothing about a partly written file.
        let mut refusing = Refuses {
            after: STREAM_BUFFER,
            written: 0,
        };
        let refused = stream(&mut refusing, 1, 0, 0, &entries);
        assert!(
            refused.is_err(),
            "the writer refused and it was not reported"
        );
        assert_eq!(
            refusing.written, STREAM_BUFFER,
            "a whole buffer has to have been accepted before the refusal, or \
             this proves nothing about a half-written file"
        );

        // And through the file path, with bytes actually on disk before the
        // failure: that is the case a snapshot could be published half
        // written, and the one an open temporary file cannot stand in for.
        let dir = TempDir::new().unwrap();
        let good: Vec<(Vec<u8>, IndexEntry)> = vec![(b"kept".to_vec(), entry(5, 640))];
        write(dir.path(), 5, 640, 11, &good).unwrap();
        let before = std::fs::read(snapshot_path(dir.path())).unwrap();

        {
            let _armed = fail_after::bytes(dir.path(), STREAM_BUFFER);
            assert!(
                write(dir.path(), 1, 0, 0, &entries).is_err(),
                "the write was supposed to fail once it had written a buffer"
            );
        }
        let half = std::fs::metadata(snapshot_tmp_path(dir.path())).map_or(0, |m| m.len());
        assert!(
            half >= STREAM_BUFFER as u64,
            "the temporary file holds {half} bytes: the failure did not come \
             after a real write"
        );
        assert_eq!(
            std::fs::read(snapshot_path(dir.path())).unwrap(),
            before,
            "a half-written snapshot was published over the one already there"
        );
        let back = decode(&before).expect("and it still reads");
        assert_eq!(back.entries.len(), 1);
    }

    fn entry(seg: u16, off: u32) -> IndexEntry {
        IndexEntry {
            fingerprint: off ^ 0xABCD,
            segment_id: seg,
            _pad: 0,
            offset: off,
            size: 128,
        }
    }

    #[test]
    fn test_snapshot_encode_decode_roundtrip() {
        let entries = vec![
            (b"alpha".to_vec(), entry(0, 0)),
            (b"beta".to_vec(), entry(1, 256)),
            (b"".to_vec(), entry(2, 512)),
        ];
        let buf = encode(7, 4096, 9999, &entries);
        let snap = decode(&buf).expect("decode");
        assert_eq!(snap.hwm, 7);
        assert_eq!(snap.max_ts, 9999);
        assert_eq!(snap.entries.len(), 3);
        assert_eq!(snap.entries[0].0, b"alpha");
        assert_eq!(snap.entries[1].1.segment_id, 1);
        assert_eq!(snap.entries[1].1.offset, 256);
    }

    #[test]
    fn test_snapshot_crc_corruption_detected() {
        let entries = vec![(b"k".to_vec(), entry(0, 0))];
        let mut buf = encode(0, 0, 1, &entries);
        buf[HEADER_LEN + 2] ^= 0xFF; // flip a byte inside the payload
        assert!(decode(&buf).is_none(), "corruption must fail the CRC check");
    }

    #[test]
    fn test_snapshot_truncated_returns_none() {
        let entries = vec![(b"k".to_vec(), entry(0, 0))];
        let buf = encode(0, 0, 1, &entries);
        assert!(decode(&buf[..buf.len() / 2]).is_none());
        assert!(decode(&[]).is_none());
        assert!(decode(&[0u8; 8]).is_none());
    }

    #[test]
    fn test_snapshot_bad_magic_returns_none() {
        let mut buf = encode(0, 0, 1, &[(b"k".to_vec(), entry(0, 0))]);
        buf[0] = 0xEE;
        // Recompute the CRC so only the magic is wrong.
        let crc = crc32c(&buf[..buf.len() - 4]);
        let n = buf.len();
        buf[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert!(decode(&buf).is_none(), "bad magic must be rejected");
    }

    #[test]
    fn test_snapshot_earlier_version_is_refused() {
        // A snapshot laid out by another version cannot be read as this one:
        // the fields would land in the wrong places. Refusing it costs one
        // full scan at the first open and loses nothing.
        let mut buf = encode(0, 0, 1, &[(b"k".to_vec(), entry(0, 0))]);
        buf[4] = VERSION - 1;
        let crc = crc32c(&buf[..buf.len() - 4]);
        let n = buf.len();
        buf[n - 4..].copy_from_slice(&crc.to_le_bytes());
        assert!(
            decode(&buf).is_none(),
            "an earlier version must be refused, not read"
        );
    }

    #[test]
    fn test_snapshot_write_read_atomic() {
        let dir = TempDir::new().unwrap();
        let entries = vec![
            (b"one".to_vec(), entry(0, 0)),
            (b"two".to_vec(), entry(0, 128)),
        ];
        write(dir.path(), 3, 8192, 42, &entries).unwrap();
        // The tmp file must not survive a successful write.
        assert!(!snapshot_tmp_path(dir.path()).exists());

        let snap = read(dir.path()).expect("read back");
        assert_eq!(snap.hwm, 3);
        assert_eq!(snap.max_ts, 42);
        assert_eq!(snap.entries.len(), 2);
    }

    #[test]
    fn test_snapshot_read_absent_returns_none() {
        let dir = TempDir::new().unwrap();
        assert!(read(dir.path()).is_none());
    }

    #[test]
    fn test_snapshot_remove() {
        let dir = TempDir::new().unwrap();
        write(dir.path(), 0, 0, 1, &[(b"k".to_vec(), entry(0, 0))]).unwrap();
        assert!(read(dir.path()).is_some());
        remove(dir.path()).unwrap();
        assert!(read(dir.path()).is_none());
        // Removing an absent snapshot is not an error.
        remove(dir.path()).unwrap();
    }
}
