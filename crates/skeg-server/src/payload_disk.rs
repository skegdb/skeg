// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The payload index's id lists, on disk.
//!
//! # Why
//!
//! Held entirely in memory the payload index cost 235 bytes per vector on a
//! real corpus whose payloads are 103 bytes of text, and 178 of those were the
//! posting sets: many small `BTreeSet`s, mostly node overhead. Encoded sorted
//! and delta-varint the same ids take 12,2 bytes per vector, and read through a
//! mapping they are resident only while something is touching them.
//!
//! # Shape
//!
//! The directory (which fields exist, which values, and where each id list
//! lives) stays in memory as a `BTreeMap`, so range queries keep the ordering
//! semantics of the in-memory index by construction rather than by a binary
//! format reimplementing `Ord`. An ordering bug in a filter returns the wrong
//! rows and says nothing, so it is not a thing to reinvent for a few bytes.
//!
//! The id lists, which are the weight, live in the file.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use crate::payload::Value;

/// `"SPIX"`, payload index.
const MAGIC: u32 = 0x5350_4958;
/// V2 stamps the vindex GENERATION beside the log position.
///
/// The stamp says which log this file describes; it does not say which INDEX.
/// A `vindex-<name>/` directory is removed with its index, so a stale file
/// normally cannot outlive its incarnation - but a drop that fails partway
/// leaves the directory, and the next index of the same name would then find a
/// file whose ids belong to the dead one. The generation is the thing the two
/// do not share.
///
/// A V1 file is REFUSED, not upgraded: it names no generation, so there is no
/// answer to the question it is being asked. The caller rebuilds from the log,
/// which is always correct.
const VERSION: u32 = 2;
/// magic + version + hwm + `hwm_offset` + `n_ids` + `body_len` + crc32c(body)
/// + generation.
const HEADER: usize = 4 + 4 + 8 + 8 + 8 + 8 + 4 + 16;

/// File name inside a `vindex-<name>/` directory.
pub const FILE: &str = "payload.idx";

/// Per-entry overheads for `directory_heap_bytes`'s two nested `BTreeMap`s,
/// shared with [`estimate_directory_heap_bytes`] so the parsed and pre-parse
/// figures never drift into two formulas.
///
/// Sized at the WORST per-entry cost a `BTreeMap` reaches, not its
/// asymptote. A node holds up to 11 entries, so the ratio of allocated
/// nodes to entries peaks immediately after the first split - at 12 entries
/// there are three node allocations (a root and two half-filled leaves) for
/// twelve entries, and the per-entry cost is roughly 1,7x what it settles
/// to by 100 entries. Measured across 1..50,000 entries on this platform's
/// allocator, the per-entry maxima are 150,8 (outer) and 100,0 (inner),
/// both at exactly 12 entries; these carry a small margin over that.
///
/// The consequence is deliberate: a large, well-packed directory is charged
/// about 1,7x what it really occupies. That is the price of a bound that
/// holds at EVERY size rather than at the sizes a fixture happened to
/// probe - the shortfall this replaces was 45.346 bytes past the chunk
/// slack at 4.600 fields, and grew with the corpus. A figure tuned to the
/// asymptote is not an upper bound, it is an average with a name.
const FIELD_OVERHEAD: u64 = 160;
const VALUE_OVERHEAD: u64 = 104;
/// A `BTreeMap<String, BTreeMap<Value, Span>>` node's own allocation,
/// measured with a single entry in it: below 12 entries no split has
/// happened yet, so one node's cost is the whole cost and the per-entry
/// rate above undercounts it. See [`crate::payload::node_floored`].
const FIELD_NODE_FLOOR: u64 = 552;
/// The inner `BTreeMap<Value, Span>`'s own allocation, single entry -
/// smaller than `FIELD_NODE_FLOOR` because `Span` is `Copy` and inline,
/// unlike the `BTreeSet` `PayloadIndex`'s own inner map holds.
const VALUE_NODE_FLOOR: u64 = 368;

/// [`DiskPostings::directory_heap_bytes`] for a directory described by its
/// fields, each with its name's length and its values: what one parsed or
/// built from them costs, by the same formula.
pub(crate) fn directory_heap_bound<'a, V: ExactSizeIterator<Item = &'a Value>>(
    fields: impl Iterator<Item = (usize, V)>,
) -> u64 {
    let (mut n_fields, mut total) = (0u64, 0u64);
    for (name_len, values) in fields {
        n_fields += 1;
        let n_values = values.len() as u64;
        let value_text = values
            .map(|value| match value {
                Value::Int(_) => 8,
                Value::Keyword(s) => s.len() as u64,
            })
            .fold(0, u64::saturating_add);
        total = total
            .saturating_add(name_len as u64)
            .saturating_add(value_text)
            .saturating_add(crate::payload::node_floored(
                n_values,
                VALUE_OVERHEAD,
                VALUE_NODE_FLOOR,
            ));
    }
    total.saturating_add(crate::payload::node_floored(
        n_fields,
        FIELD_OVERHEAD,
        FIELD_NODE_FLOOR,
    ))
}

/// The V2 directory stores every on-disk span and text length as a `u32`.
/// Refuse rather than truncate: a final posting list has no following entry
/// whose offset check would catch it, so its length could wrap after 4 GiB
/// and publish a file whose directory describes different bytes from the
/// body.
fn u32_len(len: usize, what: &str) -> std::io::Result<u32> {
    u32::try_from(len)
        .map_err(|_| std::io::Error::other(format!("payload index {what} exceeds 4 GiB")))
}

/// Decode one varint at `p`, advancing it. `None` on a truncated or
/// overlong encoding rather than a panic: the bytes come off disk.
fn get_varint(buf: &[u8], p: &mut usize) -> Option<u64> {
    let (mut v, mut s) = (0u64, 0u32);
    loop {
        let b = *buf.get(*p)?;
        *p += 1;
        v |= u64::from(b & 0x7f) << s;
        if b < 0x80 {
            return Some(v);
        }
        s += 7;
        if s > 63 {
            return None;
        }
    }
}

/// Where one id list lives in the postings block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub off: u32,
    pub len: u32,
}

/// The in-memory half: what exists and where to find it.
pub type Directory = BTreeMap<String, BTreeMap<Value, Span>>;

/// Serialise a directory and its id lists.
///
/// `lists` yields `(field, value, sorted ids)`. Ids must be sorted: the
/// encoding is a delta chain and the reader hands them straight to a planner
/// that assumes sorted input. The lists are held for the call; a caller that
/// must not hold them all at once streams them through [`write_streamed`].
///
/// # Errors
///
/// Returns an error if the file cannot be written, synced or renamed.
pub fn write<'a, I>(
    dir: &Path,
    stamp: (u64, u64),
    generation: u128,
    all_ids: &[u64],
    lists: I,
) -> std::io::Result<()>
where
    I: Iterator<Item = (&'a str, &'a Value, &'a [u64])>,
{
    let lists: Vec<_> = lists.collect();
    let longest = lists.iter().map(|(_, _, ids)| ids.len()).max().unwrap_or(0);
    write_streamed(
        dir,
        stamp,
        generation,
        all_ids,
        || lists.iter().map(|(f, v, _)| (*f, *v)),
        |i, _, _, out| out.extend_from_slice(lists[i].2),
        Vec::with_capacity(longest),
    )
}

/// What [`write_streamed`] itself holds while it writes, beside the
/// directory and the one list it is handed at a time: its write buffer.
pub const WRITE_BUFFER: usize = 64 << 10;

/// Serialise the lists `keys` names, each one asked of `fill` when it is
/// written and let go before the next: `fill(i, field, value, ids)` appends
/// the `i`-th key's sorted ids to `ids`, the caller's buffer, cleared between
/// keys and never grown here. Each list is asked twice, once to size it
/// and once to write it, so `keys` and `fill` must answer the same both
/// times. A key whose list is empty is left out.
///
/// Nothing but the directory and [`WRITE_BUFFER`] is allocated here: the
/// body is written in order (directory, all ids, postings) and its checksum
/// carried along, the header written last. The file is written beside the
/// one it replaces and renamed over it only once complete; on any failure the
/// partial file is removed and the previous one is left as it was.
///
/// # Errors
///
/// Returns an error if the file cannot be written, synced or renamed.
pub fn write_streamed<'a, K, I, F>(
    dir: &Path,
    stamp: (u64, u64),
    generation: u128,
    all_ids: &[u64],
    keys: K,
    mut fill: F,
    mut ids: Vec<u64>,
) -> std::io::Result<()>
where
    K: Fn() -> I,
    I: Iterator<Item = (&'a str, &'a Value)>,
    F: FnMut(usize, &str, &Value, &mut Vec<u64>),
{
    // First pass: each list's encoded length, so the directory - written
    // first - knows where every list will be.
    let mut directory: Directory = BTreeMap::new();
    let mut off = 0usize;
    for (i, (field, value)) in keys().enumerate() {
        ids.clear();
        fill(i, field, value, &mut ids);
        if ids.is_empty() {
            continue;
        }
        debug_assert!(
            ids.windows(2).all(|w| w[0] < w[1]),
            "id list must be sorted"
        );
        let len = encoded_len(&ids);
        directory.entry(field.to_owned()).or_default().insert(
            value.clone(),
            Span {
                off: u32_len(off, "postings")?,
                len: u32_len(len, "posting list")?,
            },
        );
        off = off
            .checked_add(len)
            .ok_or_else(|| std::io::Error::other("payload index postings overflow"))?;
    }
    u32_len(off, "postings")?;

    std::fs::create_dir_all(dir)?;
    let path = dir.join(FILE);
    let tmp = path.with_extension("idx.tmp");
    let written = (|| {
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).truncate(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut body = Body {
            w: std::io::BufWriter::with_capacity(WRITE_BUFFER, opts.open(&tmp)?),
            crc: 0,
            len: 0,
        };
        // The header's place; it is written once the checksum is known.
        body.w.write_all(&[0u8; HEADER])?;
        body.put(&u32_len(directory.len(), "directory")?.to_le_bytes())?;
        for (field, values) in &directory {
            body.put(&u32_len(field.len(), "field name")?.to_le_bytes())?;
            body.put(field.as_bytes())?;
            body.put(&u32_len(values.len(), "field values")?.to_le_bytes())?;
            for (value, span) in values {
                match value {
                    Value::Int(n) => {
                        body.put(&[0])?;
                        body.put(&n.to_le_bytes())?;
                    }
                    Value::Keyword(s) => {
                        body.put(&[1])?;
                        body.put(&u32_len(s.len(), "keyword")?.to_le_bytes())?;
                        body.put(s.as_bytes())?;
                    }
                }
                body.put(&span.off.to_le_bytes())?;
                body.put(&span.len.to_le_bytes())?;
            }
        }
        let dir_len = body.len;
        for id in all_ids {
            body.put(&id.to_le_bytes())?;
        }
        // Second pass: the lists, in the order the first one placed them.
        let postings_at = body.len;
        for (i, (field, value)) in keys().enumerate() {
            ids.clear();
            fill(i, field, value, &mut ids);
            if ids.is_empty() {
                continue;
            }
            let mut buf = [0u8; 10];
            let n = put_varint_into(ids.len() as u64, &mut buf);
            body.put(&buf[..n])?;
            let mut prev = 0u64;
            for &id in &ids {
                let n = put_varint_into(id - prev, &mut buf);
                body.put(&buf[..n])?;
                prev = id;
            }
        }
        if body.len - postings_at != off {
            return Err(std::io::Error::other(
                "payload index lists changed between the two passes",
            ));
        }
        let mut head = [0u8; HEADER];
        head[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        head[4..8].copy_from_slice(&VERSION.to_le_bytes());
        head[8..16].copy_from_slice(&stamp.0.to_le_bytes());
        head[16..24].copy_from_slice(&stamp.1.to_le_bytes());
        head[24..32].copy_from_slice(&(all_ids.len() as u64).to_le_bytes());
        head[32..40].copy_from_slice(&(dir_len as u64).to_le_bytes());
        head[40..44].copy_from_slice(&body.crc.to_le_bytes());
        head[44..60].copy_from_slice(&generation.to_le_bytes());
        let mut f = body
            .w
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        use std::io::Seek;
        f.seek(std::io::SeekFrom::Start(0))?;
        f.write_all(&head)?;
        f.sync_all()
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, &path)?;
    skeg_platform::sync_dir(dir)?;
    // Durable first - synced, renamed, the writing handle dropped above -
    // and only then hand the pages back. A fold asks to admit its candidate
    // moments after this returns, against a governor that counts page cache
    // because the kernel guarantees nothing about reclaiming it; these bytes
    // are the ones it has just finished needing. Advice, not a guarantee:
    // nothing downstream may assume it worked (see `release_page_cache`),
    // and a kernel that declines simply leaves the cache as it was.
    skeg_platform::release_page_cache(&path)
}

/// The body being written, and its checksum and length so far.
struct Body {
    w: std::io::BufWriter<std::fs::File>,
    crc: u32,
    len: usize,
}

impl Body {
    fn put(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.crc = crc32c::crc32c_append(self.crc, bytes);
        self.len += bytes.len();
        self.w.write_all(bytes)
    }
}

/// A sorted list's encoded length: its count, then its deltas, as varints.
fn encoded_len(ids: &[u64]) -> usize {
    let mut buf = [0u8; 10];
    let mut prev = 0u64;
    ids.iter()
        .fold(put_varint_into(ids.len() as u64, &mut buf), |n, &id| {
            let d = id - prev;
            prev = id;
            n + put_varint_into(d, &mut buf)
        })
}

/// `v` as a varint into `buf`; its length.
fn put_varint_into(mut v: u64, buf: &mut [u8; 10]) -> usize {
    let mut n = 0;
    while v >= 0x80 {
        buf[n] = (v as u8) | 0x80;
        v >>= 7;
        n += 1;
    }
    buf[n] = v as u8;
    n + 1
}

#[cfg(test)]
thread_local! {
    /// Test probe: while a governor is watched on this thread, what it held
    /// at each `DiskPostings` freed here.
    pub(crate) static FREED_POSTINGS: std::cell::RefCell<Option<(std::sync::Arc<crate::memory::MemoryGovernor>, Vec<u64>)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
impl Drop for DiskPostings {
    fn drop(&mut self) {
        FREED_POSTINGS.with(|w| {
            if let Some((governor, held)) = w.borrow_mut().as_mut() {
                held.push(governor.reserved_bytes());
            }
        });
    }
}

/// The id lists of one vindex, read back.
///
/// `all_ids` and the postings come from a read-only mapping of the file, not
/// a heap copy: `parsed.len()` bytes were once `body_len` bytes on the heap
/// for every open, and this is the whole reason the format moved out of
/// memory in the first place. Only the directory - a real `BTreeMap`, needed
/// for its ordering, not its bytes - still lives on the heap.
pub struct DiskPostings {
    directory: Directory,
    /// The whole file, header included: mapping from an offset needs a
    /// platform primitive this crate does not have, and slicing the header
    /// off a full-file map costs nothing a second syscall would not also
    /// cost.
    mapped: skeg_platform::MappedFile,
    ids_at: usize,
    n_ids: usize,
    postings_at: usize,
    /// [`Self::directory_heap_bytes`], walked once at open: the directory
    /// never changes after it.
    directory_heap: u64,
}

/// The three header fields `open` needs before it looks at the body, and
/// `peek_dir_len` needs and nothing more: shared so the two never validate
/// magic, version, stamp and generation differently.
struct Header {
    n_ids: usize,
    dir_len: usize,
    expected_crc: u32,
}

/// Validate the header against `stamp` and `generation`, and read out what
/// bounds the body: `None` for absent, wrong magic or version, a different
/// stamp, or a file written by another incarnation of the name. Does not
/// touch the body - the CRC and the directory's own well-formedness are
/// `open`'s to check, not this.
fn read_header(
    mapped: &skeg_platform::MappedFile,
    stamp: (u64, u64),
    generation: u128,
) -> Option<Header> {
    let head = mapped.get(..HEADER)?;
    let u32_at = |o: usize| u32::from_le_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]]);
    let u64_at = |o: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&head[o..o + 8]);
        u64::from_le_bytes(b)
    };
    if u32_at(0) != MAGIC || u32_at(4) != VERSION {
        return None;
    }
    if (u64_at(8), u64_at(16)) != stamp {
        return None;
    }
    let stamped_generation = {
        let mut b = [0u8; 16];
        b.copy_from_slice(&head[44..60]);
        u128::from_le_bytes(b)
    };
    if stamped_generation != generation {
        return None;
    }
    Some(Header {
        n_ids: usize::try_from(u64_at(24)).ok()?,
        dir_len: usize::try_from(u64_at(32)).ok()?,
        expected_crc: u32_at(40),
    })
}

impl DiskPostings {
    /// A safe, allocation-free upper bound on `directory_heap_bytes()`,
    /// computed BEFORE `open` builds the real thing: checked only against
    /// the header (magic, version, stamp, generation), not the body's CRC
    /// or the directory's own well-formedness, which `open` still checks in
    /// full when it is actually called.
    ///
    /// `dir_len` alone is not the answer here, even though `open` slices
    /// the body to exactly that many bytes before parsing it. That bounds
    /// the RAW BYTES, not what parsing them allocates: 4,000 short field
    /// names measured 118,894 bytes serialized and 1,861,034 parsed -
    /// `BTreeMap` node overhead does not shrink just because the text
    /// inside each node is short. This walks the same bytes
    /// `parse_directory` does - skipping field and value text with slice
    /// bounds instead of copying it into `String`s and `BTreeMap`s - and
    /// folds the walk through the SAME per-collection floor
    /// `directory_heap_bytes` reports after the real parse, via the
    /// shared constants above, so the two cannot drift into two formulas.
    #[must_use]
    pub fn peek_directory_heap_bytes(
        dir: &Path,
        stamp: (u64, u64),
        generation: u128,
    ) -> Option<u64> {
        let mapped = skeg_platform::MappedFile::open(&dir.join(FILE)).ok()?;
        let header = read_header(&mapped, stamp, generation)?;
        let body = mapped.get(HEADER..)?;
        estimate_directory_heap_bytes(body, header.dir_len)
    }

    /// Open the file if it exists, is intact, and carries `stamp` AND
    /// `generation`.
    ///
    /// Returns `None` for anything else: absent, wrong magic or version, a
    /// different stamp, a file written by another incarnation of the name, a
    /// failed checksum, or a directory that does not parse. The caller then
    /// builds the index from the log, which is always correct.
    ///
    /// Every length and offset below is read off the file before this
    /// returns `Some`, so nothing published can later index past the
    /// mapping: `body()` is bounds-checked once here, not on every access.
    #[must_use]
    pub fn open(dir: &Path, stamp: (u64, u64), generation: u128) -> Option<Self> {
        let mapped = skeg_platform::MappedFile::open(&dir.join(FILE)).ok()?;
        let Header {
            n_ids,
            dir_len,
            expected_crc,
        } = read_header(&mapped, stamp, generation)?;

        let body = mapped.get(HEADER..)?;
        if crc32c::crc32c(body) != expected_crc {
            return None;
        }
        let ids_bytes = n_ids.checked_mul(8)?;
        if dir_len.checked_add(ids_bytes)? > body.len() {
            return None;
        }
        let directory = parse_directory(&body[..dir_len])?;
        let postings_at = dir_len + ids_bytes;
        if !spans_fit(&directory, body.len() - postings_at) {
            return None;
        }
        #[cfg(test)]
        crate::payload::ACCOUNTING_WORK.with(|w| {
            let walked = directory.len()
                + directory
                    .values()
                    .map(std::collections::BTreeMap::len)
                    .sum::<usize>();
            let (calls, units) = w.get();
            w.set((calls, units + walked as u64));
        });
        let directory_heap =
            directory_heap_bound(directory.iter().map(|(f, vs)| (f.len(), vs.keys())));
        Some(Self {
            directory,
            directory_heap,
            ids_at: dir_len,
            n_ids,
            postings_at,
            mapped,
        })
    }

    /// The body, past the header: what every offset stored in the directory
    /// and computed by `open` is relative to.
    fn body(&self) -> &[u8] {
        &self.mapped[HEADER..]
    }

    /// What the file contains: fields, their values, and where each id list is.
    #[must_use]
    pub fn directory(&self) -> &Directory {
        &self.directory
    }

    /// The whole mapped file's length: the ceiling on what `all_ids` and the
    /// postings occupy, since both are windows into it rather than separate
    /// allocations.
    #[must_use]
    pub fn mapped_len(&self) -> u64 {
        self.mapped.len() as u64
    }

    /// A conservative estimate of what the parsed directory costs on the
    /// heap: the field and keyword text, plus [`node_floored`]'s
    /// per-collection correction for the two nested `BTreeMap`s - a node
    /// this sparse costs a whole node's allocation regardless of how few
    /// entries fill it, which a plain per-entry share undercounts by close
    /// to an order of magnitude (measured: 913 real bytes for one field
    /// with one value, reported 121 before this fix). Over-estimates
    /// rather than under for a well-populated directory too - the guidance
    /// this exists under is "documented and tested", not "exact" - but is
    /// no longer wrong in the direction that matters.
    #[must_use]
    pub fn directory_heap_bytes(&self) -> u64 {
        self.directory_heap
    }

    /// The directory's cost walked again, for the tests checking the kept one.
    #[cfg(test)]
    pub(crate) fn directory_heap_walked(&self) -> u64 {
        directory_heap_bound(self.directory.iter().map(|(f, vs)| (f.len(), vs.keys())))
    }

    /// The ids of one `(field, value)` pair, sorted. Empty when absent.
    #[must_use]
    pub fn postings(&self, field: &str, value: &Value) -> Vec<u64> {
        self.directory
            .get(field)
            .and_then(|vs| vs.get(value))
            .map(|s| self.decode(*s))
            .unwrap_or_default()
    }

    /// Every id with any value for `field`, sorted.
    #[must_use]
    pub fn field_ids(&self, field: &str) -> Vec<u64> {
        let mut out = Vec::new();
        if let Some(vs) = self.directory.get(field) {
            for span in vs.values() {
                out.extend(self.decode(*span));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Ids whose `field` value lies within the bounds, sorted.
    #[must_use]
    pub fn range_ids(
        &self,
        field: &str,
        lo: &std::ops::Bound<Value>,
        hi: &std::ops::Bound<Value>,
    ) -> Vec<u64> {
        let mut out = Vec::new();
        if let Some(vs) = self.directory.get(field) {
            for (_, span) in vs.range((lo.as_ref(), hi.as_ref())) {
                out.extend(self.decode(*span));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Every id the file covers, sorted.
    pub fn all_ids(&self) -> impl Iterator<Item = u64> + '_ {
        (0..self.n_ids).map(move |i| {
            let o = self.ids_at + i * 8;
            let mut b = [0u8; 8];
            b.copy_from_slice(&self.body()[o..o + 8]);
            u64::from_le_bytes(b)
        })
    }

    /// Number of ids the file covers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n_ids
    }

    /// Whether the file covers no ids at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n_ids == 0
    }

    fn decode(&self, span: Span) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.span_count(span));
        self.decode_into(span, &mut out);
        out
    }

    /// The ids a list says it holds, capped at the ids the file covers: its
    /// count is a length field off disk.
    fn span_count(&self, span: Span) -> usize {
        let start = self.postings_at + span.off as usize;
        let body = self.body();
        let Some(buf) = body.get(start..(start + span.len as usize).min(body.len())) else {
            return 0;
        };
        get_varint(buf, &mut 0)
            .and_then(|c| usize::try_from(c).ok())
            .map_or(0, |c| c.min(self.n_ids))
    }

    fn decode_into(&self, span: Span, out: &mut Vec<u64>) {
        let start = self.postings_at + span.off as usize;
        let end = start + span.len as usize;
        let body = self.body();
        if end > body.len() {
            return;
        }
        let buf = &body[start..end];
        let mut p = 0usize;
        let Some(count) = get_varint(buf, &mut p) else {
            return;
        };
        // The count is a length field off disk. It cannot exceed the ids the
        // file claims to cover, and the decode below stops at the span anyway.
        let Ok(count) = usize::try_from(count) else {
            return;
        };
        let mut cur = 0u64;
        for _ in 0..count.min(self.n_ids) {
            let Some(d) = get_varint(buf, &mut p) else {
                return;
            };
            cur = cur.saturating_add(d);
            out.push(cur);
        }
    }

    /// How many ids `(field, value)`'s list holds, at most; zero when absent.
    #[must_use]
    pub fn postings_len(&self, field: &str, value: &Value) -> usize {
        self.directory
            .get(field)
            .and_then(|vs| vs.get(value))
            .map_or(0, |s| self.span_count(*s))
    }

    /// [`Self::postings`] appended to `out`, which allocates nothing while
    /// `out` has room for [`Self::postings_len`] more.
    pub fn postings_into(&self, field: &str, value: &Value, out: &mut Vec<u64>) {
        if let Some(s) = self.directory.get(field).and_then(|vs| vs.get(value)) {
            self.decode_into(*s, out);
        }
    }
}

fn parse_directory(buf: &[u8]) -> Option<Directory> {
    let mut p = 0usize;
    let take = |n: usize, p: &mut usize| -> Option<&[u8]> {
        let s = buf.get(*p..*p + n)?;
        *p += n;
        Some(s)
    };
    let n_fields = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?) as usize;
    let mut out: Directory = BTreeMap::new();
    for _ in 0..n_fields {
        let flen = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?) as usize;
        let field = std::str::from_utf8(take(flen, &mut p)?).ok()?.to_owned();
        let n_vals = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?) as usize;
        let mut values = BTreeMap::new();
        for _ in 0..n_vals {
            let tag = take(1, &mut p)?[0];
            let value = match tag {
                0 => Value::Int(i64::from_le_bytes(take(8, &mut p)?.try_into().ok()?)),
                1 => {
                    let slen = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?) as usize;
                    Value::Keyword(std::str::from_utf8(take(slen, &mut p)?).ok()?.to_owned())
                }
                _ => return None,
            };
            let off = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?);
            let len = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?);
            values.insert(value, Span { off, len });
        }
        out.insert(field, values);
    }
    Some(out)
}

/// [`parse_directory`]'s walk, without building a single `String` or
/// `BTreeMap`: same field count, same per-field value count, same text
/// lengths skipped over with slice bounds instead of copied - so this can
/// never read past `dir_len` any more than `parse_directory` itself can,
/// and costs nothing on the heap regardless of how large the directory it
/// is walking turns out to be. `None` on anything `parse_directory` would
/// also refuse: a length that runs past `body`, or an unknown value tag.
fn estimate_directory_heap_bytes(body: &[u8], dir_len: usize) -> Option<u64> {
    let buf = body.get(..dir_len)?;
    let mut p = 0usize;
    let take = |n: usize, p: &mut usize| -> Option<&[u8]> {
        let s = buf.get(*p..*p + n)?;
        *p += n;
        Some(s)
    };
    let n_fields = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?) as usize;
    let mut total = 0u64;
    for _ in 0..n_fields {
        let flen = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?) as usize;
        take(flen, &mut p)?;
        let n_vals = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?) as usize;
        let mut value_text = 0u64;
        for _ in 0..n_vals {
            let tag = take(1, &mut p)?[0];
            let vlen = match tag {
                0 => {
                    take(8, &mut p)?;
                    8u64
                }
                1 => {
                    let slen = u32::from_le_bytes(take(4, &mut p)?.try_into().ok()?) as usize;
                    take(slen, &mut p)?;
                    slen as u64
                }
                _ => return None,
            };
            take(8, &mut p)?; // off + len
            value_text = value_text.saturating_add(vlen);
        }
        let values_structural =
            crate::payload::node_floored(n_vals as u64, VALUE_OVERHEAD, VALUE_NODE_FLOOR);
        total = total
            .saturating_add(flen as u64)
            .saturating_add(value_text)
            .saturating_add(values_structural);
    }
    let fields_structural =
        crate::payload::node_floored(n_fields as u64, FIELD_OVERHEAD, FIELD_NODE_FLOOR);
    Some(total.saturating_add(fields_structural))
}

/// A directory is untrusted until every span is contained in the postings
/// suffix. `open` validates this once, so `decode` never turns an impossible
/// V2 directory into a silently-empty filter later in a query.
fn spans_fit(directory: &Directory, postings_len: usize) -> bool {
    directory
        .values()
        .flat_map(|values| values.values())
        .all(|span| {
            (span.off as usize)
                .checked_add(span.len as usize)
                .is_some_and(|end| end <= postings_len)
        })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{Directory, DiskPostings, Span, Value, spans_fit, u32_len, write};
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};

    const STAMP: (u64, u64) = (7, 0);
    const GEN: u128 = 0xabc;

    /// A write that fails once its file is open leaves the previous file
    /// whole and readable, and no partial one beside it.
    #[test]
    fn a_failed_write_keeps_the_previous_file_and_removes_its_own() {
        let dir = tempfile::TempDir::new().unwrap();
        let v = Value::Int(1);
        write(
            dir.path(),
            STAMP,
            GEN,
            &[1, 2],
            std::iter::once(("f", &v, &[1u64, 2][..])),
        )
        .unwrap();
        let before = std::fs::read(dir.path().join(super::FILE)).unwrap();
        // A list that answers differently the second time it is asked: the
        // write finds out only after the body is under way.
        let mut asked = 0;
        let failed = super::write_streamed(
            dir.path(),
            (8, 0),
            GEN,
            &[1, 2, 3],
            || std::iter::once(("f", &v)),
            |_, _, _, ids| {
                asked += 1;
                ids.extend(if asked == 1 {
                    &[1u64, 2][..]
                } else {
                    &[1u64, 2, 3][..]
                });
            },
            Vec::with_capacity(3),
        );
        assert!(
            failed.is_err(),
            "lists that changed between the passes were written"
        );
        assert_eq!(
            std::fs::read(dir.path().join(super::FILE)).unwrap(),
            before,
            "the previous file was touched"
        );
        assert!(
            !dir.path().join("payload.idx.tmp").exists(),
            "the partial file was left behind"
        );
        let disk =
            DiskPostings::open(dir.path(), STAMP, GEN).expect("the previous file no longer opens");
        assert_eq!(disk.postings("f", &v), vec![1, 2]);
    }

    #[test]
    fn v2_length_fields_refuse_values_that_would_truncate() {
        assert_eq!(u32_len(u32::MAX as usize, "test").unwrap(), u32::MAX);
        #[cfg(target_pointer_width = "64")]
        assert!(
            u32_len(u32::MAX as usize + 1, "test").is_err(),
            "a V2 u32 field must refuse, never truncate"
        );
    }

    #[test]
    fn directory_spans_must_stay_inside_the_postings_suffix() {
        let mut values = BTreeMap::new();
        values.insert(Value::Keyword("ok".into()), Span { off: 4, len: 6 });
        let directory = Directory::from([("tag".into(), values)]);
        assert!(spans_fit(&directory, 10));
        assert!(
            !spans_fit(&directory, 9),
            "a span past the suffix must reject the file at open"
        );
    }

    /// A postings file large enough that heap-vs-mapped is not noise: many
    /// ids, several fields, several values per field, so the body is well
    /// past what a stray small allocation could account for.
    fn write_large(dir: &std::path::Path, n: u64) {
        let all_ids: Vec<u64> = (0..n).collect();
        let mut owned: Vec<(String, Value, Vec<u64>)> = Vec::new();
        for field in ["license", "task"] {
            for bucket in 0u64..8 {
                let ids: Vec<u64> = all_ids
                    .iter()
                    .copied()
                    .filter(|id| id % 8 == bucket)
                    .collect();
                owned.push((field.to_owned(), Value::Int(bucket as i64), ids));
            }
        }
        let lists = owned
            .iter()
            .map(|(f, v, ids)| (f.as_str(), v, ids.as_slice()));
        write(dir, STAMP, GEN, &all_ids, lists).unwrap();
    }

    /// Was RED against `read_to_end`: opening a large file grew live heap
    /// bytes by roughly the file's own body length. The directory - a real
    /// `BTreeMap`, deliberately still on the heap - is the only heap growth
    /// `open` should cause; `all_ids` and the postings must come from the
    /// mapping, not a copy of it.
    #[test]
    fn opening_a_large_file_does_not_copy_its_body_onto_the_heap() {
        let tmp = tempfile::TempDir::new().unwrap();
        write_large(tmp.path(), 20_000);
        let file_len = std::fs::metadata(tmp.path().join(super::FILE))
            .unwrap()
            .len() as isize;

        let before = live_bytes();
        reset_peak();
        let postings = DiskPostings::open(tmp.path(), STAMP, GEN).expect("file opens");
        let grew = live_bytes() - before;
        let peaked = peak_bytes() - before;

        assert!(
            grew < file_len / 4,
            "open() grew live heap by {grew} bytes opening a {file_len}-byte              file - the body is still being copied onto the heap"
        );
        assert!(
            peaked < file_len / 4,
            "open() peaked at {peaked} bytes opening a {file_len}-byte file,              even if none of it stayed live - a transient full copy is not              the fix either"
        );
        assert!(!postings.is_empty());
    }

    /// The write side of `opening_a_large_file_does_not_copy_its_body_onto_
    /// the_heap`: a fold persists its file at the moment the payload it is
    /// folding is still fully resident and the candidate it is about to parse
    /// still has to be admitted, so a transient second copy of the whole
    /// serialized index is taken from exactly the budget the fold then needs.
    /// It showed up as a fold refused for want of room at 256 MiB while the
    /// write's own buffers still held ~80 MB.
    #[test]
    fn writing_a_large_file_does_not_hold_two_copies_of_its_body() {
        let tmp = tempfile::TempDir::new().unwrap();
        let n = 20_000u64;
        let all_ids: Vec<u64> = (0..n).collect();
        // One long keyword per id: the body is dominated by text this write
        // has to serialize, which is the shape a real payload corpus has.
        let owned: Vec<(String, Value, Vec<u64>)> = all_ids
            .iter()
            .map(|id| {
                (
                    "tag".to_owned(),
                    Value::Keyword(format!("{id:08x}{}", "x".repeat(256))),
                    vec![*id],
                )
            })
            .collect();
        let before = live_bytes();
        reset_peak();
        write(
            tmp.path(),
            STAMP,
            GEN,
            &all_ids,
            owned
                .iter()
                .map(|(f, v, ids)| (f.as_str(), v, ids.as_slice())),
        )
        .unwrap();
        let peaked = (peak_bytes() - before) as u64;
        let file_len = std::fs::metadata(tmp.path().join(super::FILE))
            .unwrap()
            .len();
        assert!(
            file_len > 4 * 1024 * 1024,
            "fixture must be large: {file_len}"
        );
        // The honest cost is one serialized copy plus the directory being
        // serialized - so that is what the bound is written against, rather
        // than a round multiple of the file that would pass or fail on how
        // text-heavy the fixture happens to be. `directory_heap_bytes` is
        // itself a conservative over-estimate, which only makes this
        // generous; what it still catches is a SECOND full copy of the body,
        // which is a whole `file_len` step.
        let directory = DiskPostings::open(tmp.path(), STAMP, GEN)
            .expect("the file just written must open")
            .directory_heap_bytes();
        let honest = file_len + directory;
        assert!(
            peaked < honest,
            "write peaked at {peaked} bytes for a {file_len}-byte file whose \
             directory costs {directory}: it is still holding a second copy \
             of the body"
        );
    }

    /// A flat vindex has no directory of its own on disk - nothing else
    /// ever creates one (a disk/Vamana backend's graph files do, which is
    /// why this went unnoticed) - so the fold's first write into
    /// `vindex-<name>/` must create it, not assume a caller already did.
    #[test]
    fn write_creates_the_vindex_directory_when_nothing_else_has() {
        let tmp = tempfile::TempDir::new().unwrap();
        let vdir = tmp.path().join("vindex-gate");
        assert!(
            !vdir.exists(),
            "the fixture must start without the directory"
        );
        let all_ids = [1u64, 2, 3];
        let values = BTreeMap::from([(Value::Keyword("v".into()), vec![1u64, 2, 3])]);
        write(
            &vdir,
            STAMP,
            GEN,
            &all_ids,
            values.iter().map(|(v, ids)| ("tag", v, ids.as_slice())),
        )
        .expect("write must create its own directory rather than fail with ENOENT");
        assert!(vdir.join(super::FILE).is_file());
    }

    /// The header's two gates are independent, and this is the stamp's.
    ///
    /// The generation says WHICH INDEX the file belongs to; the stamp says
    /// which log position it describes. A file left over from the same
    /// incarnation but an older position is the dangerous shape the
    /// generation cannot catch: same index, postings that predate writes the
    /// log already carries. Checked on its own, with the generation held
    /// fixed, so removing the stamp comparison cannot hide behind the
    /// generation one.
    #[test]
    fn a_file_is_refused_under_a_log_position_it_does_not_describe() {
        let tmp = tempfile::TempDir::new().unwrap();
        let vdir = tmp.path().join("vindex-stamp");
        let all_ids = [1u64, 2, 3];
        let values = BTreeMap::from([(Value::Keyword("v".into()), vec![1u64, 2, 3])]);
        write(
            &vdir,
            STAMP,
            GEN,
            &all_ids,
            values.iter().map(|(v, ids)| ("tag", v, ids.as_slice())),
        )
        .expect("write");

        assert!(
            DiskPostings::open(&vdir, STAMP, GEN).is_some(),
            "the file must open at the position it was written for, or a \
             refusal below would prove nothing"
        );
        // Same index, same file, a log that has moved on. Both halves of the
        // stamp are tried: a comparison of only one would pass the other.
        let (hwm, offset) = STAMP;
        for moved in [(hwm, offset + 1), (hwm + 1, offset)] {
            assert!(
                DiskPostings::open(&vdir, moved, GEN).is_none(),
                "a file describing {STAMP:?} was accepted for {moved:?}"
            );
        }
    }

    /// `mapped_len` is the whole file, and `directory_heap_bytes` grows with
    /// the field/value text, not with how many ids each posting holds - the
    /// directory's cost is what it NAMES, the postings' cost is mapped and
    /// counted separately.
    #[test]
    fn mapped_len_and_directory_heap_track_what_they_should() {
        let tmp = tempfile::TempDir::new().unwrap();
        write_large(tmp.path(), 5_000);
        let file_len = std::fs::metadata(tmp.path().join(super::FILE))
            .unwrap()
            .len();
        let small = DiskPostings::open(tmp.path(), STAMP, GEN).unwrap();
        assert_eq!(small.mapped_len(), file_len);
        let small_dir_bytes = small.directory_heap_bytes();
        assert!(small_dir_bytes > 0);

        // Same two fields and eight buckets, ten times the ids: the
        // directory names the same shape, so its heap cost should not have
        // grown much, while the file (postings-dominated) did.
        write_large(tmp.path(), 50_000);
        let big = DiskPostings::open(tmp.path(), STAMP, GEN).unwrap();
        assert!(
            big.mapped_len() > file_len * 5,
            "ten times the ids should roughly scale the file"
        );
        assert_eq!(
            big.directory_heap_bytes(),
            small_dir_bytes,
            "the directory names fields and values, not ids - its cost \
             should not move with the id count"
        );
    }
}
