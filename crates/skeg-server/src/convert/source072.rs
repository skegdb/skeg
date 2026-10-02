//! A reader of a 0.7 store's vector indexes, written against the on-disk
//! formats and sharing no decoder with the engine: what the conversion
//! checks its copy against.
//!
//! Per shard: `vindexes.registry` (`SVI2`, or the older form without a
//! magic and without a tier byte), and per index `vindex-<name>/` with
//! `graph.vmn` (the base's ids), `vectors.bin` (the base's rows) and
//! `delta.log` (inserts and deletes since the last fold: framed `SKWL\x02`
//! with a crc32c per record, or the older headerless form without one).
//! Flushed `run-*` directories are not read: 0.7 drops them on open and
//! rebuilds them from the log.
//!
//! Two outcomes, never mixed: damage or ambiguity in the source is a
//! [`Defect`] (the conversion is INCOMPLETE and says where); an I/O error,
//! or a file that changes while it is read, is an `io::Error` (FAILED). A
//! read that fails is never taken for a short file.
//!
//! Decoding and replay are separate: [`decode_wal`] says which records the
//! log holds, [`replay`] what they leave.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use super::SourceLocks;

const REGISTRY: &str = "vindexes.registry";
const REGISTRY_V2_MAGIC: &[u8] = b"SVI2";
const GRAPH: &str = "graph.vmn";
const VECTORS: &str = "vectors.bin";
const DELTA_LOG: &str = "delta.log";
const INDEX_DIR_PREFIX: &str = "vindex-";
/// Both base files start with a 64-byte header: magic, version, count, dim.
const HEADER_LEN: usize = 64;
const GRAPH_MAGIC: u32 = u32::from_le_bytes(*b"GVMN");
const VECTORS_MAGIC: u32 = u32::from_le_bytes(*b"VBIN");
const FORMAT_VERSION: u32 = 1;
/// A graph node: its degree, then 64 neighbour slots.
const NODE_LEN: usize = 4 + 64 * 4;
/// The framed log's header; the older log has none.
pub const WAL_V2_HEADER: &[u8] = b"SKWL\x02";
const WAL_INSERT: u8 = 0;
const WAL_DELETE: u8 = 1;
const CRC_LEN: usize = 4;
/// A file name is at most 255 bytes; the directory adds its prefix.
const NAME_MAX: usize = 255 - INDEX_DIR_PREFIX.len();

/// What is wrong with the source, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Defect {
    /// Relative to the store's root.
    pub file: PathBuf,
    pub offset: Option<u64>,
    pub kind: DefectKind,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefectKind {
    /// The registry ends inside an entry; the entries before it are kept.
    RegistryTruncated,
    /// Bytes after the last entry the registry counts.
    RegistryTrailingBytes,
    RegistryNameNotUtf8,
    /// A name that would not name one directory beneath the shard.
    RegistryNameUnsafe,
    RegistryDuplicateName,
    /// Registered, and no directory holds it: possibly an index lost.
    EntryWithoutDirectory,
    /// A directory no entry names: an index no 0.7 server would serve.
    DirectoryWithoutEntry,
    /// `vindex-*` that is not a plain directory.
    NotADirectory,
    MissingFile,
    BadHeader,
    /// The two base files, or the registry and the base, disagree on dim.
    DimMismatch,
    /// `graph.vmn` and `vectors.bin` disagree on the row count.
    CountMismatch,
    /// A file longer or shorter than its header says.
    SizeMismatch,
    DuplicateBaseId,
    WalBadHeader,
    WalUnknownOp,
    WalChecksum,
    /// The log ends inside a record: 0.7 replays the records before it.
    WalTornTail,
    /// A router sidecar that does not read as one for its index.
    RouterDamaged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryFormat {
    /// `[u32 count]` then `[u16 nlen][name][u32 dim]`.
    Legacy,
    /// `SVI2`, then as legacy with a tier byte after each dim.
    V2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryEntry {
    pub name: String,
    pub dim: u32,
    pub kind: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registry {
    pub format: RegistryFormat,
    /// The entries decoded; with a defect, not the whole catalog.
    pub entries: Vec<RegistryEntry>,
}

/// The folded base: each row's id and the bits of its vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Base {
    pub dim: u32,
    pub rows: Vec<(u64, Vec<u32>)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalFormat {
    /// Headerless, no checksum.
    V1,
    /// `SKWL\x02`, a crc32c after each record.
    V2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalOp {
    Insert { id: u64, vector: Vec<u32> },
    Delete { id: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecord {
    pub offset: u64,
    pub len: u64,
    pub op: WalOp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wal {
    pub format: WalFormat,
    pub records: Vec<WalRecord>,
    /// `(offset, len)` of an incomplete last record, not among `records`.
    pub torn_tail: Option<(u64, u64)>,
}

/// One index of one shard, as its files hold it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceIndex {
    pub shard: usize,
    pub name: String,
    pub base: Base,
    pub wal: Wal,
}

/// The vector indexes of a source: those read whole, and every defect met.
#[derive(Debug, Default)]
pub struct VectorSource {
    pub registries: Vec<(usize, Option<Registry>)>,
    pub indexes: Vec<SourceIndex>,
    pub defects: Vec<Defect>,
}

impl VectorSource {
    /// Nothing damaged or ambiguous was met.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.defects.is_empty()
    }
}

fn defect(file: &Path, offset: Option<usize>, kind: DefectKind, detail: impl Into<String>) -> Defect {
    Defect { file: file.to_path_buf(), offset: offset.map(|o| o as u64), kind, detail: detail.into() }
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("eight bytes"))
}

/// A name that names exactly one directory beneath a shard: no separator,
/// no NUL, no control character, short enough to be a file name.
fn safe_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= NAME_MAX && !name.chars().any(|c| c == '/' || c.is_control())
}

/// The registry's entries, and what is wrong with it. Counts are never
/// trusted for an allocation; every length is checked against the bytes.
#[must_use]
pub fn decode_registry(file: &Path, bytes: &[u8]) -> (Registry, Vec<Defect>) {
    let (format, mut pos) = if bytes.starts_with(REGISTRY_V2_MAGIC) {
        (RegistryFormat::V2, REGISTRY_V2_MAGIC.len())
    } else {
        (RegistryFormat::Legacy, 0)
    };
    let mut reg = Registry { format, entries: Vec::new() };
    let mut defects = Vec::new();
    if bytes.len() < pos + 4 {
        defects.push(defect(file, Some(pos), DefectKind::RegistryTruncated, "no entry count"));
        return (reg, defects);
    }
    let count = u32_at(bytes, pos);
    pos += 4;
    let tail = 4 + usize::from(format == RegistryFormat::V2);
    let mut seen = BTreeSet::new();
    for n in 0..count {
        let at = pos;
        let fits = |need: usize| pos.checked_add(need).is_some_and(|end| end <= bytes.len());
        if !fits(2) || !fits(2 + usize::from(u16_at(bytes, pos)) + tail) {
            defects.push(defect(
                file,
                Some(at),
                DefectKind::RegistryTruncated,
                format!("entry {n} of {count} does not fit in the file"),
            ));
            return (reg, defects);
        }
        let nlen = usize::from(u16_at(bytes, pos));
        let raw = &bytes[pos + 2..pos + 2 + nlen];
        pos += 2 + nlen;
        let dim = u32_at(bytes, pos);
        pos += 4;
        let kind = (format == RegistryFormat::V2).then(|| {
            pos += 1;
            bytes[pos - 1]
        });
        let Ok(name) = std::str::from_utf8(raw) else {
            defects.push(defect(file, Some(at), DefectKind::RegistryNameNotUtf8, format!("entry {n}")));
            continue;
        };
        if !safe_name(name) {
            defects.push(defect(file, Some(at), DefectKind::RegistryNameUnsafe, format!("entry {n}: {name:?}")));
            continue;
        }
        if !seen.insert(name.to_owned()) {
            defects.push(defect(file, Some(at), DefectKind::RegistryDuplicateName, name));
            continue;
        }
        reg.entries.push(RegistryEntry { name: name.to_owned(), dim, kind });
    }
    if pos < bytes.len() {
        defects.push(defect(
            file,
            Some(pos),
            DefectKind::RegistryTrailingBytes,
            format!("{} bytes after the last entry", bytes.len() - pos),
        ));
    }
    (reg, defects)
}

/// `(count, dim)` from a base file's header.
fn base_header(file: &Path, bytes: &[u8], magic: u32) -> Result<(usize, usize), Defect> {
    if bytes.len() < HEADER_LEN || u32_at(bytes, 0) != magic || u32_at(bytes, 4) != FORMAT_VERSION {
        return Err(defect(file, Some(0), DefectKind::BadHeader, "not a version-1 header of this file"));
    }
    let (n, dim) = (u32_at(bytes, 8) as usize, u32_at(bytes, 12) as usize);
    if dim == 0 {
        return Err(defect(file, Some(12), DefectKind::BadHeader, "dim 0"));
    }
    Ok((n, dim))
}

/// The exact length a file must have, `None` if it cannot be computed.
fn exact_len(parts: &[(usize, usize)]) -> Option<usize> {
    parts.iter().try_fold(HEADER_LEN, |acc, (n, each)| n.checked_mul(*each).and_then(|b| acc.checked_add(b)))
}

/// The base from its two files: ids from the graph, rows from the vectors,
/// row `i` belonging to id `i`. Both files must be exactly as long as their
/// headers say, agree with each other, and name each id once.
pub fn decode_base(graph_file: &Path, graph: &[u8], vectors_file: &Path, vectors: &[u8]) -> Result<Base, Defect> {
    let (n, dim) = base_header(graph_file, graph, GRAPH_MAGIC)?;
    let (vn, vdim) = base_header(vectors_file, vectors, VECTORS_MAGIC)?;
    if vdim != dim {
        return Err(defect(vectors_file, Some(12), DefectKind::DimMismatch, format!("dim {vdim}, the graph's {dim}")));
    }
    if vn != n {
        return Err(defect(vectors_file, Some(8), DefectKind::CountMismatch, format!("{vn} rows, the graph's {n}")));
    }
    for (file, len, want) in [
        (graph_file, graph.len(), exact_len(&[(n, 8), (n, NODE_LEN)])),
        (vectors_file, vectors.len(), dim.checked_mul(4).and_then(|row| exact_len(&[(n, row)]))),
    ] {
        if want != Some(len) {
            return Err(defect(
                file,
                None,
                DefectKind::SizeMismatch,
                format!("{len} bytes, its header implies {want:?}"),
            ));
        }
    }
    let mut seen = BTreeSet::new();
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let id = u64_at(graph, HEADER_LEN + i * 8);
        if !seen.insert(id) {
            return Err(defect(graph_file, Some(HEADER_LEN + i * 8), DefectKind::DuplicateBaseId, format!("id {id}")));
        }
        let at = HEADER_LEN + i * dim * 4;
        rows.push((id, (0..dim).map(|k| u32_at(vectors, at + k * 4)).collect()));
    }
    Ok(Base { dim: dim as u32, rows })
}

/// The log's records for an index of `dim`. A record cut short at the end
/// is reported, not decoded; any other damage refuses the log.
pub fn decode_wal(file: &Path, bytes: &[u8], dim: u32) -> Result<Wal, Defect> {
    let (format, mut pos) = if bytes.starts_with(WAL_V2_HEADER) {
        (WalFormat::V2, WAL_V2_HEADER.len())
    } else if bytes.starts_with(b"SKWL") || bytes.first().is_some_and(|b| *b > WAL_DELETE) {
        return Err(defect(file, Some(0), DefectKind::WalBadHeader, "neither a framed log nor a headerless one"));
    } else {
        (WalFormat::V1, 0)
    };
    let insert_body = (dim as usize).checked_mul(4).and_then(|v| v.checked_add(9));
    let mut wal = Wal { format, records: Vec::new(), torn_tail: None };
    while pos < bytes.len() {
        let body = match bytes[pos] {
            WAL_INSERT => insert_body.ok_or_else(|| defect(file, Some(pos), DefectKind::BadHeader, "dim too large"))?,
            WAL_DELETE => 9,
            op => return Err(defect(file, Some(pos), DefectKind::WalUnknownOp, format!("op {op}"))),
        };
        let len = body + if format == WalFormat::V2 { CRC_LEN } else { 0 };
        let left = bytes.len() - pos;
        if left < len {
            wal.torn_tail = Some((pos as u64, left as u64));
            break;
        }
        let rec = &bytes[pos..pos + body];
        if format == WalFormat::V2 && crc32c::crc32c(rec) != u32_at(bytes, pos + body) {
            return Err(defect(file, Some(pos), DefectKind::WalChecksum, "checksum mismatch"));
        }
        let id = u64_at(rec, 1);
        let op = if rec[0] == WAL_INSERT {
            WalOp::Insert { id, vector: (0..dim as usize).map(|k| u32_at(rec, 9 + k * 4)).collect() }
        } else {
            WalOp::Delete { id }
        };
        wal.records.push(WalRecord { offset: pos as u64, len: len as u64, op });
        pos += len;
    }
    Ok(wal)
}

/// A semantic router as the routing release kept it beside the shards.
#[derive(Debug, Clone, PartialEq)]
pub struct Router {
    pub k: u32,
    pub dim: u32,
    pub epoch: u64,
    pub centroids: Vec<f32>,
}

/// The router sidecar `router-<name>.bin`: `SKRT`, version 1 (`k`, `dim`,
/// epoch, centroids) or 2 (the same with a generation after the epoch), a
/// crc32c of everything before it. It must partition exactly `shards` shards
/// of vectors of `dim`.
pub fn decode_router(file: &Path, bytes: &[u8], shards: usize, dim: u32) -> Result<Router, Defect> {
    let bad = |at: Option<usize>, why: String| defect(file, at, DefectKind::RouterDamaged, why);
    if bytes.len() < 24 || &bytes[..4] != b"SKRT" {
        return Err(bad(Some(0), "not a router".into()));
    }
    let head = match u32_at(bytes, 4) {
        1 => 24,
        2 => 40,
        v => return Err(bad(Some(4), format!("version {v}"))),
    };
    let (k, rdim, epoch) = (u32_at(bytes, 8), u32_at(bytes, 12), u64_at(bytes, 16));
    if k as usize != shards || rdim != dim {
        return Err(bad(Some(8), format!("k {k} dim {rdim}, the store's {shards} shards of dim {dim}")));
    }
    let want = (k as usize).checked_mul(rdim as usize).and_then(|n| n.checked_mul(4)).and_then(|n| n.checked_add(head + CRC_LEN));
    if want != Some(bytes.len()) {
        return Err(bad(None, format!("{} bytes, its header implies {want:?}", bytes.len())));
    }
    let body = bytes.len() - CRC_LEN;
    if crc32c::crc32c(&bytes[..body]) != u32_at(bytes, body) {
        return Err(bad(Some(body), "checksum mismatch".into()));
    }
    let centroids = (0..(k * rdim) as usize).map(|i| f32::from_bits(u32_at(bytes, head + i * 4))).collect();
    Ok(Router { k, dim: rdim, epoch, centroids })
}

/// The router of index `name`, if the source routes it: `Ok(None)` without a
/// sidecar, a defect for one that does not read.
pub(crate) fn read_router(locks: &SourceLocks, name: &str, dim: u32) -> io::Result<Option<Result<Router, Defect>>> {
    let rel = PathBuf::from(format!("router-{name}.bin"));
    Ok(read_file(locks, &rel)?.map(|b| decode_router(&rel, &b, locks.shards().len(), dim)))
}

/// The rows live after the log is applied to the base, in order: an insert
/// sets the row, a delete removes it wherever it was.
#[must_use]
pub fn replay(base: &[(u64, Vec<u32>)], wal: &Wal) -> BTreeMap<u64, Vec<u32>> {
    let mut rows: BTreeMap<u64, Vec<u32>> = base.iter().cloned().collect();
    for r in &wal.records {
        match &r.op {
            WalOp::Insert { id, vector } => rows.insert(*id, vector.clone()),
            WalOp::Delete { id } => rows.remove(id),
        };
    }
    rows
}

/// All of `r`, which must be exactly `len` bytes: an error from the read is
/// returned as such, never taken for the end of the file, and a file that
/// is shorter or longer than its size when opened has changed.
pub(crate) fn read_exactly(mut r: impl Read, len: u64, file: &Path) -> io::Result<Vec<u8>> {
    let changed = |how: &str| {
        io::Error::new(io::ErrorKind::InvalidData, format!("{} changed while it was read: {how}", file.display()))
    };
    // ponytail: the whole file in memory; stream the rows when a source's
    // largest vectors.bin outgrows the memory a conversion may take.
    let mut buf = Vec::with_capacity(usize::try_from(len).map_err(|_| changed("too large to read"))?);
    r.by_ref().take(len).read_to_end(&mut buf)?;
    if buf.len() as u64 != len {
        return Err(changed("shorter than its size"));
    }
    let mut one = [0u8; 1];
    loop {
        match r.read(&mut one) {
            Ok(0) => return Ok(buf),
            Ok(_) => return Err(changed("longer than its size")),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// The file at `rel`, whole; `None` if it does not exist.
fn read_file(locks: &SourceLocks, rel: &Path) -> io::Result<Option<Vec<u8>>> {
    let f = match locks.open(rel) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let len = f.metadata()?.len();
    read_exactly(f, len, rel).map(Some)
}

/// Every vector index of the source held by `locks`.
///
/// # Errors
///
/// An I/O error, or a file that changes while it is read: the conversion
/// FAILED. Damage and ambiguity are not errors: they are in
/// [`VectorSource::defects`].
pub fn read_vectors(locks: &SourceLocks) -> io::Result<VectorSource> {
    let mut out = VectorSource::default();
    for shard in locks.shards() {
        let sdir = PathBuf::from(format!("shard-{shard}"));
        let mut dirs: BTreeMap<OsString, skeg_platform::Kind> = locks
            .root
            .subdir(sdir.as_os_str())?
            .entries()?
            .into_iter()
            .filter(|(name, _)| name.as_encoded_bytes().starts_with(INDEX_DIR_PREFIX.as_bytes()))
            .collect();
        let rel = sdir.join(REGISTRY);
        let registry = read_file(locks, &rel)?.map(|bytes| {
            let (reg, defects) = decode_registry(&rel, &bytes);
            out.defects.extend(defects);
            reg
        });
        for entry in registry.iter().flat_map(|r| &r.entries) {
            let dir_name = OsString::from(format!("{INDEX_DIR_PREFIX}{}", entry.name));
            let idir = sdir.join(&dir_name);
            match dirs.remove(&dir_name) {
                None => out.defects.push(defect(
                    &rel,
                    None,
                    DefectKind::EntryWithoutDirectory,
                    format!("{} is registered and has no directory", entry.name),
                )),
                Some(skeg_platform::Kind::Dir) => {
                    if let Some(index) = read_index(locks, shard, &idir, entry, &mut out.defects)? {
                        out.indexes.push(index);
                    }
                }
                Some(kind) => out.defects.push(defect(&idir, None, DefectKind::NotADirectory, format!("{kind:?}"))),
            }
        }
        for (name, kind) in dirs {
            out.defects.push(defect(
                &sdir.join(&name),
                None,
                if kind == skeg_platform::Kind::Dir { DefectKind::DirectoryWithoutEntry } else { DefectKind::NotADirectory },
                "no registry entry names it",
            ));
        }
        out.registries.push((shard, registry));
    }
    Ok(out)
}

fn read_index(
    locks: &SourceLocks,
    shard: usize,
    dir: &Path,
    entry: &RegistryEntry,
    defects: &mut Vec<Defect>,
) -> io::Result<Option<SourceIndex>> {
    let (gp, vp, wp) = (dir.join(GRAPH), dir.join(VECTORS), dir.join(DELTA_LOG));
    let mut files = Vec::with_capacity(3);
    for p in [&gp, &vp, &wp] {
        match read_file(locks, p)? {
            Some(b) => files.push(b),
            None => {
                defects.push(defect(p, None, DefectKind::MissingFile, "an index always has it"));
                return Ok(None);
            }
        }
    }
    let base = match decode_base(&gp, &files[0], &vp, &files[1]) {
        Ok(b) => b,
        Err(d) => {
            defects.push(d);
            return Ok(None);
        }
    };
    if base.dim != entry.dim {
        defects.push(defect(
            &gp,
            Some(12),
            DefectKind::DimMismatch,
            format!("dim {}, the registry's {}", base.dim, entry.dim),
        ));
        return Ok(None);
    }
    let wal = match decode_wal(&wp, &files[2], base.dim) {
        Ok(w) => w,
        Err(d) => {
            defects.push(d);
            return Ok(None);
        }
    };
    if let Some((at, len)) = wal.torn_tail {
        defects.push(Defect {
            file: wp.clone(),
            offset: Some(at),
            kind: DefectKind::WalTornTail,
            detail: format!("{len} bytes of an incomplete record"),
        });
    }
    Ok(Some(SourceIndex { shard, name: entry.name.clone(), base, wal }))
}

#[cfg(test)]
#[path = "source072_tests.rs"]
mod tests;
