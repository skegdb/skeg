// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Reader of a source store's vector indexes, written against the on-disk
//! formats, sharing no decoder with the engine: what the conversion checks
//! its copy against.
//!
//! Per shard: `vindexes.registry` (`SVI3`, `SVI2`, or the older form with no
//! magic and no tier byte). Per index `vindex-<name>/`: `graph.vmn` (base
//! ids), `vectors.bin` (base rows), `delta.log` (inserts and deletes since
//! the last fold: `SKWL\x03` or `SKWL\x02` framed with a crc32c per record,
//! or the older headerless form). A 0.8 index also has `versions.bin`, a
//! `CURRENT` slot holding its base, and marked `run-*` directories. A 0.7
//! index's `run-*` are not read: 0.7 drops them on open and rebuilds from
//! the log.
//!
//! Two outcomes, never mixed: damage or ambiguity is a [`Defect`]
//! (INCOMPLETE, with location); an I/O error or a file changing while read
//! is an `io::Error` (FAILED). A failed read is never taken for a short
//! file.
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
const REGISTRY_V3_MAGIC: &[u8] = b"SVI3";
const REGISTRY_V4_MAGIC: &[u8] = b"SVI4";
const GRAPH: &str = "graph.vmn";
const VECTORS: &str = "vectors.bin";
const DELTA_LOG: &str = "delta.log";
const CURRENT: &str = "CURRENT";
const VERSIONS: &str = "versions.bin";
const RUN_PREFIX: &str = "run-";
const RUN_OK: &str = "run.ok";
const CATALOG_INTENTS: &str = "catalog-intents";
const CATALOG_INTENTS_MAGIC: &str = "SCI1";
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
const WAL_V3_HEADER: &[u8] = b"SKWL\x03";
const WAL_REF_UNCHANGED: u8 = 0;
const WAL_REF_CLEARED: u8 = 1;
const WAL_REF_BLOB: u8 = 2;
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
    /// An `SVI4` entry whose contract does not decode.
    RegistryBadContract,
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
    /// A V3 log record whose payload reference is of no known kind.
    WalUnknownRef,
    /// A generation-zero (legacy) index in the current layout (a generation
    /// slot or a V3 log): rewritten by a 0.8 build. Not converted as legacy.
    HybridLegacy,
    /// A current index whose layout does not read as one: `CURRENT` naming
    /// no slot, a log that is not V3, a run sequence taken twice.
    CurrentLayout,
    /// `versions.bin` that is not one version per row.
    VersionsMismatch,
    /// A newer layer holding a copy with a strictly lower version than an
    /// older one: the read rule and the fold rule disagree.
    VersionOrder,
    /// An index registered on some shards and on another neither registered
    /// nor present: its rows there are not read by anyone.
    NotOnEveryShard,
    /// A catalogue operation the source left unfinished (`catalog-intents`),
    /// or a file of them that does not read.
    CatalogueIntent,
}

/// What a V3 insert says of its row's payload blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadRef {
    /// Nothing: the blob, if any, is where it was.
    Unchanged,
    /// The row has no payload.
    Cleared,
    /// The payload is the blob at this version's key.
    Blob(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryFormat {
    /// `[u32 count]` then `[u16 nlen][name][u32 dim]`.
    Legacy,
    /// `SVI2`, then as legacy with a tier byte after each dim.
    V2,
    /// `SVI3` (0.8), then as `SVI2` with each entry's generation, sixteen
    /// bytes little-endian, after the tier byte.
    V3,
    /// `SVI4` (0.8.2), then as `SVI3` with each entry's contract after its
    /// generation, or a zero `u16` where none was written.
    V4,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryEntry {
    pub name: String,
    pub dim: u32,
    pub kind: Option<u8>,
    /// Zero for an index registered before generations (and in every
    /// registry older than `SVI3`).
    pub generation: u128,
    /// An `SVI4` entry's contract as the file holds it, length and CRC
    /// checked, not decoded; `None` where none was written.
    pub contract: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registry {
    pub format: RegistryFormat,
    /// The entries decoded; with a defect, not the whole catalog.
    pub entries: Vec<RegistryEntry>,
}

/// A folded segment (the base, or a 0.8 run): each row's id, the bits of its
/// vector, and its version (zero where the segment records none).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub struct Base {
    pub dim: u32,
    pub rows: Vec<(u64, Vec<u32>)>,
    pub versions: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalFormat {
    /// Headerless, no checksum.
    V1,
    /// `SKWL\x02`, a crc32c after each record.
    V2,
    /// `SKWL\x03` (0.8): as V2, each record with its version, an insert
    /// with its payload reference.
    V3,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub enum WalOp {
    Insert { id: u64, vector: Vec<u32> },
    Delete { id: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub struct WalRecord {
    pub offset: u64,
    pub len: u64,
    pub op: WalOp,
    /// Zero in a V1 or V2 log, which records none.
    pub version: u64,
    /// A V3 insert's payload reference; `None` otherwise.
    pub payload_ref: Option<PayloadRef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub struct Wal {
    pub format: WalFormat,
    pub records: Vec<WalRecord>,
    /// `(offset, len)` of an incomplete last record, not among `records`.
    pub torn_tail: Option<(u64, u64)>,
}

/// One index of one shard, as its files hold it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub struct SourceIndex {
    pub shard: usize,
    pub name: String,
    /// Zero for a legacy index.
    pub generation: u128,
    pub base: Base,
    /// A current index's marked runs, by sequence, oldest first.
    pub runs: Vec<(u64, Base)>,
    pub wal: Wal,
}

/// The vector indexes of a source: those read whole, and every defect met.
#[derive(Debug, Default)]
#[cfg(test)]
pub struct VectorSource {
    pub registries: Vec<(usize, Option<Registry>)>,
    /// Filled by [`read_vectors`]; [`visit_vectors`] hands each over instead.
    pub indexes: Vec<SourceIndex>,
    /// Filled by [`read_vectors`]; [`visit_vectors`] hands each over instead.
    pub defects: Vec<Defect>,
}

#[cfg(test)]
impl VectorSource {
    /// Nothing damaged or ambiguous was met.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.defects.is_empty()
    }
}

fn defect(
    file: &Path,
    offset: Option<usize>,
    kind: DefectKind,
    detail: impl Into<String>,
) -> Defect {
    Defect {
        file: file.to_path_buf(),
        offset: offset.map(|o| o as u64),
        kind,
        detail: detail.into(),
    }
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
    let (format, mut pos) = if bytes.starts_with(REGISTRY_V4_MAGIC) {
        (RegistryFormat::V4, REGISTRY_V4_MAGIC.len())
    } else if bytes.starts_with(REGISTRY_V3_MAGIC) {
        (RegistryFormat::V3, REGISTRY_V3_MAGIC.len())
    } else if bytes.starts_with(REGISTRY_V2_MAGIC) {
        (RegistryFormat::V2, REGISTRY_V2_MAGIC.len())
    } else {
        (RegistryFormat::Legacy, 0)
    };
    let mut reg = Registry {
        format,
        entries: Vec::new(),
    };
    let mut defects = Vec::new();
    if bytes.len() < pos + 4 {
        defects.push(defect(
            file,
            Some(pos),
            DefectKind::RegistryTruncated,
            "no entry count",
        ));
        return (reg, defects);
    }
    let count = u32_at(bytes, pos);
    pos += 4;
    let tail = match format {
        RegistryFormat::Legacy => 4,
        RegistryFormat::V2 => 4 + 1,
        RegistryFormat::V3 => 4 + 1 + 16,
        // The contract's first two bytes; the rest is checked as it decodes.
        RegistryFormat::V4 => 4 + 1 + 16 + 2,
    };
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
        let kind = (format != RegistryFormat::Legacy).then(|| {
            pos += 1;
            bytes[pos - 1]
        });
        let generation = if matches!(format, RegistryFormat::V3 | RegistryFormat::V4) {
            let mut g = [0u8; 16];
            g.copy_from_slice(&bytes[pos..pos + 16]);
            pos += 16;
            u128::from_le_bytes(g)
        } else {
            0
        };
        // Checked here on its own terms, not by the engine's decoder: its
        // length (`[u16 len][entries][u32 crc32c]`, at most 512 bytes) and the
        // CRC over the length and the entries. A zero length is no contract.
        let mut contract = None;
        if format == RegistryFormat::V4 {
            let clen = usize::from(u16_at(bytes, pos));
            let total = if clen == 0 { 2 } else { 2 + clen + 4 };
            let whole = (clen == 0 || total <= 512)
                .then(|| bytes.get(pos..pos + total))
                .flatten();
            let sound = whole.is_some_and(|c| {
                clen == 0 || crc32c::crc32c(&c[..2 + clen]).to_le_bytes() == c[2 + clen..]
            });
            if !sound {
                // Its length cannot be trusted, so nothing after it can.
                defects.push(defect(
                    file,
                    Some(pos),
                    DefectKind::RegistryBadContract,
                    format!("entry {n}: a contract of {clen} bytes that is cut, too long or fails its CRC"),
                ));
                return (reg, defects);
            }
            if clen > 0 {
                contract = whole.map(<[u8]>::to_vec);
            }
            pos += total;
        }
        let Ok(name) = std::str::from_utf8(raw) else {
            defects.push(defect(
                file,
                Some(at),
                DefectKind::RegistryNameNotUtf8,
                format!("entry {n}"),
            ));
            continue;
        };
        if !safe_name(name) {
            defects.push(defect(
                file,
                Some(at),
                DefectKind::RegistryNameUnsafe,
                format!("entry {n}: {name:?}"),
            ));
            continue;
        }
        if !seen.insert(name.to_owned()) {
            defects.push(defect(
                file,
                Some(at),
                DefectKind::RegistryDuplicateName,
                name,
            ));
            continue;
        }
        reg.entries.push(RegistryEntry {
            name: name.to_owned(),
            dim,
            kind,
            generation,
            contract,
        });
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
        return Err(defect(
            file,
            Some(0),
            DefectKind::BadHeader,
            "not a version-1 header of this file",
        ));
    }
    let (n, dim) = (u32_at(bytes, 8) as usize, u32_at(bytes, 12) as usize);
    if dim == 0 {
        return Err(defect(file, Some(12), DefectKind::BadHeader, "dim 0"));
    }
    Ok((n, dim))
}

/// The exact length a file must have, `None` if it cannot be computed.
fn exact_len(parts: &[(usize, usize)]) -> Option<usize> {
    parts.iter().try_fold(HEADER_LEN, |acc, (n, each)| {
        n.checked_mul(*each).and_then(|b| acc.checked_add(b))
    })
}

/// The base from its two files: ids from the graph, rows from the vectors,
/// row `i` belonging to id `i`. Both files must be exactly as long as their
/// headers say, agree with each other, and name each id once.
#[cfg(test)]
pub fn decode_base(
    graph_file: &Path,
    graph: &[u8],
    vectors_file: &Path,
    vectors: &[u8],
) -> Result<Base, Defect> {
    let (n, dim) = base_header(graph_file, graph, GRAPH_MAGIC)?;
    let (vn, vdim) = base_header(vectors_file, vectors, VECTORS_MAGIC)?;
    if vdim != dim {
        return Err(defect(
            vectors_file,
            Some(12),
            DefectKind::DimMismatch,
            format!("dim {vdim}, the graph's {dim}"),
        ));
    }
    if vn != n {
        return Err(defect(
            vectors_file,
            Some(8),
            DefectKind::CountMismatch,
            format!("{vn} rows, the graph's {n}"),
        ));
    }
    for (file, len, want) in [
        (graph_file, graph.len(), exact_len(&[(n, 8), (n, NODE_LEN)])),
        (
            vectors_file,
            vectors.len(),
            dim.checked_mul(4).and_then(|row| exact_len(&[(n, row)])),
        ),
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
            return Err(defect(
                graph_file,
                Some(HEADER_LEN + i * 8),
                DefectKind::DuplicateBaseId,
                format!("id {id}"),
            ));
        }
        let at = HEADER_LEN + i * dim * 4;
        rows.push((id, (0..dim).map(|k| u32_at(vectors, at + k * 4)).collect()));
    }
    Ok(Base {
        dim: dim as u32,
        versions: vec![0; rows.len()],
        rows,
    })
}

/// A segment's `versions.bin`: one version per row, in row order; absent,
/// every row is at version zero.
#[cfg(test)]
pub fn with_versions(mut base: Base, file: &Path, bytes: Option<&[u8]>) -> Result<Base, Defect> {
    let Some(bytes) = bytes else { return Ok(base) };
    if Some(bytes.len()) != base.rows.len().checked_mul(8) {
        return Err(defect(
            file,
            None,
            DefectKind::VersionsMismatch,
            format!("{} bytes for {} rows", bytes.len(), base.rows.len()),
        ));
    }
    base.versions = (0..base.rows.len()).map(|i| u64_at(bytes, i * 8)).collect();
    Ok(base)
}

/// The log's records for an index of `dim`. A record cut short at the end
/// is reported, not decoded; any other damage refuses the log.
#[cfg(test)]
pub fn decode_wal(file: &Path, bytes: &[u8], dim: u32) -> Result<Wal, Defect> {
    let (format, mut pos) = if bytes.starts_with(WAL_V3_HEADER) {
        (WalFormat::V3, WAL_V3_HEADER.len())
    } else if bytes.starts_with(WAL_V2_HEADER) {
        (WalFormat::V2, WAL_V2_HEADER.len())
    } else if bytes.starts_with(b"SKWL") || bytes.first().is_some_and(|b| *b > WAL_DELETE) {
        return Err(defect(
            file,
            Some(0),
            DefectKind::WalBadHeader,
            "neither a framed log nor a headerless one",
        ));
    } else {
        (WalFormat::V1, 0)
    };
    let v3 = format == WalFormat::V3;
    // id, then in V3 the version: what both ops start with after the op byte.
    let head = if v3 { 1 + 8 + 8 } else { 1 + 8 };
    let vector = (dim as usize).checked_mul(4);
    let mut wal = Wal {
        format,
        records: Vec::new(),
        torn_tail: None,
    };
    while pos < bytes.len() {
        let left = bytes.len() - pos;
        let body = match bytes[pos] {
            WAL_INSERT => {
                // V3: the payload reference sits between the version and
                // the vector, one byte, or nine for a blob.
                let reference = if !v3 {
                    0
                } else if left <= head {
                    wal.torn_tail = Some((pos as u64, left as u64));
                    break;
                } else {
                    match bytes[pos + head] {
                        WAL_REF_UNCHANGED | WAL_REF_CLEARED => 1,
                        WAL_REF_BLOB => 9,
                        tag => {
                            return Err(defect(
                                file,
                                Some(pos + head),
                                DefectKind::WalUnknownRef,
                                format!("tag {tag}"),
                            ));
                        }
                    }
                };
                vector
                    .and_then(|v| v.checked_add(head + reference))
                    .ok_or_else(|| {
                        defect(file, Some(pos), DefectKind::BadHeader, "dim too large")
                    })?
            }
            WAL_DELETE => head,
            op => {
                return Err(defect(
                    file,
                    Some(pos),
                    DefectKind::WalUnknownOp,
                    format!("op {op}"),
                ));
            }
        };
        let len = body + if format == WalFormat::V1 { 0 } else { CRC_LEN };
        if left < len {
            wal.torn_tail = Some((pos as u64, left as u64));
            break;
        }
        let rec = &bytes[pos..pos + body];
        if format != WalFormat::V1 && crc32c::crc32c(rec) != u32_at(bytes, pos + body) {
            return Err(defect(
                file,
                Some(pos),
                DefectKind::WalChecksum,
                "checksum mismatch",
            ));
        }
        let id = u64_at(rec, 1);
        let version = if v3 { u64_at(rec, 9) } else { 0 };
        let payload_ref = (v3 && rec[0] == WAL_INSERT).then(|| match rec[head] {
            WAL_REF_UNCHANGED => PayloadRef::Unchanged,
            WAL_REF_CLEARED => PayloadRef::Cleared,
            _ => PayloadRef::Blob(u64_at(rec, head + 1)),
        });
        let op = if rec[0] == WAL_INSERT {
            let at = body - dim as usize * 4;
            WalOp::Insert {
                id,
                vector: (0..dim as usize).map(|k| u32_at(rec, at + k * 4)).collect(),
            }
        } else {
            WalOp::Delete { id }
        };
        wal.records.push(WalRecord {
            offset: pos as u64,
            len: len as u64,
            op,
            version,
            payload_ref,
        });
        pos += len;
    }
    Ok(wal)
}

/// In-flight operations in `catalog-intents`, each `op name`: `SCI1`, one
/// `create|drop|alter:<contract> name` line each, then `crc=` and the hex crc32c of those
/// lines. Anything else (bad checksum, a line that is no operation) is a
/// defect.
pub fn decode_intents(file: &Path, bytes: &[u8]) -> Result<Vec<String>, Defect> {
    let bad = |why: &str| {
        defect(
            file,
            None,
            DefectKind::CatalogueIntent,
            format!("does not read: {why}"),
        )
    };
    let text = std::str::from_utf8(bytes).map_err(|_| bad("not UTF-8"))?;
    let body = text
        .strip_prefix(CATALOG_INTENTS_MAGIC)
        .and_then(|r| r.strip_prefix('\n'))
        .ok_or_else(|| bad("no SCI1 header"))?;
    let (body, crc) = body
        .rsplit_once("crc=")
        .ok_or_else(|| bad("no checksum line"))?;
    let crc = crc
        .strip_suffix('\n')
        .ok_or_else(|| bad("the checksum line does not end"))?;
    let want = u32::from_str_radix(crc, 16).map_err(|_| bad("the checksum is not hex"))?;
    if crc32c::crc32c(body.as_bytes()) != want {
        return Err(bad("the checksum does not match"));
    }
    let mut ops = Vec::new();
    for line in body.lines() {
        let (op, name) = line
            .split_once(' ')
            .ok_or_else(|| bad("a line is not an operation and a name"))?;
        let name_ok = !name.is_empty()
            && name.len() <= 255
            && !name.contains("..")
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'));
        if !(matches!(op, "create" | "drop") || op.starts_with("alter:")) || !name_ok {
            return Err(bad(&format!(
                "{line:?} is not an operation on an index name"
            )));
        }
        ops.push(line.to_owned());
    }
    Ok(ops)
}

/// A current index replayed: the live rows with their versions, and every
/// tombstone with its version.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub struct Replayed {
    pub rows: BTreeMap<u64, (Vec<u32>, u64)>,
    pub tombstones: BTreeMap<u64, u64>,
    /// What the log said of the payload of each live row whose copy it
    /// holds: cleared, or a blob at a version. Absent when `Unchanged` or
    /// the copy is a segment's.
    pub refs: BTreeMap<u64, PayloadRef>,
}

/// The 0.8 replay: base, runs oldest first, then the log in order. A record
/// below what its id already knows (any layer or tombstone) is dropped; ties
/// apply. A delete leaves a versioned tombstone whether or not a layer holds
/// the id. A newer layer must not hold a copy older than an earlier one's.
#[cfg(test)]
pub fn replay_versioned(
    file: &Path,
    base: &Base,
    runs: &[(u64, Base)],
    wal: &Wal,
) -> Result<Replayed, Defect> {
    // id -> (vector, version) of the newest layer holding it, and the
    // highest version any layer holds.
    let mut held: BTreeMap<u64, (Vec<u32>, u64)> = BTreeMap::new();
    let mut known: BTreeMap<u64, u64> = BTreeMap::new();
    for (seq, layer) in std::iter::once((None, base)).chain(runs.iter().map(|(s, r)| (Some(*s), r)))
    {
        for ((id, vector), version) in layer.rows.iter().zip(&layer.versions) {
            if known.get(id).is_some_and(|k| *version < *k) {
                return Err(defect(
                    file,
                    None,
                    DefectKind::VersionOrder,
                    format!(
                        "id {id}: run {seq:?} holds version {version} over an older layer's {}",
                        known[id]
                    ),
                ));
            }
            known.insert(*id, *version);
            held.insert(*id, (vector.clone(), *version));
        }
    }
    let mut delta: BTreeMap<u64, (Vec<u32>, u64)> = BTreeMap::new();
    let mut tombstones: BTreeMap<u64, u64> = BTreeMap::new();
    let mut refs: BTreeMap<u64, PayloadRef> = BTreeMap::new();
    for r in &wal.records {
        let (id, v) = match &r.op {
            WalOp::Insert { id, .. } | WalOp::Delete { id } => (*id, r.version),
        };
        let k = [
            known.get(&id),
            delta.get(&id).map(|d| &d.1),
            tombstones.get(&id),
        ]
        .into_iter()
        .flatten()
        .copied()
        .max()
        .unwrap_or(0);
        if v < k {
            continue;
        }
        match &r.op {
            WalOp::Insert { vector, .. } => {
                tombstones.remove(&id);
                delta.insert(id, (vector.clone(), v));
                match r.payload_ref {
                    Some(PayloadRef::Unchanged) | None => refs.remove(&id),
                    Some(reference) => refs.insert(id, reference),
                };
            }
            WalOp::Delete { .. } => {
                delta.remove(&id);
                refs.remove(&id);
                tombstones.insert(id, v);
            }
        }
    }
    let mut rows = held;
    rows.extend(delta);
    rows.retain(|id, _| !tombstones.contains_key(id));
    refs.retain(|id, _| rows.contains_key(id));
    Ok(Replayed {
        rows,
        tombstones,
        refs,
    })
}

/// A semantic router as the routing release kept it beside the shards.
#[derive(Debug, Clone, PartialEq)]
pub struct Router {
    pub k: u32,
    pub dim: u32,
    pub epoch: u64,
    pub centroids: Vec<f32>,
}

/// Router sidecar `router-<name>.bin`: `SKRT`, version 1 (`k`, `dim`, epoch,
/// centroids) or 2 (plus a generation after the epoch), then a crc32c of all
/// before it. Must partition exactly `shards` shards of `dim` vectors.
/// A router's centroids, `k` of `dim` each, and the file length its header
/// implies after a `head`-byte header: counted in `usize`, `None` past it.
fn router_size(k: u32, dim: u32, head: usize) -> Option<(usize, usize)> {
    let centroids = (k as usize).checked_mul(dim as usize)?;
    let len = centroids.checked_mul(4)?.checked_add(head + CRC_LEN)?;
    Some((centroids, len))
}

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
        return Err(bad(
            Some(8),
            format!("k {k} dim {rdim}, the store's {shards} shards of dim {dim}"),
        ));
    }
    let size = router_size(k, rdim, head);
    let want = size.map(|(_, len)| len);
    if want != Some(bytes.len()) {
        return Err(bad(
            None,
            format!("{} bytes, its header implies {want:?}", bytes.len()),
        ));
    }
    let body = bytes.len() - CRC_LEN;
    if crc32c::crc32c(&bytes[..body]) != u32_at(bytes, body) {
        return Err(bad(Some(body), "checksum mismatch".into()));
    }
    let count = size.map_or(0, |(n, _)| n);
    let centroids = (0..count)
        .map(|i| f32::from_bits(u32_at(bytes, head + i * 4)))
        .collect();
    Ok(Router {
        k,
        dim: rdim,
        epoch,
        centroids,
    })
}

/// The router of index `name`, if the source routes it: `Ok(None)` without a
/// sidecar, a defect for one that does not read.
pub(crate) fn read_router(
    locks: &SourceLocks,
    name: &str,
    dim: u32,
) -> io::Result<Option<Result<Router, Defect>>> {
    let rel = PathBuf::from(format!("router-{name}.bin"));
    Ok(read_file(locks, &rel)?.map(|b| decode_router(&rel, &b, locks.shards().len(), dim)))
}

/// The rows live after the log is applied to the base, in order: an insert
/// sets the row, a delete removes it wherever it was.
#[must_use]
#[cfg(test)]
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

/// All of `r`, exactly `len` bytes. A read error is returned as such, never
/// taken for end of file; a file shorter or longer than `len` has changed.
pub(crate) fn read_exactly(mut r: impl Read, len: u64, file: &Path) -> io::Result<Vec<u8>> {
    let changed = |how: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} changed while it was read: {how}", file.display()),
        )
    };
    // Whole file in memory; `stream` and `plan` are the bounded readers.
    let mut buf =
        Vec::with_capacity(usize::try_from(len).map_err(|_| changed("too large to read"))?);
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
/// I/O, or a file changing while read: FAILED. Damage and ambiguity are not
/// errors: see [`VectorSource::defects`].
#[cfg(test)]
pub fn read_vectors(locks: &SourceLocks) -> io::Result<VectorSource> {
    let (mut indexes, mut defects) = (Vec::new(), Vec::new());
    let mut out = visit_vectors(
        locks,
        |index| {
            indexes.push(index);
            Ok(())
        },
        |_| Ok(()),
        |d| defects.push(d),
    )?;
    out.indexes = indexes;
    out.defects = defects;
    Ok(out)
}

/// [`read_vectors`], one index of one shard at a time: each is handed to `f`
/// as it is read and let go before the next, so the most held at once is
/// one index of one shard. `admit` is asked with the index's directory
/// before any of it is read, and what it answers is held until `f` is done
/// with the index. Each defect is handed to `found` as it is found, none
/// kept here.
///
/// # Errors
/// As [`read_vectors`], or `f`'s or `admit`'s.
#[cfg(test)]
pub fn visit_vectors<A>(
    locks: &SourceLocks,
    mut f: impl FnMut(SourceIndex) -> io::Result<()>,
    mut admit: impl FnMut(&Path) -> io::Result<A>,
    mut found: impl FnMut(Defect),
) -> io::Result<VectorSource> {
    let mut out = VectorSource::default();
    for shard in locks.shards() {
        let sdir = PathBuf::from(format!("shard-{shard}"));
        let mut dirs: BTreeMap<OsString, skeg_platform::Kind> = locks
            .root
            .subdir(sdir.as_os_str())?
            .entries()?
            .into_iter()
            .filter(|(name, _)| {
                name.as_encoded_bytes()
                    .starts_with(INDEX_DIR_PREFIX.as_bytes())
            })
            .collect();
        let rel = sdir.join(REGISTRY);
        let registry = read_file(locks, &rel)?.map(|bytes| {
            let (reg, defects) = decode_registry(&rel, &bytes);
            defects.into_iter().for_each(&mut found);
            reg
        });
        for entry in registry.iter().flat_map(|r| &r.entries) {
            let dir_name = OsString::from(format!("{INDEX_DIR_PREFIX}{}", entry.name));
            let idir = sdir.join(&dir_name);
            match dirs.remove(&dir_name) {
                None => found(defect(
                    &rel,
                    None,
                    DefectKind::EntryWithoutDirectory,
                    format!("{} is registered and has no directory", entry.name),
                )),
                Some(skeg_platform::Kind::Dir) => {
                    let held = admit(&idir)?;
                    let mut at = Vec::new();
                    let index = read_index(locks, shard, &idir, entry, &mut at)?;
                    at.into_iter().for_each(&mut found);
                    if let Some(index) = index {
                        f(index)?;
                    }
                    drop(held);
                }
                Some(kind) => found(defect(
                    &idir,
                    None,
                    DefectKind::NotADirectory,
                    format!("{kind:?}"),
                )),
            }
        }
        for (name, kind) in dirs {
            found(defect(
                &sdir.join(&name),
                None,
                if kind == skeg_platform::Kind::Dir {
                    DefectKind::DirectoryWithoutEntry
                } else {
                    DefectKind::NotADirectory
                },
                "no registry entry names it",
            ));
        }
        out.registries.push((shard, registry));
    }
    // One index on every shard: a name registered on some shards and absent
    // (entry and directory) from another has rows no read reaches there. No
    // single shard can report it.
    let names: BTreeSet<&str> = out
        .registries
        .iter()
        .flat_map(|(_, r)| r.iter().flat_map(|r| &r.entries))
        .map(|e| e.name.as_str())
        .collect();
    let n = out.registries.len();
    for name in names {
        let on: Vec<usize> = out
            .registries
            .iter()
            .filter(|(_, r)| {
                r.as_ref()
                    .is_some_and(|r| r.entries.iter().any(|e| e.name == name))
            })
            .map(|(s, _)| *s)
            .collect();
        for (shard, _) in out.registries.iter().filter(|(s, _)| !on.contains(s)) {
            found(defect(
                &PathBuf::from(format!("shard-{shard}")).join(REGISTRY),
                None,
                DefectKind::NotOnEveryShard,
                format!(
                    "index {name} is registered on {} of {n} shards and not on shard-{shard}",
                    on.len()
                ),
            ));
        }
    }
    // A catalogue operation left unfinished: the engine decides it at its
    // next open, by rules of its own; a conversion does not guess.
    let intents = Path::new(CATALOG_INTENTS);
    if let Some(bytes) = read_file(locks, intents)? {
        match decode_intents(intents, &bytes) {
            Ok(pending) => pending.iter().for_each(|op| {
                found(defect(
                    intents,
                    None,
                    DefectKind::CatalogueIntent,
                    format!("an unfinished catalogue operation: {op}"),
                ));
            }),
            Err(d) => found(d),
        }
    }
    Ok(out)
}

/// The entries of the directory at `rel`, beneath the locked root.
#[cfg(test)]
fn entries_at(locks: &SourceLocks, rel: &Path) -> io::Result<Vec<(OsString, skeg_platform::Kind)>> {
    let mut parts = rel.components();
    let first = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "an empty path"))?;
    let mut dir = locks.root.subdir(first.as_os_str())?;
    for part in parts {
        dir = dir.subdir(part.as_os_str())?;
    }
    dir.entries()
}

/// A segment (the base, or a run) in `dir`: its graph, vectors and, if
/// present, versions.
#[cfg(test)]
fn read_segment(
    locks: &SourceLocks,
    dir: &Path,
    defects: &mut Vec<Defect>,
) -> io::Result<Option<Base>> {
    let (gp, vp, sp) = (dir.join(GRAPH), dir.join(VECTORS), dir.join(VERSIONS));
    let mut files = Vec::with_capacity(2);
    for p in [&gp, &vp] {
        if let Some(b) = read_file(locks, p)? {
            files.push(b)
        } else {
            defects.push(defect(
                p,
                None,
                DefectKind::MissingFile,
                "a segment always has it",
            ));
            return Ok(None);
        }
    }
    let (graph, vectors) = (&files[0], &files[1]);
    let versions = read_file(locks, &sp)?;
    match decode_base(&gp, graph, &vp, vectors)
        .and_then(|b| with_versions(b, &sp, versions.as_deref()))
    {
        Ok(b) => Ok(Some(b)),
        Err(d) => {
            defects.push(d);
            Ok(None)
        }
    }
}

#[cfg(test)]
fn read_index(
    locks: &SourceLocks,
    shard: usize,
    dir: &Path,
    entry: &RegistryEntry,
    defects: &mut Vec<Defect>,
) -> io::Result<Option<SourceIndex>> {
    let wp = dir.join(DELTA_LOG);
    let Some(log) = read_file(locks, &wp)? else {
        defects.push(defect(
            &wp,
            None,
            DefectKind::MissingFile,
            "an index always has it",
        ));
        return Ok(None);
    };
    let current = read_file(locks, &dir.join(CURRENT))?;
    let v3 = log.starts_with(WAL_V3_HEADER);
    if entry.generation == 0 && (current.is_some() || v3) {
        defects.push(defect(
            dir,
            None,
            DefectKind::HybridLegacy,
            format!(
                "legacy index {} (generation zero) is in the current layout ({}): a 0.8 build rewrote it",
                entry.name,
                if current.is_some() { "a generation slot" } else { "a V3 log" }
            ),
        ));
        return Ok(None);
    }
    // The live base: a current index's slot, or the directory itself.
    let base_dir = match &current {
        None => dir.to_path_buf(),
        Some(b) => {
            if let Ok(slot @ ("0" | "1")) = std::str::from_utf8(b).map(str::trim) {
                dir.join(format!("g{slot}"))
            } else {
                defects.push(defect(
                    &dir.join(CURRENT),
                    Some(0),
                    DefectKind::CurrentLayout,
                    "names no slot",
                ));
                return Ok(None);
            }
        }
    };
    if entry.generation != 0 && !v3 {
        defects.push(defect(
            &wp,
            Some(0),
            DefectKind::CurrentLayout,
            "a current index's log is not V3",
        ));
        return Ok(None);
    }
    let Some(base) = read_segment(locks, &base_dir, defects)? else {
        return Ok(None);
    };
    if base.dim != entry.dim {
        defects.push(defect(
            &base_dir.join(GRAPH),
            Some(12),
            DefectKind::DimMismatch,
            format!("dim {}, the registry's {}", base.dim, entry.dim),
        ));
        return Ok(None);
    }
    // Runs: served only when marked, newer by sequence.
    let mut runs: Vec<(u64, Base)> = Vec::new();
    if entry.generation != 0 {
        let mut seqs: BTreeMap<u64, OsString> = BTreeMap::new();
        for (name, kind) in entries_at(locks, dir)? {
            let Some(seq) = name
                .to_str()
                .and_then(|n| n.strip_prefix(RUN_PREFIX))
                .and_then(|n| n.parse::<u64>().ok())
            else {
                continue;
            };
            if kind != skeg_platform::Kind::Dir
                || read_file(locks, &dir.join(&name).join(RUN_OK))?.is_none()
            {
                continue;
            }
            if let Some(other) = seqs.insert(seq, name.clone()) {
                defects.push(defect(
                    dir,
                    None,
                    DefectKind::CurrentLayout,
                    format!("runs {other:?} and {name:?} are both sequence {seq}"),
                ));
                return Ok(None);
            }
        }
        for (seq, name) in seqs {
            let Some(run) = read_segment(locks, &dir.join(name), defects)? else {
                return Ok(None);
            };
            if run.dim != base.dim {
                defects.push(defect(
                    dir,
                    None,
                    DefectKind::DimMismatch,
                    format!("run {seq} has dim {}", run.dim),
                ));
                return Ok(None);
            }
            runs.push((seq, run));
        }
    }
    let wal = match decode_wal(&wp, &log, base.dim) {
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
    Ok(Some(SourceIndex {
        shard,
        name: entry.name.clone(),
        generation: entry.generation,
        base,
        runs,
        wal,
    }))
}

#[path = "source072_stream.rs"]
pub(crate) mod stream;

#[path = "source072_plan.rs"]
pub(crate) mod plan;

#[cfg(test)]
#[path = "source072_tests.rs"]
mod tests;
