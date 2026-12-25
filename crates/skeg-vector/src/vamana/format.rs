// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Every file a segment owns: the graph, the vectors, the tier and its cache,
//! the versions, the attributes - with the magics and headers that identify
//! them.
//!
//! Extracted from `vamana.rs` unchanged. What lives here is the on-disk
//! contract: a change to any constant below is a format change.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::{QuantKind, Space};

use super::{VamanaIndex, advise_sequential_file, base_dir, read_u32};

pub(super) const GRAPH_FILE: &str = "graph.vmn";

/// Persisted quantised tier. Without it, opening an index streams all of
/// `vectors.bin` (f32) and rebuilds the tier every time: measured at ~16 s per
/// index for 223k x 1024 vectors, 914 MB read to produce ~26 MB of codes, and
/// over three minutes projected at 3M. That cost would be paid on every
/// restart, crash recovery and deploy, which is exactly when a service can
/// least afford it. The codes are deterministic from the parent index (fixed
/// rotation seed), so they are written once and reloaded.
pub(super) const TIER_CACHE_FILE: &str = "tier.cache.bin";

/// Header: magic, version, n, dim, tier tag, source len, source mtime.
/// Size alone is not enough: two indexes with the same n/dim produce caches of
/// the same length, so a stale or foreign file would be trusted.
const TIER_CACHE_MAGIC: u32 = 0x5449_4552; // "TIER"

const TIER_CACHE_VERSION: u32 = 1;

pub(super) const TIER_CACHE_HEADER: usize = 4 + 4 + 4 + 4 + 4 + 8 + 8;

/// Read a tier cache whose fingerprint matches this index, or `None`.
///
/// The file is untrusted: every field is length-checked before use, so a
/// truncated, foreign or crafted cache returns `None` and the caller rebuilds.
/// Never panics, never trusts.
pub(super) fn read_tier_cache(
    path: &Path,
    n: u32,
    dim: usize,
    tier_tag: u32,
    src_len: u64,
    src_mtime: u64,
) -> Option<Vec<u8>> {
    let buf = std::fs::read(path).ok()?;
    if buf.len() < TIER_CACHE_HEADER {
        return None;
    }
    if read_u32(&buf, 0) != TIER_CACHE_MAGIC || read_u32(&buf, 4) != TIER_CACHE_VERSION {
        return None;
    }
    if read_u32(&buf, 8) != n || read_u32(&buf, 12) as usize != dim {
        return None;
    }
    if read_u32(&buf, 16) != tier_tag {
        return None;
    }
    let len = u64::from_le_bytes(buf.get(20..28)?.try_into().ok()?);
    let mtime = u64::from_le_bytes(buf.get(28..36)?.try_into().ok()?);
    // vectors.bin changed under us (a consolidate rewrites it): the codes no
    // longer describe the vectors, and length alone would not catch it.
    if len != src_len || mtime != src_mtime {
        return None;
    }
    Some(buf[TIER_CACHE_HEADER..].to_vec())
}

/// Write the cache atomically: a half-written file must never be readable as a
/// valid one, or the next open would load a truncated tier.
pub(super) fn write_tier_cache(
    path: &Path,
    n: u32,
    dim: usize,
    tier_tag: u32,
    src_len: u64,
    src_mtime: u64,
    body: &[u8],
) -> io::Result<()> {
    #[cfg(any(test, feature = "failpoints"))]
    if tier_cache_write_refused(path) {
        return Err(io::Error::other("failpoint: tier cache write refused"));
    }
    let mut out = Vec::with_capacity(TIER_CACHE_HEADER + body.len());
    out.extend_from_slice(&TIER_CACHE_MAGIC.to_le_bytes());
    out.extend_from_slice(&TIER_CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    out.extend_from_slice(&tier_tag.to_le_bytes());
    out.extend_from_slice(&src_len.to_le_bytes());
    out.extend_from_slice(&src_mtime.to_le_bytes());
    out.extend_from_slice(body);
    let tmp = path.with_extension("bin.tmp");
    super::fsx::write(&tmp, &out)?;
    super::fsx::rename(&tmp, path)
}

pub(super) const VECTORS_FILE: &str = "vectors.bin";

/// Persisted IVF router sidecar (centroids + cell assignment), inside the
/// base directory it describes and bound to its [`BASE_ID_FILE`].
pub(super) const IVF_FILE: &str = "ivf.bin";

/// 16 random bytes naming one base generation. Written with the base and
/// published by the same rename, so a new base always has a new id - even one
/// with the same ids, the same order and the same vectors. What derives from
/// a base and is persisted apart from it (the IVF sidecar) carries this id
/// and is adopted only by the base that has it. ABSENT is a base written
/// before ids existed: it owns no sidecar until one is minted for it.
pub(super) const BASE_ID_FILE: &str = "base.id";

/// The space a segment's edges were built in, by name. ABSENT is cosine: only
/// a graph of another space writes it.
pub(super) const EDGE_SPACE_FILE: &str = "edges.space";

/// The space the edges of the segment in `dir` were built in.
pub(super) fn read_edge_space(dir: &Path) -> io::Result<Space> {
    let path = dir.join(EDGE_SPACE_FILE);
    match skeg_platform::read_small_file(&path) {
        Ok(name) => Space::from_name(name.trim()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} names no space this build knows", path.display()),
            )
        }),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Space::Cosine),
        Err(e) => Err(e),
    }
}

/// Per-row [`VectorVersion`] column of a segment: `n` u64s, little-endian, in
/// graph row order. Written by whatever BUILT the segment and published by the
/// same rename that publishes the graph, so a generation can never be live
/// without the column that says which of its rows are the newest copies.
///
/// ABSENT means every row is [`VectorVersion::LEGACY`]: that is what a store
/// written before this file existed holds, and reading it as legacy is what
/// makes the upgrade a no-op on data at rest.
///
/// A file of the WRONG LENGTH is an ERROR, not a fallback. `load_attr` next
/// door does fall back - a stale `attr.bin` is silently ignored - and that is
/// exactly the trap being avoided here: a version column dropped because it
/// did not fit would bring the index back serving zeros, tie-breaking by shard
/// number again, with nothing anywhere saying so.
pub(super) const VERSIONS_FILE: &str = "versions.bin";

/// Read a segment's version column. See [`VERSIONS_FILE`] for the rules.
pub(super) fn read_versions(bdir: &Path, n: usize) -> io::Result<Vec<u64>> {
    let raw = match std::fs::read(bdir.join(VERSIONS_FILE)) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(vec![0; n]),
        Err(e) => return Err(e),
    };
    if raw.len() != n * 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{}: {} bytes for {n} rows (want {})",
                bdir.join(VERSIONS_FILE).display(),
                raw.len(),
                n * 8
            ),
        ));
    }
    Ok(raw
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().expect("8-byte window by construction")))
        .collect())
}

/// Write a segment's version column beside the graph it belongs to.
///
/// Call it between `save` and the open/install: the column has to be in the
/// directory before anything renames it into place, or a crash publishes a
/// generation whose rows have no versions.
fn write_versions(dir: &Path, versions: &[u64]) -> io::Result<()> {
    crate::fp!(
        crate::failpoint::WriteFailpoint::VersionsSidecarWrite,
        Err(io::Error::other("failpoint: versions.bin write refused"))
    );
    let dir = base_dir(dir)?;
    let mut bytes = Vec::with_capacity(versions.len() * 8);
    for &v in versions {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    super::fsx::write(&dir.join(VERSIONS_FILE), &bytes)
}

/// Save a freshly built segment AND its version column, which is the only way
/// a segment should ever reach disk: `save` alone leaves the column absent,
/// and absent reads back as legacy - a silent downgrade of every row.
pub(super) fn save_segment(index: &VamanaIndex, dir: &Path, versions: &[u64]) -> io::Result<()> {
    index.write_vectors(dir)?;
    save_segment_over_vectors(index, dir, versions)
}

/// [`save_segment`] where `index` was built from the `vectors.bin` already in
/// `dir`.
pub(super) fn save_segment_over_vectors(
    index: &VamanaIndex,
    dir: &Path,
    versions: &[u64],
) -> io::Result<()> {
    assert_eq!(
        versions.len(),
        index.ids.len(),
        "version column and row count disagree"
    );
    index.write_graph(dir)?;
    crate::build_stage!(crate::failpoint::BuildStage::BaseWritten, dir);
    write_versions(dir, versions)
}

/// Optional per-base-row u64 attribute column (little-endian), for range-filtered
/// search. In the base's directory, so it goes with its base. Absent unless
/// [`DiskVamanaIndex::set_attr`] was called on this base.
pub(super) const ATTR_FILE: &str = "attr.bin";
/// The column being replaced, before its rename.
pub(super) const ATTR_TMP_FILE: &str = "attr.bin.tmp";

/// Persists which tier-1 quantiser a read-write disk index rebuilds at `open`
/// and `consolidate`. Absent => `Int8` (the historical default). Only the KIND
/// is stored, not codes: every tier here is deterministic from `vectors.bin`
/// (int8 calibrates a scale; `TurboQuant` is data-oblivious, seed-derived).
pub(super) const TIER_FILE: &str = "tier.kind";

/// Read the persisted RW tier kind.
///
/// An ABSENT sidecar means `Int8`: stores written before this file existed
/// used it, and that default is what keeps them opening.
///
/// A sidecar that exists but names no known tier is an ERROR. Falling through
/// to `Int8` as well would read a tq2 store with the wrong
/// quantiser - not a crash, just every distance computed against codes it
/// cannot interpret. "Absent" and "corrupt" are different states and only one
/// of them has a safe default.
pub(super) fn read_tier(dir: &Path) -> io::Result<QuantKind> {
    let path = dir.join(TIER_FILE);
    let raw = match skeg_platform::read_small_file(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(QuantKind::Int8),
        Err(e) => return Err(e),
    };
    match raw.trim() {
        "tq1" => Ok(QuantKind::TurboQuant { bits: 1 }),
        "tq2" => Ok(QuantKind::TurboQuant { bits: 2 }),
        "tq4" => Ok(QuantKind::TurboQuant { bits: 4 }),
        "int8" => Ok(QuantKind::Int8),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} names tier {other:?}, which this build does not know: \
                 refusing to read the store with a different quantiser",
                path.display()
            ),
        )),
    }
}

/// Wire string for a RW tier kind. Non-RW tiers fall back to `int8`.
fn tier_str(t: QuantKind) -> &'static str {
    match t {
        QuantKind::TurboQuant { bits: 1 } => "tq1",
        QuantKind::TurboQuant { bits: 2 } => "tq2",
        QuantKind::TurboQuant { bits: 4 } => "tq4",
        _ => "int8",
    }
}

pub(super) fn write_tier(dir: &Path, t: QuantKind) -> io::Result<()> {
    super::fsx::write(&dir.join(TIER_FILE), tier_str(t).as_bytes())
}

/// [`write_tier`] over the one there, which stays whole if this stops.
pub(super) fn replace_tier(dir: &Path, t: QuantKind) -> io::Result<()> {
    let tmp = dir.join(format!("{TIER_FILE}.tmp"));
    super::fsx::write(&tmp, tier_str(t).as_bytes())?;
    super::fsx::rename(&tmp, &dir.join(TIER_FILE))
}

pub(super) const GRAPH_MAGIC: u32 = 0x4E_4D_56_47; // "GVMN"

pub(super) const VEC_MAGIC: u32 = 0x4E_49_42_56; // "VBIN"

pub(super) const FORMAT_VERSION: u32 = 1;

pub(super) const HEADER_LEN: usize = 64;

/// Rows read per `vectors.bin` chunk while building the int8 tier on `open`.
/// Bounds peak open-path RAM to one chunk (`TIER_CHUNK_ROWS * dim * 4` bytes)
/// plus the tier itself, instead of a transient the size of the f32 set.
pub(super) const TIER_CHUNK_ROWS: usize = 4096;
/// And at most this much, a row at least, whatever the dimension.
pub(super) const TIER_CHUNK_BYTES: usize = 1 << 22;

/// Buffered sequential write size for `vectors.bin`. This bounds save-path
/// staging while avoiding the 8 KiB default buffer on large persistent volumes.
pub(super) const VECTOR_WRITE_BUFFER_BYTES: usize = 1 << 20;

/// Upper bound for one positioned read during a sequential maintenance scan.
/// The output vectors are retained by the caller, but this staging buffer stays
/// bounded so a large index does not transiently double its f32 footprint.
const SEQUENTIAL_VECTOR_READ_BYTES: usize = 1 << 20;

/// Read contiguous f32 rows from `vectors.bin` in bounded positioned-read
/// blocks. Used only by maintenance jobs that consume a full row range in order.
pub(super) fn read_f32_rows_sequential(
    file: &File,
    start_row: usize,
    rows: usize,
    dim: usize,
) -> io::Result<Vec<f32>> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    if dim == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "vector dimension must be positive",
        ));
    }
    let row_bytes = dim
        .checked_mul(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "vector row size overflow"))?;
    let value_count = rows
        .checked_mul(dim)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "vector range size overflow"))?;
    let start_bytes = start_row
        .checked_mul(row_bytes)
        .and_then(|n| n.checked_add(HEADER_LEN))
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "vector range offset overflow")
        })?;
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "vector range size overflow"))?;
    let start_bytes = u64::try_from(start_bytes).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "vector range offset is too large",
        )
    })?;
    let total_bytes_u64 = u64::try_from(total_bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "vector range is too large"))?;
    advise_sequential_file(file, start_bytes, total_bytes_u64)?;

    let rows_per_read = (SEQUENTIAL_VECTOR_READ_BYTES / row_bytes).max(1);
    let mut vectors = vec![0.0f32; value_count];
    let mut read_rows = 0usize;
    #[cfg(target_endian = "little")]
    // `f32` is Pod, so the initialized result allocation can safely receive
    // the little-endian bytes written by `write_vectors_bin` without decoding
    // every element into a second buffer.
    let bytes = bytemuck::cast_slice_mut(&mut vectors);
    #[cfg(target_endian = "big")]
    let mut raw = Vec::with_capacity(SEQUENTIAL_VECTOR_READ_BYTES);
    while read_rows < rows {
        let chunk_rows = (rows - read_rows).min(rows_per_read);
        let chunk_bytes = chunk_rows.checked_mul(row_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "vector chunk size overflow")
        })?;
        let chunk_offset = read_rows.checked_mul(row_bytes).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "vector range offset overflow")
        })?;
        let offset = start_bytes
            + u64::try_from(chunk_offset).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "vector range offset is too large",
                )
            })?;
        #[cfg(target_endian = "little")]
        file.read_exact_at(&mut bytes[chunk_offset..chunk_offset + chunk_bytes], offset)?;
        #[cfg(target_endian = "big")]
        {
            raw.resize(chunk_bytes, 0);
            file.read_exact_at(&mut raw, offset)?;
            let output_offset = read_rows.checked_mul(dim).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "vector output offset overflow")
            })?;
            vectors[output_offset..output_offset + chunk_rows * dim].copy_from_slice(
                &raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<_>>(),
            );
        }
        read_rows += chunk_rows;
    }
    Ok(vectors)
}

/// Under `failpoints`: a tier cache write under the directory named by
/// `SKEG_TEST_FAIL_TIER_CACHE_UNDER` is refused, as a full disk or a
/// read-only directory would refuse it. Keyed by directory, so a process test
/// fails one store's writes and nothing else's.
#[cfg(any(test, feature = "failpoints"))]
fn tier_cache_write_refused(path: &Path) -> bool {
    std::env::var_os("SKEG_TEST_FAIL_TIER_CACHE_UNDER")
        .is_some_and(|dir| path.starts_with(Path::new(&dir)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vamana::tests::random_vectors;
    use crate::vamana::{
        DELTA_LOG_FILE, DiskVamanaIndex, InMemoryVectorSource, MAX_R, Node, Slot, VecId,
        current_slot, set_current_slot, write_framed_wal, write_graph_vmn, write_vectors_bin,
    };

    #[test]
    fn vector_writer_preserves_header_and_row_major_payload() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("vectors.bin");
        let values = vec![1.25f32, -2.5, 0.0, 3.75, 4.5, -6.25];
        let source = InMemoryVectorSource::new(values.clone(), 3);
        write_vectors_bin(&path, &source).unwrap();

        let bytes = std::fs::read(path).unwrap();
        assert_eq!(
            bytes.len(),
            HEADER_LEN + values.len() * std::mem::size_of::<f32>()
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            VEC_MAGIC
        );
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            FORMAT_VERSION
        );
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 3);
        let payload: Vec<f32> = bytes[HEADER_LEN..]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(payload, values);
    }

    #[test]
    fn an_absent_tier_sidecar_is_the_legacy_default() {
        // Stores written before the sidecar existed used int8, and that is the
        // only reason a missing file gets a default at all.
        let tmp = tempfile::TempDir::new().unwrap();
        assert_eq!(read_tier(tmp.path()).unwrap(), QuantKind::Int8);
    }

    #[test]
    fn every_written_tier_reads_back_as_itself() {
        // `tier_str` and `read_tier` are the two halves of one format. A round
        // trip is what stops them drifting apart.
        let tmp = tempfile::TempDir::new().unwrap();
        for t in [
            QuantKind::Int8,
            QuantKind::TurboQuant { bits: 1 },
            QuantKind::TurboQuant { bits: 2 },
            QuantKind::TurboQuant { bits: 4 },
        ] {
            std::fs::write(tmp.path().join(TIER_FILE), tier_str(t)).unwrap();
            assert_eq!(read_tier(tmp.path()).unwrap(), t, "round trip for {t:?}");
        }
    }

    #[test]
    fn a_corrupt_tier_sidecar_does_not_silently_become_int8() {
        // The dangerous one. Falling through to int8 reads a tq2 store with
        // the wrong quantiser: no crash, no warning, every distance computed
        // against codes it cannot interpret.
        let tmp = tempfile::TempDir::new().unwrap();
        for bad in ["tq3", "", "  ", "TQ2", "int9", "\u{0}"] {
            std::fs::write(tmp.path().join(TIER_FILE), bad).unwrap();
            let Err(e) = read_tier(tmp.path()) else {
                panic!("{bad:?} must not be read as a tier");
            };
            assert_eq!(e.kind(), io::ErrorKind::InvalidData, "for {bad:?}");
        }
    }

    #[test]
    fn a_new_index_lives_in_the_slot_its_pointer_names() {
        // The create writes a directory and separately writes CURRENT. Two
        // statements of one fact: if they ever disagree every new index is born
        // unopenable. This ties them, so a hand-written name cannot drift from
        // the one `Slot` owns.
        let tmp = tempfile::TempDir::new().unwrap();
        let idx = DiskVamanaIndex::create_empty_with_tier(tmp.path(), 8, 32, QuantKind::Int8)
            .expect("a fresh index");
        drop(idx);
        let slot = current_slot(tmp.path())
            .expect("CURRENT parses")
            .expect("CURRENT names a slot");
        assert!(
            tmp.path().join(slot.dir_name()).join(GRAPH_FILE).exists(),
            "CURRENT names {} but the graph is not there",
            slot.dir_name()
        );
    }

    /// A graph file carrying a dangling edge is REFUSED at open on the
    /// in-RAM path (the reader validates every neighbour against `n`). The
    /// mmap path casts the node region without that per-node pass, which is
    /// exactly why `check` keeps its own edge scan - this test pins the
    /// reader's guarantee so a refactor cannot quietly drop it.
    #[test]
    fn a_dangling_edge_on_disk_is_refused_at_open() {
        let dim = 8;
        let tier = QuantKind::TurboQuant { bits: 2 };
        let tmp = tempfile::TempDir::new().unwrap();
        let n = 40usize;
        let vecs = random_vectors(n, dim, 71);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut nodes = vec![Node::new(); n];
        for (row, node) in nodes.iter_mut().enumerate() {
            let mut e = vec![((row + 1) % n) as VecId];
            if row == 0 {
                e.push(n as VecId + 999); // off the end of the world
            }
            node.set(&e);
        }
        let g0 = tmp.path().join("g0");
        std::fs::create_dir_all(&g0).unwrap();
        write_tier(tmp.path(), tier).unwrap();
        write_graph_vmn(
            &g0.join(GRAPH_FILE),
            n as u32,
            dim,
            0,
            MAX_R,
            128,
            &ids,
            &nodes,
        )
        .unwrap();
        write_vectors_bin(
            &g0.join(VECTORS_FILE),
            &InMemoryVectorSource::new(vecs, dim),
        )
        .unwrap();
        set_current_slot(tmp.path(), Slot::G0).unwrap();
        write_framed_wal(&tmp.path().join(DELTA_LOG_FILE), &[]).unwrap();

        match DiskVamanaIndex::open_with_tier(tmp.path(), tier) {
            Ok(_) => panic!("a dangling edge must not open"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::InvalidData),
        }
    }
}
