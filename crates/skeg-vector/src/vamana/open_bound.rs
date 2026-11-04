// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What opening an index may hold on the heap, read from its files before
//! it opens, so a caller can admit the open instead of accounting for it
//! once it is loaded.

use std::io;
use std::path::Path;

use super::format::{GRAPH_FILE, HEADER_LEN, TIER_CACHE_FILE, VECTORS_FILE};
use super::wal::DELTA_LOG_FILE;

/// Per index beside its entry cache: its own fields and the slack of a holder.
const INDEX_FIXED: u64 = 64 << 10;
/// Per row of a segment: its id, version, id map share and the transient
/// live-id set the open builds across segments.
const PER_ROW: u64 = 96;
/// Per dimension of a segment: a tier's codebooks and training buffers.
const PER_DIM: u64 = 4 << 10;

/// An upper bound on the heap the read-only open of the index at `dir`
/// holds, at its peak and after: every file under `dir` counted at what
/// opening it can make of it (stale slots and runs included, so the bound
/// only errs wide).
///
/// - `graph.vmn`: read whole and decoded, twice its size, plus per row and
///   per dimension from its header.
/// - `vectors.bin`: streamed into the tier, a training sample beside it:
///   three times its size.
/// - the tier cache: read whole and decoded, twice its size.
/// - `delta.log`: read whole, decoded and replayed into the delta and its
///   tables, eight times its size (a delete is a few bytes on disk and a
///   decoded op and a tombstone entry in memory).
/// - anything else (versions, IVF and attribute sidecars): four times.
///
/// # Errors
///
/// An I/O error listing or reading the directory.
pub fn open_heap_bound(dir: &Path) -> io::Result<u64> {
    let mut total = INDEX_FIXED.saturating_add(super::entry_cache_bytes() as u64);
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        for entry in std::fs::read_dir(&at)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                stack.push(entry.path());
                continue;
            }
            if !kind.is_file() {
                continue;
            }
            let len = entry.metadata()?.len();
            let name = entry.file_name();
            let held = match name.to_str() {
                Some(GRAPH_FILE) => {
                    let (n, dim) = graph_header(&entry.path());
                    len.saturating_mul(2)
                        .saturating_add(n.saturating_mul(PER_ROW))
                        .saturating_add(dim.saturating_mul(PER_DIM))
                }
                Some(VECTORS_FILE) => len.saturating_mul(3),
                Some(TIER_CACHE_FILE) => len.saturating_mul(2),
                Some(DELTA_LOG_FILE) => len.saturating_mul(8),
                _ => len.saturating_mul(4),
            };
            total = total.saturating_add(held);
        }
    }
    Ok(total)
}

/// Rows and dimension a graph's header declares; zero for a header that
/// does not read, which the open itself refuses.
fn graph_header(path: &Path) -> (u64, u64) {
    use std::os::unix::fs::FileExt;
    let mut header = [0u8; HEADER_LEN];
    let read = std::fs::File::open(path).and_then(|f| f.read_exact_at(&mut header, 0));
    if read.is_err() {
        return (0, 0);
    }
    let word = |at: usize| u64::from(u32::from_le_bytes(header[at..at + 4].try_into().expect("4 bytes")));
    (word(8), word(12))
}
