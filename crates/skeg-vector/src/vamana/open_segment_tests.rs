// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Opening a segment never holds `graph.vmn` whole on the heap, not even a
//! copy freed before the open returns: a mapped graph is read through the
//! mapping, an owned one a block at a time into its nodes.

use super::*;
use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};

fn saved_segment(dir: &Path, n: usize) {
    let dim = 8;
    let vectors: Vec<f32> = (0..n * dim).map(|i| (i % 97) as f32 / 97.0).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    VamanaIndex::build(vectors, ids, dim, &VamanaConfig::default())
        .save(dir)
        .unwrap();
}

fn graph_len(dir: &Path) -> isize {
    std::fs::metadata(base_dir(dir).unwrap().join(GRAPH_FILE))
        .unwrap()
        .len() as isize
}

/// Bytes `f` allocated and freed again before returning.
fn transient<T>(f: impl FnOnce() -> T) -> isize {
    reset_peak();
    let kept = f();
    let freed = peak_bytes() - live_bytes();
    drop(kept);
    freed
}

#[test]
fn the_graph_is_not_copied_on_open_mapped_or_not() {
    let tmp = tempfile::TempDir::new().unwrap();
    saved_segment(tmp.path(), 8_000);
    let graph_len = graph_len(tmp.path());
    for mapped in [true, false] {
        let freed = transient(|| {
            open_segment(
                tmp.path(),
                QuantKind::Int8,
                false,
                mapped,
                false,
                crate::Space::Cosine,
            )
            .unwrap()
        });
        // A block at a time: what passes through the heap is a small part
        // of the file, never a region of it.
        assert!(
            freed * 8 < graph_len,
            "mapped {mapped}: the open held {freed} bytes it freed before \
             returning, against a graph.vmn of {graph_len}: a region of the \
             graph was copied"
        );
    }
}

/// The control: the measure sees a whole read of the file.
#[test]
fn a_whole_read_of_the_graph_is_seen() {
    let tmp = tempfile::TempDir::new().unwrap();
    saved_segment(tmp.path(), 2_000);
    let graph_len = graph_len(tmp.path());
    let path = base_dir(tmp.path()).unwrap().join(GRAPH_FILE);
    let freed = transient(|| std::fs::read(&path).unwrap().len());
    assert!(
        freed >= graph_len,
        "a whole read of graph.vmn freed {freed} bytes against {graph_len}"
    );
}

#[test]
fn a_short_graph_is_corrupt_data_mapped_or_not() {
    for keep in [0u64, 10, (HEADER_LEN + 8) as u64] {
        for mapped in [false, true] {
            let tmp = tempfile::TempDir::new().unwrap();
            saved_segment(tmp.path(), 64);
            let path = base_dir(tmp.path()).unwrap().join(GRAPH_FILE);
            std::fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(keep)
                .unwrap();
            let err = open_segment(
                tmp.path(),
                QuantKind::Int8,
                false,
                mapped,
                false,
                crate::Space::Cosine,
            )
            .err()
            .expect("a short graph.vmn opened");
            assert_eq!(
                err.kind(),
                io::ErrorKind::InvalidData,
                "{keep} bytes, mapped {mapped}: {err}"
            );
        }
    }
}

/// Rebuilding the tier from `vectors.bin` streams the rows through buffers
/// it reuses: whatever the code, the open's thread makes fewer allocations
/// than the segment has rows. The count is per thread, so the encoding that
/// tq2 and tq4 spread over the pool is not in it.
#[test]
fn the_tier_is_rebuilt_without_an_allocation_per_row() {
    use crate::counting_allocator::allocations;
    let n = 2_000;
    let tmp = tempfile::TempDir::new().unwrap();
    saved_segment(tmp.path(), n);
    let cache = base_dir(tmp.path()).unwrap().join(TIER_CACHE_FILE);
    for tier in [
        QuantKind::Int8,
        QuantKind::Pq { m: 4, k: 16 },
        QuantKind::TurboQuant { bits: 2 },
    ] {
        assert!(
            !cache.exists(),
            "{tier:?}: a tier cache would skip the rebuild"
        );
        let before = allocations();
        let opened =
            open_segment(tmp.path(), tier, false, false, false, crate::Space::Cosine).unwrap();
        let made = allocations() - before;
        drop(opened);
        assert!(
            made < n,
            "{tier:?}: the open made {made} allocations for {n} rows: one per row"
        );
    }
}
