// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Opening a segment whose graph is mapped reads the graph through the
//! mapping: no copy of `graph.vmn` passes through the heap, not even one
//! freed before the open returns.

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

#[test]
fn a_mapped_graph_is_not_copied_on_open() {
    let tmp = tempfile::TempDir::new().unwrap();
    saved_segment(tmp.path(), 2_000);
    let graph_len = std::fs::metadata(base_dir(tmp.path()).unwrap().join(GRAPH_FILE))
        .unwrap()
        .len() as isize;

    reset_peak();
    let (segment, _, _) = open_segment(tmp.path(), QuantKind::Int8, false, true, false).unwrap();
    let transient = peak_bytes() - live_bytes();
    drop(segment);

    assert!(
        transient < graph_len,
        "the open held {transient} bytes it freed before returning, \
         against a graph.vmn of {graph_len}: the mapped graph was copied"
    );
}

#[test]
fn an_owned_graph_still_reads_the_file() {
    let tmp = tempfile::TempDir::new().unwrap();
    saved_segment(tmp.path(), 2_000);
    let graph_len = std::fs::metadata(base_dir(tmp.path()).unwrap().join(GRAPH_FILE))
        .unwrap()
        .len() as isize;

    reset_peak();
    let (segment, _, _) = open_segment(tmp.path(), QuantKind::Int8, false, false, false).unwrap();
    let transient = peak_bytes() - live_bytes();
    drop(segment);

    // The control: the measure sees the read when there is one.
    assert!(
        transient >= graph_len,
        "an owned open read graph.vmn into memory, yet the measure saw only \
         {transient} bytes freed against {graph_len}"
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
            let err = open_segment(tmp.path(), QuantKind::Int8, false, mapped, false)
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
