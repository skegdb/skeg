// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What an index's files say its open may hold covers what the open holds:
//! measured before the open, compared with the heap the index keeps after it.

use skeg_vector::{
    DiskVamanaIndex, QuantKind, VectorVersion, index_fixed_heap_bytes, open_heap_bound,
};

const DIM: usize = 64;

fn v(id: u64) -> Vec<f32> {
    let mut x: Vec<f32> = (0..DIM as u64)
        .map(|d| ((id * 31 + d * 7) % 13) as f32 - 6.0)
        .collect();
    x[(id % DIM as u64) as usize] = 9.0;
    x
}

fn flush(i: &mut DiskVamanaIndex, dir: &std::path::Path) {
    if let Some(j) = i.flush_begin().unwrap() {
        let b = j.build(dir).unwrap();
        i.flush_finish(b).unwrap().expect_clean();
    }
}

fn fold(i: &mut DiskVamanaIndex, dir: &std::path::Path) {
    if let Some(j) = i.consolidate_begin().unwrap() {
        let b = j.build(dir).unwrap();
        let _ = i.consolidate_finish(b).unwrap();
    }
}

/// Each shape left on disk, reopened read-only as a verification does.
#[test]
fn an_open_holds_no_more_than_its_files_bound() {
    type Shape = fn(&mut DiskVamanaIndex, &std::path::Path);
    let shapes: [(&str, Shape); 4] = [
        ("empty", |_, _| {}),
        ("delta only", |i, _| {
            for id in 0..600 {
                i.insert_versioned(id, &v(id), VectorVersion::new(1 + id))
                    .unwrap();
            }
        }),
        ("a run under a WAL of deletes", |i, d| {
            for id in 0..600 {
                i.insert_versioned(id, &v(id), VectorVersion::new(1 + id))
                    .unwrap();
            }
            flush(i, d);
            for id in 0..600 {
                i.delete_versioned(id, VectorVersion::new(1000 + id))
                    .unwrap();
            }
        }),
        ("a base, a run, a WAL", |i, d| {
            for id in 0..600 {
                i.insert_versioned(id, &v(id), VectorVersion::new(1 + id))
                    .unwrap();
            }
            fold(i, d);
            for id in 300..900 {
                i.insert_versioned(id, &v(id + 1), VectorVersion::new(2000 + id))
                    .unwrap();
            }
            flush(i, d);
            for id in (0..900).step_by(3) {
                i.delete_versioned(id, VectorVersion::new(5000 + id))
                    .unwrap();
            }
            for id in 900..1000 {
                i.insert_versioned(id, &v(id), VectorVersion::new(6000 + id))
                    .unwrap();
            }
        }),
    ];
    for tier in [QuantKind::Int8, QuantKind::TurboQuant { bits: 2 }] {
        for (what, shape) in shapes {
            let d = tempfile::TempDir::new().unwrap();
            {
                let mut i =
                    DiskVamanaIndex::create_empty_with_tier(d.path(), DIM, 64, tier).unwrap();
                i.set_auto_flush(false);
                shape(&mut i, d.path());
            }
            let bound = open_heap_bound(d.path()).unwrap();
            let i = DiskVamanaIndex::open_with_tier_full_read_only(d.path(), tier, false, false)
                .unwrap();
            let held = (i.resident_bytes() + index_fixed_heap_bytes()) as u64;
            eprintln!(
                "{tier:?} {what}: held {held} (entry cache {}), bound {bound}",
                skeg_vector::entry_cache_bytes()
            );
            assert!(
                held <= bound,
                "{tier:?} {what}: the open holds {held}, its files bound {bound}"
            );
        }
    }
}
