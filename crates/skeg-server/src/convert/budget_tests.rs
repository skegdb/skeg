// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The conversion's memory budget: the floor, charges and refusals against the
//! common cap.

use std::sync::Arc;

use super::*;

const MIB: u64 = 1 << 20;

#[test]
fn the_floor_counts_the_process_query_cache_once() {
    // The 64 MiB ceiling is common to all segments. Adding another
    // segment cannot create another independently spendable 64 MiB.
    let f = Floor {
        shards: 8,
        value_cache_per_shard: 0,
        segments: 16,
        query_cache_process: 64 * MIB,
    };
    assert_eq!(
        floor_bytes(&f, &[]),
        Some(64 * MIB),
        "one process query-cache ceiling, not sixteen"
    );
    assert_eq!(
        floor_bytes(&Floor { segments: 32, ..f }, &[]),
        Some(64 * MIB)
    );
    assert_eq!(
        floor_bytes(&Floor { segments: 0, ..f }, &[]),
        Some(0),
        "no vector segment needs no row cache"
    );
}

#[test]
fn a_charge_within_the_cap_is_admitted_and_counted() {
    let b = Budget::new(10 * MIB).unwrap();
    let c = b.charge("read window", 4 * MIB).unwrap();
    assert_eq!(c.bytes(), 4 * MIB);
    assert_eq!(b.reserved(), 4 * MIB);
    drop(c);
    assert_eq!(b.reserved(), 0);
    assert_eq!(b.peak(), 4 * MIB);
}

#[test]
fn a_charge_past_the_cap_is_refused_with_its_numbers_and_takes_nothing() {
    let b = Budget::new(10 * MIB).unwrap();
    let _held = b.charge("engine floor", 7 * MIB).unwrap();
    let refused = b.charge("vectors.bin of shard-3", 4 * MIB).unwrap_err();
    assert_eq!(
        refused,
        Refusal::Exceeds {
            what: "vectors.bin of shard-3".into(),
            requested: 4 * MIB,
            reserved: 7 * MIB,
            cap: 10 * MIB
        }
    );
    assert_eq!(b.reserved(), 7 * MIB, "a refusal took credit");
    assert!(
        refused.to_string().contains("vectors.bin of shard-3"),
        "{refused}"
    );
}

#[test]
fn a_size_that_overflows_is_refused_by_name_not_wrapped() {
    let b = Budget::new(10 * MIB).unwrap();
    assert_eq!(rows_bytes(u64::MAX, 1024), None);
    assert_eq!(rows_bytes(1 << 62, 4), None);
    assert_eq!(
        b.charge_size("rows of mg", None).unwrap_err(),
        Refusal::Overflow {
            what: "rows of mg".into()
        }
    );
    assert_eq!(b.reserved(), 0);
}

#[test]
fn growing_a_charge_past_the_cap_keeps_the_old_size() {
    let b = Budget::new(10 * MIB).unwrap();
    let mut c = b.charge("merge buffer", 2 * MIB).unwrap();
    c.resize(9 * MIB).unwrap();
    assert!(matches!(c.resize(11 * MIB), Err(Refusal::Exceeds { .. })));
    assert_eq!((c.bytes(), b.reserved()), (9 * MIB, 9 * MIB));
    c.resize(MIB).unwrap();
    assert_eq!(b.reserved(), MIB);
}

#[test]
fn a_buffer_handed_on_takes_its_credit_without_freeing_room() {
    let b = Budget::new(10 * MIB).unwrap();
    let mut chunk = b.charge("decoded rows", 10 * MIB).unwrap();
    let handed = chunk.transfer("row to the engine", 3 * MIB).unwrap();
    assert_eq!(
        (chunk.bytes(), handed.bytes(), b.reserved()),
        (7 * MIB, 3 * MIB, 10 * MIB)
    );
    assert!(b.charge("anything", 1).is_err(), "a transfer freed room");
    assert!(chunk.transfer("too much", 8 * MIB).is_none());
    drop(handed);
    assert_eq!(b.reserved(), 7 * MIB);
}

#[test]
fn two_shards_charging_at_once_never_pass_the_common_cap() {
    // One budget for the process, not one per shard: the sum is bounded.
    for round in 0..25 {
        let b = Budget::new(10 * MIB).unwrap();
        std::thread::scope(|s| {
            for _ in 0..2 {
                let b = Arc::clone(&b);
                s.spawn(move || {
                    let mut held = Vec::new();
                    for _ in 0..8 {
                        if let Ok(c) = b.charge("shard window", MIB) {
                            held.push(c);
                        }
                        std::thread::yield_now();
                    }
                    held.len()
                });
            }
        });
        assert!(b.peak() <= 10 * MIB, "round {round}: peak {}", b.peak());
        assert_eq!(b.reserved(), 0, "round {round}");
    }
}

#[test]
fn the_engine_reserves_on_the_same_authority() {
    // What the engine promises through its governor is in the same total:
    // a converter charge and an engine promise cannot both take the room.
    let b = Budget::new(10 * MIB).unwrap();
    let engine = b.governor().try_reserve(6 * MIB).unwrap();
    assert_eq!(b.reserved(), 6 * MIB);
    assert!(b.charge("read window", 5 * MIB).is_err());
    drop(engine);
    assert!(b.charge("read window", 5 * MIB).is_ok());
}

#[test]
fn the_key_index_bound_covers_the_table_the_engine_builds() {
    // The bound against the allocator's own count of a real index table,
    // keys of several lengths, at sizes on both sides of a growth.
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    // The hasher's seeds are made once per process, at its first table, and
    // kept: not a cost of any one table.
    drop(ahash::AHashMap::<u8, u8>::new());
    let before = live_bytes();
    drop(ahash::AHashMap::<u8, u8>::new());
    assert_eq!(
        live_bytes(),
        before,
        "a table's hasher allocates once per process, not per table"
    );
    for (n, len) in [
        (1usize, 8usize),
        (3, 8),
        (4, 8),
        (7, 16),
        (1000, 24),
        (3585, 25),
        (4097, 40),
        (20_000, 70),
        (300, 2048),
    ] {
        let before = live_bytes();
        reset_peak();
        let mut map: ahash::AHashMap<Vec<u8>, skeg_core::IndexEntry> = ahash::AHashMap::new();
        for i in 0..n {
            let mut k = vec![0u8; len];
            k[..8].copy_from_slice(&(i as u64).to_le_bytes());
            map.insert(
                k,
                skeg_core::IndexEntry {
                    fingerprint: 0,
                    segment_id: 0,
                    _pad: 0,
                    offset: 0,
                    size: 0,
                },
            );
        }
        let peak = u64::try_from(peak_bytes() - before).unwrap();
        let bound = key_index_bytes(n as u64, (n * len) as u64).unwrap();
        assert!(
            peak <= bound,
            "{n} keys of {len} B: the table reached {peak} B, bound {bound} B"
        );
        drop(map);
    }
}

#[test]
fn the_key_index_term_is_the_table_the_one_its_growth_replaces_and_the_keys() {
    // A table of b buckets: 40-byte slots, a control byte each, a group past them.
    let table = |b: u64| b * 41 + 16;
    for (keys, key_bytes, want) in [
        // Empty: no table is allocated.
        (0u64, 0u64, 0u64),
        // The first allocation replaces none.
        (1, 25, table(4) + 25),
        (3, 75, table(4) + 75),
        (4, 100, table(8) + table(4) + 100),
        // Just grown, full, one past full.
        (3585, 3585 * 25, table(8192) + table(4096) + 3585 * 25),
        (7168, 7168 * 25, table(8192) + table(4096) + 7168 * 25),
        (7169, 7169 * 25, table(16384) + table(8192) + 7169 * 25),
        // Long keys add their bytes and nothing per key.
        (3585, 3585 * 2048, table(8192) + table(4096) + 3585 * 2048),
    ] {
        assert_eq!(
            key_index_bytes(keys, key_bytes),
            Some(want),
            "{keys} keys, {key_bytes} B"
        );
    }
    assert_eq!(key_index_bytes(u64::MAX, 0), None);
}

#[test]
fn the_floor_counts_every_engine_part_outside_its_promises() {
    let f = Floor {
        shards: 8,
        value_cache_per_shard: 32 * MIB,
        segments: 16,
        query_cache_process: 8 * MIB,
    };
    let tables: Vec<KeyTable> = (0..8)
        .map(|_| KeyTable {
            keys: 337_500,
            key_bytes: 337_500 * 48,
        })
        .collect();
    let total = floor_bytes(&f, &tables).unwrap();
    let parts = 8 * 32 * MIB + 8 * key_index_bytes(337_500, 337_500 * 48).unwrap() + 8 * MIB;
    assert_eq!(total, parts);
    // Each part counts: growing any one grows the floor.
    for grow in 0..4 {
        let (mut g, mut t) = (f, tables.clone());
        match grow {
            0 => g.shards += 1,
            1 => t[3].keys += 1_000_000,
            2 => t[5].key_bytes += 1000,
            _ => g.query_cache_process += 1,
        }
        assert!(
            floor_bytes(&g, &t).unwrap() > total,
            "part {grow} is not in the floor"
        );
    }
    let mut t = tables.clone();
    t[0].keys = u64::MAX;
    assert_eq!(floor_bytes(&f, &t), None);
}

#[test]
fn the_floor_bounds_each_shard_s_key_table_not_one_table_of_them_all() {
    // Eight shards of one key each are eight tables, each rounded up on its
    // own: more than one table of eight keys.
    let f = Floor {
        shards: 8,
        value_cache_per_shard: 0,
        segments: 0,
        query_cache_process: 0,
    };
    let one_each: Vec<KeyTable> = (0..8)
        .map(|_| KeyTable {
            keys: 1,
            key_bytes: 0,
        })
        .collect();
    let total = floor_bytes(&f, &one_each).unwrap();
    assert_eq!(total, 8 * key_index_bytes(1, 0).unwrap());
    assert!(total > key_index_bytes(8, 0).unwrap(), "{total}");
}
