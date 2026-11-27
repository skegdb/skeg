// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A hash table that knows the buckets it holds.
//!
//! The standard library's map (hashbrown 0.17.1 in Rust 1.98) reports as its
//! `capacity()` what it can still take before it grows: after a `remove` or a
//! `retain` that is lower while the buckets stay allocated, the deleted slots
//! marked rather than freed. A size taken from `capacity()` then counts less
//! than the table holds. This one keeps the largest bucket count it has had
//! since its last shrink: the buckets grow only on an insert, after which the
//! capacity is the whole table's and gives them exactly, and shrink only on
//! `shrink_to_fit`. Every write goes through it; reads see the map.

use std::hash::Hash;
use std::ops::Deref;

use ahash::AHashMap;

pub(super) struct SizedTable<K, V> {
    map: AHashMap<K, V>,
    buckets: usize,
}

impl<K, V> Default for SizedTable<K, V> {
    fn default() -> Self {
        Self {
            map: AHashMap::default(),
            buckets: 0,
        }
    }
}

impl<K, V> Deref for SizedTable<K, V> {
    type Target = AHashMap<K, V>;

    fn deref(&self) -> &AHashMap<K, V> {
        &self.map
    }
}

impl<K: Eq + Hash, V> SizedTable<K, V> {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn insert(&mut self, k: K, v: V) -> Option<V> {
        let old = self.map.insert(k, v);
        self.note();
        old
    }

    pub(super) fn remove(&mut self, k: &K) -> Option<V> {
        self.map.remove(k)
    }

    pub(super) fn retain(&mut self, f: impl FnMut(&K, &mut V) -> bool) {
        self.map.retain(f);
    }

    /// Emptied, its buckets kept: the map keeps its allocation.
    pub(super) fn clear(&mut self) {
        self.map.clear();
    }

    /// The map at the buckets its entries need; counted from there.
    pub(super) fn shrink_to_fit(&mut self) {
        self.map.shrink_to_fit();
        self.buckets = buckets_for(self.map.capacity());
    }

    fn note(&mut self) {
        self.buckets = self.buckets.max(buckets_for(self.map.capacity()));
    }

    /// The heap this table holds, at most: see [`table_bytes`].
    pub(super) fn heap_bytes(&self) -> usize {
        table_bytes(self.buckets, std::mem::size_of::<(K, V)>())
    }
}

impl<K: Eq + Hash, V> FromIterator<(K, V)> for SizedTable<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut t = Self {
            map: iter.into_iter().collect(),
            buckets: 0,
        };
        t.note();
        t
    }
}

impl<K, V> IntoIterator for SizedTable<K, V> {
    type Item = (K, V);
    type IntoIter = std::collections::hash_map::IntoIter<K, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.map.into_iter()
    }
}

impl<'a, K, V> IntoIterator for &'a SizedTable<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::collections::hash_map::Iter<'a, K, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.map.iter()
    }
}

/// The buckets of a table whose capacity, as it reports it, is `capacity`
/// with nothing deleted: the inverse of hashbrown's `bucket_mask_to_capacity`
/// (one slot kept empty below 8 buckets, an eighth from 8 up). A capacity
/// lowered by deleted slots gives fewer: a lower bound, which the table keeps
/// only as part of a maximum.
pub(super) fn buckets_for(capacity: usize) -> usize {
    match capacity {
        0 => 0,
        1..=7 => capacity + 1,
        _ => (capacity / 7).saturating_mul(8),
    }
}

/// The bytes a table of `buckets` buckets of `slot`-byte entries allocates,
/// at most: its slots, padded to the control bytes' alignment (16 at most),
/// one control byte per bucket, and a trailing group (16 bytes, the widest
/// group).
pub(super) fn table_bytes(buckets: usize, slot: usize) -> usize {
    if buckets == 0 {
        return 0;
    }
    buckets
        .saturating_mul(slot)
        .saturating_add(15)
        .saturating_add(buckets)
        .saturating_add(16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::counting_allocator::live_bytes;

    /// A table filled and then mostly emptied keeps its buckets: the heap
    /// does not go down, and the size counted from its reported capacity
    /// does. The table that keeps its bucket count still counts what it
    /// holds, through `remove` and through `retain`.
    #[test]
    fn a_table_emptied_by_removes_still_holds_its_buckets() {
        for retain in [false, true] {
            let before = live_bytes();
            let mut plain: AHashMap<u64, u64> = AHashMap::new();
            for i in 0..10_000u64 {
                plain.insert(i, i);
            }
            let full = live_bytes() - before;
            if retain {
                plain.retain(|k, _| k % 10 == 0);
            } else {
                for i in 0..9_000u64 {
                    plain.remove(&i);
                }
            }
            let held = live_bytes() - before;
            assert_eq!(
                held, full,
                "the buckets went with the entries: nothing to show"
            );
            let from_capacity = table_bytes(
                buckets_for(plain.capacity()),
                std::mem::size_of::<(u64, u64)>(),
            );
            assert!(
                (from_capacity as isize) < held,
                "retain={retain}: counted from capacity {from_capacity}, the heap {held}: the counterexample is gone"
            );
            drop(plain);

            let before = live_bytes();
            let mut sized: SizedTable<u64, u64> = SizedTable::new();
            for i in 0..10_000u64 {
                sized.insert(i, i);
            }
            if retain {
                sized.retain(|k, _| k % 10 == 0);
            } else {
                for i in 0..9_000u64 {
                    sized.remove(&i);
                }
            }
            let held = live_bytes() - before;
            assert!(
                sized.heap_bytes() as isize >= held,
                "retain={retain}: counted {}, the heap {held}",
                sized.heap_bytes()
            );
            sized.shrink_to_fit();
            let held = live_bytes() - before;
            assert!(
                sized.heap_bytes() as isize >= held,
                "shrunk: counted {}, the heap {held}",
                sized.heap_bytes()
            );
        }
    }

    /// Every table at every growth: its bucket count from its capacity is the
    /// one its allocation implies, and its count covers the heap.
    #[test]
    fn a_growing_table_is_counted_at_its_buckets() {
        // The hasher's seeds are allocated once per process, by its first
        // table: made here, they are not charged to the table measured.
        drop(SizedTable::<u64, [u64; 3]>::new());
        let before = live_bytes();
        let mut sized: SizedTable<u64, [u64; 3]> = SizedTable::new();
        for i in 0..50_000u64 {
            sized.insert(i, [i; 3]);
            let held = live_bytes() - before;
            assert!(
                sized.heap_bytes() as isize >= held,
                "at {i}: counted {}, the heap {held}",
                sized.heap_bytes()
            );
        }
    }
}
