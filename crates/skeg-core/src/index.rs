// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! In-RAM key index: where each key's record sits in the value log.

#![deny(unsafe_code)]

use ahash::AHashMap;
use xxhash_rust::xxh3::xxh3_64;

/// Per-key location in the vLog. 16 bytes → 8 entries per M1 cache line (128 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IndexEntry {
    /// Low 32 bits of `xxh3_64(key)` - fast equality pre-check.
    pub fingerprint: u32,
    /// Segment file ID.
    pub segment_id: u16,
    #[allow(clippy::pub_underscore_fields)]
    pub _pad: u16,
    /// Byte offset of the record within the segment.
    pub offset: u32,
    /// Padded on-disk record size in bytes.
    pub size: u32,
}

const _: () = assert!(std::mem::size_of::<IndexEntry>() == 16);

/// In-RAM index mapping key bytes → `IndexEntry`.
pub struct Index {
    map: AHashMap<Vec<u8>, IndexEntry>,
    /// Changes made to this index, ever. A snapshot taken at one value
    /// describes the index at that value and no other.
    revision: u64,
}

impl Index {
    /// Create an empty index.
    #[must_use]
    pub fn new() -> Self {
        Self {
            map: AHashMap::new(),
            revision: 0,
        }
    }

    /// Create an index sized for `n` keys up front.
    ///
    /// Worth using whenever the count is known, which at recovery it is: the
    /// snapshot carries its entries. Grown by doubling instead, the table ends
    /// up sized for the next power of two and keeps the slack for the life of
    /// the process. Measured on 1.383.158 keys shaped like a real store's:
    /// 149 bytes per key grown, 86 pre-sized.
    #[must_use]
    pub fn with_capacity(n: usize) -> Self {
        Self {
            map: AHashMap::with_capacity(n),
            revision: 0,
        }
    }

    /// Take ownership of a map built elsewhere.
    ///
    /// For recovery, which builds the winners of a full scan in a table of
    /// exactly this type: handing it over costs nothing, where copying it into
    /// a second table meant both existing at once - measured at 187 MB of
    /// anonymous memory on a 620,000-key store under a 256 MiB budget.
    #[must_use]
    pub fn from_map(map: AHashMap<Vec<u8>, IndexEntry>) -> Self {
        Self { map, revision: 0 }
    }

    /// Insert or overwrite entry for `key`.
    pub fn set(&mut self, key: Vec<u8>, entry: IndexEntry) {
        self.changed();
        self.map.insert(key, entry);
    }

    /// How many times this index has changed.
    ///
    /// Counted here rather than at each call site: a snapshot is stale the
    /// moment the index moves, and a mutator added later cannot forget to say
    /// so if saying so is what changing it means.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn changed(&mut self) {
        self.revision += 1;
    }

    /// Point an existing key at a new entry, without a second copy of the key.
    ///
    /// Relocation moves a record that is already in the index: the key bytes
    /// are here, and they are also in the record being moved. Copying them out
    /// of the record to call [`set`](Self::set) puts a third copy in memory for
    /// the length of the call - which for a key of a few megabytes is a few
    /// megabytes nobody budgeted for. Returns false if the key is not here,
    /// which is the caller's signal that it lost a race.
    pub fn repoint(&mut self, key: &[u8], entry: IndexEntry) -> bool {
        match self.map.get_mut(key) {
            Some(slot) => {
                *slot = entry;
                self.revision += 1;
                true
            }
            None => false,
        }
    }

    /// Look up entry for `key`.
    #[must_use]
    pub fn get(&self, key: &[u8]) -> Option<&IndexEntry> {
        self.map.get(key)
    }

    /// Remove `key`. Returns `true` if it existed.
    pub fn remove(&mut self, key: &[u8]) -> bool {
        self.changed();
        self.map.remove(key).is_some()
    }

    /// Keys the table can hold before it grows.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.map.capacity()
    }

    /// Number of live entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// True if the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Iterate over `(key, entry)` pairs. Order is unspecified.
    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &IndexEntry)> {
        self.map.iter().map(|(k, v)| (k.as_slice(), v))
    }
}

impl Default for Index {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the fingerprint stored in an `IndexEntry`.
#[must_use]
pub fn fingerprint(key: &[u8]) -> u32 {
    #[allow(clippy::cast_possible_truncation)]
    let h = xxh3_64(key) as u32;
    h
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(seg: u16, off: u32, sz: u32, key: &[u8]) -> IndexEntry {
        IndexEntry {
            fingerprint: fingerprint(key),
            segment_id: seg,
            _pad: 0,
            offset: off,
            size: sz,
        }
    }

    #[test]
    fn index_entry_is_16_bytes() {
        assert_eq!(std::mem::size_of::<IndexEntry>(), 16);
    }

    #[test]
    fn test_index_set_get() {
        let mut idx = Index::new();
        let e = entry(0, 0, 128, b"mykey");
        idx.set(b"mykey".to_vec(), e);
        let got = idx.get(b"mykey").expect("should exist");
        assert_eq!(got.segment_id, 0);
        assert_eq!(got.offset, 0);
        assert_eq!(got.size, 128);
    }

    #[test]
    fn test_index_overwrite() {
        let mut idx = Index::new();
        idx.set(b"k".to_vec(), entry(0, 0, 128, b"k"));
        idx.set(b"k".to_vec(), entry(1, 256, 128, b"k"));
        let got = idx.get(b"k").expect("should exist");
        assert_eq!(got.segment_id, 1);
        assert_eq!(got.offset, 256);
    }

    #[test]
    fn test_index_remove() {
        let mut idx = Index::new();
        idx.set(b"k".to_vec(), entry(0, 0, 128, b"k"));
        assert!(idx.remove(b"k"));
        assert!(!idx.remove(b"k")); // already gone
        assert!(idx.get(b"k").is_none());
    }

    #[test]
    fn test_index_missing_key() {
        let idx = Index::new();
        assert!(idx.get(b"ghost").is_none());
    }

    #[test]
    fn test_index_len_and_is_empty() {
        let mut idx = Index::new();
        assert!(idx.is_empty());
        idx.set(b"a".to_vec(), entry(0, 0, 128, b"a"));
        idx.set(b"b".to_vec(), entry(0, 128, 128, b"b"));
        assert_eq!(idx.len(), 2);
        assert!(!idx.is_empty());
    }

    // ── proptest ─────────────────────────────────────────────────────────────

    proptest::proptest! {
        #[test]
        fn prop_index_lookup_consistency(
            ops in proptest::collection::vec(
                (
                    proptest::collection::vec(proptest::num::u8::ANY, 1..32),
                    proptest::num::u16::ANY,
                    proptest::num::u32::ANY,
                ),
                1..64,
            ),
        ) {
            let mut idx = Index::new();
            let mut expected: std::collections::HashMap<Vec<u8>, (u16, u32)> =
                std::collections::HashMap::new();

            for (key, seg, off) in &ops {
                let e = IndexEntry {
                    fingerprint: fingerprint(key),
                    segment_id:  *seg,
                    _pad:        0,
                    offset:      *off,
                    size:        128,
                };
                idx.set(key.clone(), e);
                expected.insert(key.clone(), (*seg, *off));
            }

            for (key, (seg, off)) in &expected {
                let got = idx.get(key).expect("must be present");
                proptest::prop_assert_eq!(got.segment_id, *seg);
                proptest::prop_assert_eq!(got.offset,     *off);
            }
        }
    }
}
