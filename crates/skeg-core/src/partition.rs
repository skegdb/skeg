// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A share of a store's keys by hash, for a reader that cannot hold the
//! whole key index at once.
//!
//! A key's bucket is the top byte of `xxh3_64(key)`: every version of a key,
//! its tombstones included, lands in the same bucket. A shard routes by the
//! same hash modulo the shard count, its low bits for a power of two, so the
//! keys of one shard still spread over every bucket.

#![deny(unsafe_code)]

use xxhash_rust::xxh3::xxh3_64;

/// How many buckets a store's keys are counted in; the most partitions.
pub const KEY_BUCKETS: usize = 256;

/// Keys and key bytes counted per bucket.
pub type BucketCounts = [(u64, u64); KEY_BUCKETS];

/// The bucket of a key whose `xxh3_64` is `hash`.
#[must_use]
pub fn bucket_of_hash(hash: u64) -> usize {
    (hash >> 56) as usize
}

/// The bucket of `key`.
#[must_use]
pub fn bucket_of(key: &[u8]) -> usize {
    bucket_of_hash(xxh3_64(key))
}

/// Count one key of `len` bytes whose hash is `hash`.
pub fn count(buckets: &mut BucketCounts, hash: u64, len: u64) {
    let b = &mut buckets[bucket_of_hash(hash)];
    b.0 = b.0.saturating_add(1);
    b.1 = b.1.saturating_add(len);
}

/// Partition `part` of `of`: the buckets `b` with `b % of == part`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyPartition {
    part: u16,
    of: u16,
}

impl KeyPartition {
    /// Every key.
    pub const WHOLE: Self = Self { part: 0, of: 1 };

    /// `None` unless `of` is a power of two up to [`KEY_BUCKETS`] and `part`
    /// is below it.
    #[must_use]
    pub fn new(part: u16, of: u16) -> Option<Self> {
        (of.is_power_of_two() && usize::from(of) <= KEY_BUCKETS && part < of)
            .then_some(Self { part, of })
    }

    #[must_use]
    pub fn part(self) -> u16 {
        self.part
    }

    #[must_use]
    pub fn of(self) -> u16 {
        self.of
    }

    #[must_use]
    pub fn holds_bucket(self, bucket: usize) -> bool {
        bucket % usize::from(self.of) == usize::from(self.part)
    }

    #[must_use]
    pub fn holds_hash(self, hash: u64) -> bool {
        self.holds_bucket(bucket_of_hash(hash))
    }

    #[must_use]
    pub fn holds(self, key: &[u8]) -> bool {
        self.of == 1 || self.holds_hash(xxh3_64(key))
    }

    /// The keys and key bytes `buckets` count in this partition.
    #[must_use]
    pub fn sum(self, buckets: &BucketCounts) -> (u64, u64) {
        buckets
            .iter()
            .enumerate()
            .filter(|(b, _)| self.holds_bucket(*b))
            .fold((0u64, 0u64), |(k, kb), (_, (n, bytes))| {
                (k.saturating_add(*n), kb.saturating_add(*bytes))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_partitions_of_a_count_cover_every_key_once() {
        for of in [1u16, 2, 4, 64, 256] {
            for k in 0..2_000u32 {
                let key = k.to_le_bytes();
                let held = (0..of)
                    .filter(|p| KeyPartition::new(*p, of).unwrap().holds(&key))
                    .count();
                assert_eq!(held, 1, "key {k} in {held} of {of}");
            }
        }
    }

    #[test]
    fn only_powers_of_two_up_to_the_buckets_partition() {
        assert!(KeyPartition::new(0, 3).is_none());
        assert!(KeyPartition::new(0, 512).is_none());
        assert!(KeyPartition::new(4, 4).is_none());
        assert_eq!(KeyPartition::new(0, 1), Some(KeyPartition::WHOLE));
    }

    #[test]
    fn the_keys_of_one_shard_spread_over_every_partition() {
        // Shard 0 of 2 by the hash's low bits: its keys reach both halves.
        let mut seen = [0u32; 4];
        for k in 0..4_000u32 {
            let key = k.to_le_bytes();
            if xxh3_64(&key) % 2 == 0 {
                seen[bucket_of(&key) % 4] += 1;
            }
        }
        assert!(seen.iter().all(|n| *n > 400), "{seen:?}");
    }
}
