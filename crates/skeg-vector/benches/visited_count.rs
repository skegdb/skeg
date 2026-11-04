// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_precision_loss)]
//! What the visited set costs a query: reporting how many nodes the walk
//! reached, and setting the bits it reaches.
//!
//! Both matter together, because keeping the count as the bits are set moves
//! the work from the first to the second: the report has to become free
//! without the walk paying for it.
//!
//! `harness = false`, custom main.

use std::hint::black_box;
use std::time::Instant;

use skeg_vector::VisitedBitset;

const ROUNDS: usize = 15;

fn main() {
    println!("visited count, {ROUNDS} rounds, median nanoseconds per count");
    println!(
        "  {:>10} {:>9} {:>8} {:>12} {:>14}",
        "capacity", "visited", "words", "count p50 ns", "set p50 ns/op"
    );
    for capacity in [10_000usize, 100_000, 1_000_000] {
        for visited in [64usize, 300, 4_000, capacity / 4] {
            if visited > capacity {
                continue;
            }
            let mut bits = VisitedBitset::new(capacity);
            let mut state = 0x2545_f491_4f6c_dd1du64;
            for _ in 0..visited {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                bits.test_and_set((state % capacity as u64) as u32);
            }
            let mut times = Vec::with_capacity(ROUNDS);
            for _ in 0..ROUNDS {
                let at = Instant::now();
                // One count is too short to time on its own.
                for _ in 0..1000 {
                    black_box(bits.count_set());
                }
                times.push(at.elapsed().as_nanos() as f64 / 1000.0);
            }
            times.sort_by(f64::total_cmp);
            // The walk's own cost: set every visited node again, over a
            // bitset that already holds them, then clear and repeat.
            let mut rows = Vec::with_capacity(visited);
            let mut walk = state;
            for _ in 0..visited {
                walk ^= walk << 13;
                walk ^= walk >> 7;
                walk ^= walk << 17;
                rows.push((walk % capacity as u64) as u32);
            }
            let mut sets = Vec::with_capacity(ROUNDS);
            for _ in 0..ROUNDS {
                let at = Instant::now();
                for _ in 0..100 {
                    for &row in &rows {
                        black_box(bits.test_and_set(row));
                    }
                }
                sets.push(at.elapsed().as_nanos() as f64 / (100.0 * visited as f64));
            }
            sets.sort_by(f64::total_cmp);
            println!(
                "  {capacity:>10} {visited:>9} {:>8} {:>12.0} {:>14.2}",
                capacity.div_ceil(64),
                times[times.len() / 2],
                sets[sets.len() / 2],
            );
        }
    }
}
