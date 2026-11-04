// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! What does invalidating a cached key cost, and does that cost grow with how
//! much has been invalidated before it?
//!
//! The cache's queues are drained by eviction, so a store that stays under its
//! budget never drains them: a removal leaves a token behind. The cheap fix is
//! to walk the queues on every removal, which is bounded but O(queue) - and
//! quadratic under churn. This measures the shape rather than asserting a
//! threshold: what matters is that ns/op does not climb with the number of
//! cycles.
//!
//! Two shapes, because they are bounded by different things: with the map empty
//! the queues can be dropped whole, and with a live set they have to be
//! rebuilt around what is still there.
//!
//! `harness = false`, custom main. Raw output is the record; no CI threshold.

use std::time::Instant;

use skeg_core::cache::S3Fifo;

/// Budget large enough that nothing is ever evicted: eviction is the path this
/// bench is NOT about.
const BUDGET: usize = 64 << 20;

fn churn(cycles: usize, live: usize) -> (f64, usize, usize) {
    let mut c: S3Fifo<u32> = S3Fifo::new(BUDGET);
    for i in 0..live {
        c.insert(&(i as u64).to_le_bytes(), 1, 4);
    }
    let mut peak_stale = 0usize;
    let mut peak_tokens = 0usize;
    let t0 = Instant::now();
    for i in 0..cycles {
        let k = (1_000_000 + i as u64).to_le_bytes();
        c.insert(&k, 1, 4);
        c.remove(&k);
        let (tokens, _bytes, stale, _ceiling) = c.queue_state();
        peak_stale = peak_stale.max(stale);
        peak_tokens = peak_tokens.max(tokens);
    }
    let ns = t0.elapsed().as_secs_f64() * 1e9 / cycles as f64;
    (ns, peak_stale, peak_tokens)
}

fn main() {
    println!("cache remove churn ({} MiB budget)\n", BUDGET >> 20);
    println!(
        "   {:>8}  {:>6}  {:>9}  {:>12}  {:>12}",
        "cycles", "live", "ns/op", "peak stale B", "peak tokens"
    );
    for live in [0usize, 64] {
        for cycles in [1_000usize, 10_000, 100_000] {
            let (ns, stale, tokens) = churn(cycles, live);
            println!("   {cycles:>8}  {live:>6}  {ns:>9.1}  {stale:>12}  {tokens:>12}");
        }
    }
}
