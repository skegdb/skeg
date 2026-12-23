// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Fuzz the reader of a segment's code cache.
//!
//! Entry point: `QuantizedVectors::from_tier_payload`, then `into_split`, as
//! an index open calls them. A malformed cache must return `None`, and one
//! that is accepted must answer for every row without reading past its end.
//! Half the inputs are a valid cache with bytes changed, which is how the
//! fuzzer gets past the lengths.

#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use skeg_vector::{QuantizedVectors, Space};

const DIM: usize = 8;
const ROWS: usize = 5;
const BITS: u8 = 2;

fn valid() -> &'static [u8] {
    static CACHE: OnceLock<Vec<u8>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let rows: Vec<f32> = (0..DIM * ROWS).map(|i| (i % 7) as f32 - 1.0).collect();
        QuantizedVectors::build_turboquant_split_streaming(ROWS, DIM, BITS, Space::L2, |emit| {
            rows.chunks_exact(DIM).for_each(&mut *emit);
            Ok(())
        })
        .unwrap()
        .tier_payload()
        .unwrap()
    })
}

fn open(cache: &[u8]) {
    for split in [None, Some(Space::Dot), Some(Space::L2)] {
        let Some(mut set) = QuantizedVectors::from_tier_payload(cache, DIM, BITS, ROWS) else {
            return;
        };
        if let Some(space) = split {
            match set.into_split(space) {
                Some(s) => set = s,
                None => return,
            }
        }
        let query = set.quantize_query(&[1.0; DIM]);
        for row in 0..ROWS {
            let _ = set.proxy(row, &query);
        }
    }
}

fuzz_target!(|data: &[u8]| {
    open(data);
    let mut cache = valid().to_vec();
    for edit in data.chunks_exact(3) {
        let at = usize::from(u16::from_le_bytes([edit[0], edit[1]])) % cache.len();
        cache[at] = edit[2];
    }
    open(&cache);
});
