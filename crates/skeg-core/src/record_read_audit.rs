// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Experiments only: no production GET or decoder is changed.
use super::*;
use bytes::Bytes;
use std::hint::black_box;

fn extract(buf: Vec<u8>, mode: usize) -> Result<Bytes, crate::Error> {
    if mode == 0 {
        return Ok(Bytes::from(decode_record(&buf)?.value));
    }
    let record = decode_record_ref(&buf)?;
    // Experimental policy only: bound retained overhead absolutely AND
    // relative to small values. Capacity is the owned allocation, not len.
    let excess = buf.capacity().saturating_sub(record.value.len());
    if mode == 1 || (mode == 3 && excess > (record.value.len() / 8).min(256)) {
        return Ok(Bytes::copy_from_slice(record.value));
    }
    let start = HEADER_SIZE + record.key.len();
    let end = start + record.value.len();
    Ok(Bytes::from(buf).slice(start..end))
}

#[test]
fn experimental_value_extraction_preserves_bytes_and_crc_errors() {
    for (key_len, value_len) in [(64, 32768), (64, 32), (1024 * 1024, 32), (64, 0)] {
        let value = vec![7; value_len];
        let encoded = encode_record(&vec![3; key_len], &value, RecordKind::Scalar, 123);
        for mode in 0..4 {
            assert_eq!(extract(encoded.clone(), mode).unwrap().as_ref(), value);
            let mut corrupt = encoded.clone();
            corrupt[4] ^= 1; // timestamp participates in CRC even for empty values
            assert!(matches!(
                extract(corrupt, mode),
                Err(crate::Error::CrcMismatch { .. })
            ));
            assert!(extract(encoded[..HEADER_SIZE - 1].to_vec(), mode).is_err());
        }
    }
}

#[test]
#[ignore = "release diagnostic: extraction only, not disk or end-to-end GET"]
fn profile_value_extraction_memory_and_time() {
    use crate::counting_allocator::{live_bytes, peak_bytes, reset_peak};
    use std::time::Instant;
    println!("key_bytes,value_bytes,mode,peak_bytes,result_bytes,median_ns");
    for (key_len, value_len) in [
        (64, 32768),
        (64, 32),
        (64, 1024 * 1024),
        (1024 * 1024, 32),
        (64, 0),
    ] {
        let value = vec![7; value_len];
        let encoded = encode_record(&vec![3; key_len], &value, RecordKind::Scalar, 123);
        let mut times: [Vec<u128>; 4] = std::array::from_fn(|_| Vec::new());
        for round in 0..23 {
            for offset in 0..4 {
                let mode = (round + offset) % 4;
                let started = Instant::now();
                // Clone simulates ownership of a freshly read raw record;
                // this is memory work, not a claim about pread latency.
                let result = extract(black_box(encoded.clone()), mode).unwrap();
                let elapsed = started.elapsed().as_nanos();
                assert_eq!(black_box(&result).as_ref(), value);
                if round >= 3 {
                    times[mode].push(elapsed);
                }
            }
        }
        for mode in 0..4 {
            let before = live_bytes();
            reset_peak();
            let result = extract(black_box(encoded.clone()), mode).unwrap();
            let peak = peak_bytes() - before;
            let retained = live_bytes() - before;
            assert_eq!(black_box(&result).as_ref(), value);
            times[mode].sort_unstable();
            println!(
                "{key_len},{value_len},{mode},{peak},{retained},{}",
                times[mode][times[mode].len() / 2]
            );
            drop(result);
        }
    }
}
