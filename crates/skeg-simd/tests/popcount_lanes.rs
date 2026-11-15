// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! The popcount kernels (Hamming, TQ1 AND-popcount) against an independent
//! u64 oracle, at the lengths where 16-bit lane accumulators wrap: 65,536
//! bytes (the four accumulators summed in one lane, 64 per 64-byte
//! iteration), 262,144 (one lane, 16 per 64-byte iteration), with tails that
//! are not a multiple of the 64-byte block.

use skeg_simd::{
    hamming_binary, hamming_binary_scalar, tq1_bitplane_score, tq1_bitplane_score_scalar,
};
#[cfg(target_arch = "aarch64")]
use skeg_simd::{hamming_binary_neon, tq1_bitplane_score_neon};

const LENS: [usize; 9] = [
    0,
    63,
    64,
    65_535,
    65_536,
    65_536 + 37,
    262_143,
    262_144,
    262_144 + 63,
];

fn popcount(a: &[u8], b: &[u8], op: fn(u8, u8) -> u8) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u64::from(op(x, y).count_ones()))
        .sum()
}

/// Every bit differing (the largest lane growth), and a pseudo-random pair.
fn pairs(n: usize) -> Vec<(&'static str, Vec<u8>, Vec<u8>)> {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s as u8
    };
    let r1: Vec<u8> = (0..n).map(|_| next()).collect();
    let r2: Vec<u8> = (0..n).map(|_| next()).collect();
    vec![
        ("ones-vs-zeros", vec![0xFF; n], vec![0x00; n]),
        ("ones-vs-ones", vec![0xFF; n], vec![0xFF; n]),
        ("random", r1, r2),
    ]
}

#[test]
fn hamming_is_exact_across_the_lane_bounds() {
    for n in LENS {
        for (name, a, b) in pairs(n) {
            let want = popcount(&a, &b, |x, y| x ^ y);
            assert_eq!(
                u64::from(hamming_binary(&a, &b)),
                want,
                "hamming_binary, {name}, {n} bytes"
            );
            assert_eq!(
                u64::from(hamming_binary_scalar(&a, &b)),
                want,
                "scalar, {name}, {n} bytes"
            );
            #[cfg(target_arch = "aarch64")]
            assert_eq!(
                u64::from(hamming_binary_neon(&a, &b)),
                want,
                "neon, {name}, {n} bytes"
            );
        }
    }
}

#[test]
fn tq1_and_popcount_is_exact_across_the_lane_bounds() {
    for n in LENS {
        for (name, plane, code) in pairs(n) {
            for b in [1u8, 3] {
                let planes: Vec<u8> = (0..b).flat_map(|_| plane.iter().copied()).collect();
                let and = popcount(&plane, &code, |x, y| x & y);
                let want = ((1u64 << b) - 1) * and;
                let want_pc = popcount(&code, &code, |x, y| x & y);
                let check = |(w, pc): (u64, u32), path: &str| {
                    assert_eq!(
                        (w, u64::from(pc)),
                        (want, want_pc),
                        "{path}, {name}, b={b}, {n} bytes"
                    );
                };
                check(
                    tq1_bitplane_score(&planes, b, n, &code),
                    "tq1_bitplane_score",
                );
                check(tq1_bitplane_score_scalar(&planes, b, n, &code), "scalar");
                #[cfg(target_arch = "aarch64")]
                check(tq1_bitplane_score_neon(&planes, b, n, &code), "neon");
            }
        }
    }
}

/// Every plane and code bit set: the largest weighted sum for `b` planes,
/// `8 * (2^b - 1)` per byte.
fn full_planes(b: u8) -> (Vec<u8>, Vec<u8>) {
    (vec![0xFF; usize::from(b)], vec![0xFF; 1])
}

#[test]
fn bitplane_score_is_exact_at_32_planes() {
    let (planes, code) = full_planes(32);
    let want = (8 * ((1u64 << 32) - 1), 8);
    assert_eq!(
        tq1_bitplane_score(&planes, 32, 1, &code),
        want,
        "tq1_bitplane_score"
    );
    assert_eq!(
        tq1_bitplane_score_scalar(&planes, 32, 1, &code),
        want,
        "scalar"
    );
    #[cfg(target_arch = "aarch64")]
    assert_eq!(tq1_bitplane_score_neon(&planes, 32, 1, &code), want, "neon");
}

#[test]
#[should_panic(expected = "tq1_bitplane_score over 33 planes")]
fn bitplane_score_refuses_33_planes() {
    let (planes, code) = full_planes(33);
    let _ = tq1_bitplane_score(&planes, 33, 1, &code);
}

#[test]
#[should_panic(expected = "tq1_bitplane_score over 33 planes")]
fn bitplane_score_scalar_refuses_33_planes() {
    let (planes, code) = full_planes(33);
    let _ = tq1_bitplane_score_scalar(&planes, 33, 1, &code);
}

#[cfg(target_arch = "aarch64")]
#[test]
#[should_panic(expected = "tq1_bitplane_score over 33 planes")]
fn bitplane_score_neon_refuses_33_planes() {
    let (planes, code) = full_planes(33);
    let _ = tq1_bitplane_score_neon(&planes, 33, 1, &code);
}
