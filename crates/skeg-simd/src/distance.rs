// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Distance kernels: cosine, dot and Euclidean over f32, dot over i8, and
//! Hamming over packed binary codes. A per-architecture kernel keeps its
//! scalar reference next to its NEON, AVX2 and AVX-512 counterparts, because
//! a technique fix lands on all of them at once.

/// Cosine similarity of two equal-length f32 slices. Result in `[-1.0, 1.0]`.
///
/// Sums in f64: one accumulator over the whole row would lose up to
/// `len * 2^-24` of each f32 sum, past 1e-3 at 65,536 dims.
#[must_use]
pub fn cosine_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    finish_scalar(a, na.sqrt() as f32, dot, nb)
}

/// The scalar kernels' end, in f64, where the products of any finite f32 are
/// normal and 65,536 of their sums stay far from overflow. Only the norm of
/// `a`, handed over as f32, can be short: when it is not a normal f32 it is
/// taken again from `a`.
fn finish_scalar(a: &[f32], a_norm: f32, dot: f64, nb: f64) -> f32 {
    let a_norm = if a_norm.is_normal() {
        f64::from(a_norm)
    } else {
        a.iter()
            .map(|x| f64::from(*x) * f64::from(*x))
            .sum::<f64>()
            .sqrt()
    };
    let denom = a_norm * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Smallest norm of a `len`-long row whose f32 sums keep f32 accuracy. A
/// product or square below the normal range loses up to 2^-150, so `len` of
/// them lose up to `len * 2^-150`: 2^-24 of a squared norm of
/// `len * f32::MIN_POSITIVE`, and of any product of two norms at least this.
fn least_norm(len: usize) -> f32 {
    (len as f32 * f32::MIN_POSITIVE).sqrt()
}

/// `dot / (a_norm * b_norm)` when every f32 sum held its value. An admitted
/// row can still push a sum past `f32::MAX` at the top of the admitted lengths,
/// or lose its small terms below the normal range at the bottom, and then the
/// cosine is taken again in `f64`, where the products of any finite f32 are
/// normal.
fn finish_cosine(a: &[f32], b: &[f32], dot: f32, a_norm: f32, b_norm: f32) -> f32 {
    let denom = a_norm * b_norm;
    let least = least_norm(a.len());
    if a_norm >= least && b_norm >= least && denom.is_finite() && dot.is_finite() {
        dot / denom
    } else {
        cosine_f64(a, b)
    }
}

#[cold]
fn cosine_f64(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Euclidean distance of two equal-length f32 slices, finite for any two rows
/// whose squared norms are.
///
/// The square of the distance can pass `f32::MAX` where the distance does
/// not, and then it is taken again in `f64`.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn l2_f32(a: &[f32], b: &[f32]) -> f32 {
    let sum = l2_squared_f32(a, b);
    if sum.is_finite() {
        sum.sqrt()
    } else {
        l2_f64(a, b)
    }
}

#[cold]
fn l2_f64(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = f64::from(*x) - f64::from(*y);
            d * d
        })
        .sum::<f64>()
        .sqrt() as f32
}

/// Longest input a popcount kernel answers exactly: the result is a u32 and
/// each byte adds at most 8.
pub const MAX_POPCOUNT_BYTES: usize = (u32::MAX / 8) as usize;

/// Panics past [`MAX_POPCOUNT_BYTES`], before any byte is read.
pub(crate) fn assert_popcount_domain(len: usize) {
    assert!(
        len <= MAX_POPCOUNT_BYTES,
        "popcount over {len} bytes: the u32 result is exact up to {MAX_POPCOUNT_BYTES}"
    );
}

/// Hamming distance (popcount of XOR) of two equal-length byte slices.
///
/// # Panics
///
/// Past [`MAX_POPCOUNT_BYTES`].
#[must_use]
pub fn hamming_binary_scalar(a: &[u8], b: &[u8]) -> u32 {
    assert_popcount_domain(a.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x ^ y).count_ones())
        .sum()
}

/// Dot product of two equal-length i8 slices, accumulated in i32.
#[must_use]
pub fn dot_int8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| i32::from(*x) * i32::from(*y))
        .sum()
}

/// Cosine similarity, NEON. 16 f32 per iteration over 4 independent
/// accumulator groups to hide FMA latency (the f32 reduction is not
/// auto-vectorized because float addition is non-associative).
#[cfg(target_arch = "aarch64")]
#[must_use]
pub fn cosine_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    // The loop bound comes from `a`, the loads come from both: a shorter `b`
    // would be read past its end. The dispatcher checks this; a caller reaching
    // the kernel directly does not go through the dispatcher.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = a.len();
    let block = n - (n % 16);
    let mut i = 0;
    // SAFETY: each `vld1q_f32` reads 4 f32 at offset `i + k*4 < block <= n`, in
    // bounds for both slices (caller guarantees `a.len() == b.len()`). Reads
    // only, no aliasing. NEON is baseline on aarch64.
    let (mut sdot, mut sna, mut snb) = unsafe {
        let mut dot = [vdupq_n_f32(0.0); 4];
        let mut na = [vdupq_n_f32(0.0); 4];
        let mut nb = [vdupq_n_f32(0.0); 4];
        while i < block {
            for k in 0..4 {
                let va = vld1q_f32(a.as_ptr().add(i + k * 4));
                let vb = vld1q_f32(b.as_ptr().add(i + k * 4));
                dot[k] = vfmaq_f32(dot[k], va, vb);
                na[k] = vfmaq_f32(na[k], va, va);
                nb[k] = vfmaq_f32(nb[k], vb, vb);
            }
            i += 16;
        }
        let dot = vaddq_f32(vaddq_f32(dot[0], dot[1]), vaddq_f32(dot[2], dot[3]));
        let na = vaddq_f32(vaddq_f32(na[0], na[1]), vaddq_f32(na[2], na[3]));
        let nb = vaddq_f32(vaddq_f32(nb[0], nb[1]), vaddq_f32(nb[2], nb[3]));
        (vaddvq_f32(dot), vaddvq_f32(na), vaddvq_f32(nb))
    };
    for i in i..n {
        sdot += a[i] * b[i];
        sna += a[i] * a[i];
        snb += b[i] * b[i];
    }
    finish_cosine(a, b, sdot, sna.sqrt(), snb.sqrt())
}

/// Cosine similarity, AVX2 plus FMA. Four independent accumulator groups
/// consume 32 f32 values per iteration, avoiding a dependency chain through
/// the FMA latency. The caller must check CPU support before calling it.
///
/// # Safety
///
/// The current CPU must support AVX2 and FMA, and both slices must have the
/// same length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse3")]
#[must_use]
pub unsafe fn cosine_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    // The loop bound comes from `a`, the loads come from both: a shorter `b`
    // would be read past its end. The dispatcher checks this; a caller reaching
    // the kernel directly does not go through the dispatcher.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm256_add_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };

    let n = a.len();
    let block = n - (n % 32);
    let mut i = 0;
    // SAFETY: the caller selected AVX2 and FMA at runtime. Each load reads 8
    // f32 values at `i + k*8 < block <= a.len() == b.len()`. The slices are
    // read-only and unaligned loads accept every valid slice alignment.
    let (mut sdot, mut sna, mut snb) = unsafe {
        let mut dot = [_mm256_setzero_ps(); 4];
        let mut na = [_mm256_setzero_ps(); 4];
        let mut nb = [_mm256_setzero_ps(); 4];
        while i < block {
            for k in 0..4 {
                let va = _mm256_loadu_ps(a.as_ptr().add(i + k * 8));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i + k * 8));
                dot[k] = _mm256_fmadd_ps(va, vb, dot[k]);
                na[k] = _mm256_fmadd_ps(va, va, na[k]);
                nb[k] = _mm256_fmadd_ps(vb, vb, nb[k]);
            }
            i += 32;
        }

        let reduce = |acc: [std::arch::x86_64::__m256; 4]| {
            let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            let sum = _mm_add_ps(sum, _mm_movehdup_ps(sum));
            _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehl_ps(sum, sum)))
        };
        (reduce(dot), reduce(na), reduce(nb))
    };
    for i in i..n {
        sdot += a[i] * b[i];
        sna += a[i] * a[i];
        snb += b[i] * b[i];
    }
    finish_cosine(a, b, sdot, sna.sqrt(), snb.sqrt())
}

/// Bytes per flush of the NEON popcount accumulators. A u16 lane gains at
/// most 16 per 64-byte iteration (`vpadalq_u8` adds two byte counts of at
/// most 8 each), so it stays exact for 4,095 iterations (65,520).
#[cfg(target_arch = "aarch64")]
const NEON_POPCOUNT_FLUSH: usize = 4095 * 64;

/// Hamming distance, NEON. 64 bytes per iteration: `vcntq_u8` per-byte
/// popcount, widening-accumulated into u16 lanes; each accumulator is widened
/// on its own into the u32 sum every 4,095 iterations, before a u16 lane
/// can overflow.
///
/// # Panics
///
/// On slices of different lengths, or past [`MAX_POPCOUNT_BYTES`].
#[cfg(target_arch = "aarch64")]
#[must_use]
pub fn hamming_binary_neon(a: &[u8], b: &[u8]) -> u32 {
    // The loop bound comes from `a`, the loads come from both: a shorter `b`
    // would be read past its end. The dispatcher checks this; a caller reaching
    // the kernel directly does not go through the dispatcher.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    assert_popcount_domain(a.len());
    // SAFETY: lengths are equal (asserted above).
    unsafe { byte_popcount_neon(a, b, false) }
}

/// Count set bits after either XOR or AND, NEON.
///
/// # Safety
///
/// Both slices must have the same length. The result is exact up to
/// [`MAX_POPCOUNT_BYTES`]; the callers check it.
#[cfg(target_arch = "aarch64")]
unsafe fn byte_popcount_neon(a: &[u8], b: &[u8], and: bool) -> u32 {
    use std::arch::aarch64::{
        vaddlvq_u16, vandq_u8, vcntq_u8, vdupq_n_u16, veorq_u8, vld1q_u8, vpadalq_u8,
    };
    let n = a.len();
    let block = n - (n % 64);
    let mut i = 0;
    let mut sum = 0u32;
    while i < block {
        let end = block.min(i + NEON_POPCOUNT_FLUSH);
        // SAFETY: each `vld1q_u8` reads 16 bytes at offset `i + k*16 < block
        // <= n`, in bounds for both slices (equal lengths, the caller's
        // contract). Reads only.
        unsafe {
            let mut acc = [vdupq_n_u16(0); 4];
            while i < end {
                for (k, acc_k) in acc.iter_mut().enumerate() {
                    let va = vld1q_u8(a.as_ptr().add(i + k * 16));
                    let vb = vld1q_u8(b.as_ptr().add(i + k * 16));
                    let bits = if and {
                        vandq_u8(va, vb)
                    } else {
                        veorq_u8(va, vb)
                    };
                    *acc_k = vpadalq_u8(*acc_k, vcntq_u8(bits));
                }
                i += 64;
            }
            // Widened one accumulator at a time: two of them summed in u16
            // could wrap.
            for acc_k in acc {
                sum += vaddlvq_u16(acc_k);
            }
        }
    }
    // Up to three 16-byte chunks left: a u16 lane gains at most 48.
    if i + 16 <= n {
        // SAFETY: each load reads 16 bytes at `i + 16 <= n`, in bounds for
        // both slices (equal lengths). Reads only.
        unsafe {
            let mut acc = vdupq_n_u16(0);
            while i + 16 <= n {
                let va = vld1q_u8(a.as_ptr().add(i));
                let vb = vld1q_u8(b.as_ptr().add(i));
                let bits = if and {
                    vandq_u8(va, vb)
                } else {
                    veorq_u8(va, vb)
                };
                acc = vpadalq_u8(acc, vcntq_u8(bits));
                i += 16;
            }
            sum += vaddlvq_u16(acc);
        }
    }
    for i in i..n {
        sum += if and {
            (a[i] & b[i]).count_ones()
        } else {
            (a[i] ^ b[i]).count_ones()
        };
    }
    sum
}

/// Count set bits after either XOR or AND, 64 bytes per iteration with AVX2.
/// `vpshufb` performs a nibble lookup in each 128-bit lane and `vpsadbw`
/// reduces byte counts into four independent u64 lanes.
///
/// # Safety
///
/// The current CPU must support AVX2, and both slices must have the same
/// length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn byte_popcount_avx2(a: &[u8], b: &[u8], and: bool) -> u32 {
    assert_popcount_domain(a.len());
    use std::arch::x86_64::{
        _mm256_add_epi8, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256, _mm256_sad_epu8,
        _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8,
        _mm256_srli_epi16, _mm256_storeu_si256, _mm256_xor_si256,
    };

    let block = a.len() - (a.len() % 64);
    let mut i = 0;
    // SAFETY: the caller selected AVX2. The two loads at `i + k * 32` are
    // bounded by `block <= a.len() == b.len()`, and all stores target the
    // local four-lane reduction buffer.
    let total = unsafe {
        let nibble_counts = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );
        let mask = _mm256_set1_epi8(0x0f);
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_si256();
        while i < block {
            for k in 0..2 {
                let va = _mm256_loadu_si256(a.as_ptr().add(i + k * 32).cast());
                let vb = _mm256_loadu_si256(b.as_ptr().add(i + k * 32).cast());
                let combined = if and {
                    _mm256_and_si256(va, vb)
                } else {
                    _mm256_xor_si256(va, vb)
                };
                let low = _mm256_and_si256(combined, mask);
                let high = _mm256_and_si256(_mm256_srli_epi16(combined, 4), mask);
                let counts = _mm256_add_epi8(
                    _mm256_shuffle_epi8(nibble_counts, low),
                    _mm256_shuffle_epi8(nibble_counts, high),
                );
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(counts, zero));
            }
            i += 64;
        }
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
        lanes.into_iter().sum::<u64>()
    };
    // SAFETY: AVX2 and equal lengths are this function's contract.
    let total = if a.len() - i >= 16 {
        total + unsafe { popcount_chunks_avx2(a, b, &mut i, and) }
    } else {
        total
    };
    let tail: u64 = a[i..]
        .iter()
        .zip(&b[i..])
        .map(|(&x, &y)| {
            u64::from(if and {
                (x & y).count_ones()
            } else {
                (x ^ y).count_ones()
            })
        })
        .sum();
    (total + tail) as u32
}

/// Per-64-bit-lane bit counts of `v`, AVX2: a nibble lookup per byte, then
/// `vpsadbw` sums each 8-byte group.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn popcnt_u64x4_avx2(v: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        _mm256_add_epi8, _mm256_and_si256, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
    };
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let mask = _mm256_set1_epi8(0x0f);
    let low = _mm256_and_si256(v, mask);
    let high = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
    let counts = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, low),
        _mm256_shuffle_epi8(lut, high),
    );
    _mm256_sad_epu8(counts, _mm256_setzero_si256())
}

/// The 128-bit form of [`popcnt_u64x4_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn popcnt_u64x2_sse(v: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::{
        _mm_add_epi8, _mm_and_si128, _mm_sad_epu8, _mm_set1_epi8, _mm_setr_epi8, _mm_setzero_si128,
        _mm_shuffle_epi8, _mm_srli_epi16,
    };
    let lut = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    let mask = _mm_set1_epi8(0x0f);
    let low = _mm_and_si128(v, mask);
    let high = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    let counts = _mm_add_epi8(_mm_shuffle_epi8(lut, low), _mm_shuffle_epi8(lut, high));
    _mm_sad_epu8(counts, _mm_setzero_si128())
}

/// Counts the remaining whole 32- and 16-byte chunks after the 64-byte loop
/// of [`byte_popcount_avx2`] (at most one of each), advancing `i`.
///
/// # Safety
///
/// The current CPU must support AVX2, and both slices must have the same
/// length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn popcount_chunks_avx2(a: &[u8], b: &[u8], i: &mut usize, and: bool) -> u64 {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_loadu_si128, _mm_storeu_si128, _mm_xor_si128, _mm256_and_si256,
        _mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256,
    };
    let n = a.len();
    let mut total = 0u64;
    // SAFETY: each load reads 32 (or 16) bytes at `*i + 32 <= n` (or
    // `*i + 16 <= n`), in bounds for both slices. Stores target local arrays.
    unsafe {
        if *i + 32 <= n {
            let va = _mm256_loadu_si256(a.as_ptr().add(*i).cast());
            let vb = _mm256_loadu_si256(b.as_ptr().add(*i).cast());
            let bits = if and {
                _mm256_and_si256(va, vb)
            } else {
                _mm256_xor_si256(va, vb)
            };
            let mut l = [0u64; 4];
            _mm256_storeu_si256(l.as_mut_ptr().cast(), popcnt_u64x4_avx2(bits));
            total += l.iter().sum::<u64>();
            *i += 32;
        }
        if *i + 16 <= n {
            let va = _mm_loadu_si128(a.as_ptr().add(*i).cast());
            let vb = _mm_loadu_si128(b.as_ptr().add(*i).cast());
            let bits = if and {
                _mm_and_si128(va, vb)
            } else {
                _mm_xor_si128(va, vb)
            };
            let mut l = [0u64; 2];
            _mm_storeu_si128(l.as_mut_ptr().cast(), popcnt_u64x2_sse(bits));
            total += l.iter().sum::<u64>();
            *i += 16;
        }
    }
    total
}

/// Hamming distance (popcount of XOR), AVX2.
///
/// # Safety
///
/// The current CPU must support AVX2, and both slices must have the same
/// length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[must_use]
pub unsafe fn hamming_binary_avx2(a: &[u8], b: &[u8]) -> u32 {
    // `byte_popcount_*` bounds itself by `a.len()` and loads from both.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    // SAFETY: forwarded from this function's contract.
    unsafe { byte_popcount_avx2(a, b, false) }
}

/// `popcount(a AND b)`, AVX2. Used by the TQ1 bit-plane proxy.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[must_use]
pub(crate) unsafe fn and_popcnt_avx2(a: &[u8], b: &[u8]) -> u32 {
    // SAFETY: forwarded from this function's contract.
    unsafe { byte_popcount_avx2(a, b, true) }
}

/// Count set bits after either XOR or AND, 64 bytes per iteration with
/// AVX-512. `VPOPCNTDQ` popcounts each 64-bit lane directly - no nibble-LUT
/// shuffle trick needed, since this ISA adds the instruction AVX2 lacks
/// instead of just wider registers for the same trick.
///
/// # Safety
///
/// The current CPU must support AVX-512F/BW/VPOPCNTDQ, and both slices must
/// have the same length.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq")]
unsafe fn byte_popcount_avx512(a: &[u8], b: &[u8], and: bool) -> u32 {
    assert_popcount_domain(a.len());
    use std::arch::x86_64::{
        _mm512_add_epi64, _mm512_and_si512, _mm512_loadu_si512, _mm512_maskz_loadu_epi8,
        _mm512_popcnt_epi64, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_xor_si512,
    };

    let block = a.len() - (a.len() % 64);
    let mut i = 0;
    // SAFETY: the caller selected AVX-512F/BW/VPOPCNTDQ. Each full load reads
    // 64 bytes at `i < block <= a.len() == b.len()`; the masked loads enable
    // only the `a.len() - i < 64` live bytes. `lanes` is a fully-initialised
    // stack array read back immediately.
    let total = unsafe {
        let mut acc = _mm512_setzero_si512();
        while i < block {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast());
            let combined = if and {
                _mm512_and_si512(va, vb)
            } else {
                _mm512_xor_si512(va, vb)
            };
            // Popcount of each 64-bit (8-byte) lane; summing all 8 lanes
            // gives the popcount of the whole 64-byte register.
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(combined));
            i += 64;
        }
        // The last partial chunk is a masked load: masked-off bytes are not
        // read, so nothing past the slices is touched.
        if i < a.len() {
            let mask = (1u64 << (a.len() - i)) - 1;
            let va = _mm512_maskz_loadu_epi8(mask, a.as_ptr().add(i).cast());
            let vb = _mm512_maskz_loadu_epi8(mask, b.as_ptr().add(i).cast());
            let combined = if and {
                _mm512_and_si512(va, vb)
            } else {
                _mm512_xor_si512(va, vb)
            };
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(combined));
        }
        let mut lanes = [0u64; 8];
        _mm512_storeu_si512(lanes.as_mut_ptr().cast(), acc);
        lanes.into_iter().sum::<u64>()
    };
    total as u32
}

/// Hamming distance (popcount of XOR), AVX-512.
///
/// # Safety
///
/// The current CPU must support AVX-512F/BW/VPOPCNTDQ, and both slices must
/// have the same length.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq")]
#[must_use]
pub unsafe fn hamming_binary_avx512(a: &[u8], b: &[u8]) -> u32 {
    // `byte_popcount_*` bounds itself by `a.len()` and loads from both.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    // SAFETY: forwarded from this function's contract.
    unsafe { byte_popcount_avx512(a, b, false) }
}

/// `popcount(a AND b)`, AVX-512. Used by the TQ1 bit-plane proxy.
///
/// # Safety
///
/// The current CPU must support AVX-512F/BW/VPOPCNTDQ, and both slices must
/// have the same length.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq")]
pub(crate) unsafe fn and_popcnt_avx512(a: &[u8], b: &[u8]) -> u32 {
    // SAFETY: forwarded from this function's contract.
    unsafe { byte_popcount_avx512(a, b, true) }
}

/// `popcount(a AND b)` over equal-length byte slices, NEON. Used by the TQ1
/// bit-plane proxy.
///
/// # Panics
///
/// On slices of different lengths, or past [`MAX_POPCOUNT_BYTES`].
#[cfg(target_arch = "aarch64")]
#[must_use]
pub(crate) fn and_popcnt_neon(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    assert_popcount_domain(a.len());
    // SAFETY: lengths are equal (asserted above).
    unsafe { byte_popcount_neon(a, b, true) }
}

/// Dot product of i8 slices, NEON. 64 i8 per iteration over 4 independent
/// accumulators to hide `vpadalq` latency.
///
/// Uses baseline NEON (`vmull_s8` widening multiply + `vpadalq_s16` pairwise
/// accumulate). The `dotprod` extension (`vdotq_s32`, one instruction instead
/// of three) is still unstable in `std::arch`; switch to it once stabilized.
#[cfg(target_arch = "aarch64")]
#[must_use]
pub fn dot_int8_neon(a: &[i8], b: &[i8]) -> i32 {
    // The loop bound comes from `a`, the loads come from both: a shorter `b`
    // would be read past its end. The dispatcher checks this; a caller reaching
    // the kernel directly does not go through the dispatcher.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vdupq_n_s32, vget_high_s8, vget_low_s8, vld1q_s8, vmull_s8,
        vpadalq_s16,
    };
    let n = a.len();
    let block = n - (n % 64);
    let mut i = 0;
    // SAFETY: each `vld1q_s8` reads 16 i8 at offset `i + k*16 < block <= n`, in
    // bounds for both slices (`a.len() == b.len()`). Reads only. NEON is
    // baseline on aarch64. `vmull_s8` cannot overflow i16 (127*127 = 16129).
    let mut sum = unsafe {
        let mut acc = [vdupq_n_s32(0); 4];
        while i < block {
            for (k, acc_k) in acc.iter_mut().enumerate() {
                let va = vld1q_s8(a.as_ptr().add(i + k * 16));
                let vb = vld1q_s8(b.as_ptr().add(i + k * 16));
                *acc_k = vpadalq_s16(*acc_k, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
                *acc_k = vpadalq_s16(*acc_k, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
            }
            i += 64;
        }
        let acc = vaddq_s32(vaddq_s32(acc[0], acc[1]), vaddq_s32(acc[2], acc[3]));
        vaddvq_s32(acc)
    };
    for i in i..n {
        sum += i32::from(a[i]) * i32::from(b[i]);
    }
    sum
}

/// Dot product of i8 slices via the `sdot` instruction (`FEAT_DotProd)`: one
/// instruction performs sixteen i8 multiply-accumulates into i32 lanes, where
/// the baseline-NEON path needs three (`vmull`, two `vpadalq`). 64 i8 per
/// iteration over 4 independent accumulators.
///
/// `vdotq_s32` is still unstable in `std::arch` (`stdarch_neon_dotprod`), so
/// the instruction is emitted with inline asm; switch to the intrinsic once
/// it stabilises.
///
/// # Safety
///
/// The current CPU must support the `dotprod` extension
/// (`is_aarch64_feature_detected!("dotprod")`), and both slices must have the
/// same length.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[must_use]
pub unsafe fn dot_int8_sdot(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::aarch64::{int8x16_t, vaddq_s32, vaddvq_s32, vdupq_n_s32, vld1q_s8};
    use std::arch::asm;
    let n = a.len();
    let block = n - (n % 64);
    let mut i = 0;
    // SAFETY: each `vld1q_s8` reads 16 i8 at offset `i + k*16 < block <= n`,
    // in bounds for both slices (`a.len() == b.len()`). Reads only. The asm
    // is a single register-to-register `sdot`, no memory, no stack.
    let mut sum = unsafe {
        let mut acc = [vdupq_n_s32(0); 4];
        while i < block {
            for (k, acc_k) in acc.iter_mut().enumerate() {
                let va: int8x16_t = vld1q_s8(a.as_ptr().add(i + k * 16));
                let vb: int8x16_t = vld1q_s8(b.as_ptr().add(i + k * 16));
                asm!(
                    "sdot {acc:v}.4s, {va:v}.16b, {vb:v}.16b",
                    acc = inout(vreg) *acc_k,
                    va = in(vreg) va,
                    vb = in(vreg) vb,
                    options(pure, nomem, nostack)
                );
            }
            i += 64;
        }
        let acc = vaddq_s32(vaddq_s32(acc[0], acc[1]), vaddq_s32(acc[2], acc[3]));
        vaddvq_s32(acc)
    };
    for i in i..n {
        sum += i32::from(a[i]) * i32::from(b[i]);
    }
    sum
}

/// Dot product of i8 slices, AVX2. Widened i16 products are pairwise summed
/// into i32 lanes before reduction, so every intermediate is exact.
///
/// # Safety
///
/// The current CPU must support AVX2, and both slices must have the same
/// length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[must_use]
pub unsafe fn dot_int8_avx2(a: &[i8], b: &[i8]) -> i32 {
    // The loop bound comes from `a`, the loads come from both: a shorter `b`
    // would be read past its end. The dispatcher checks this; a caller reaching
    // the kernel directly does not go through the dispatcher.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mullo_epi16, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_storeu_si256,
    };

    let block = a.len() - (a.len() % 64);
    let mut i = 0;
    // SAFETY: the caller selected AVX2. Each 256-bit load reads 32 i8 values
    // at `i + k*32 < block <= a.len() == b.len()`. Products fit in i16 and
    // `_mm256_madd_epi16` widens their pair sums to i32.
    let reduced = unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_si256(); 2];
        while i < block {
            for (k, slot) in acc.iter_mut().enumerate() {
                let va = _mm256_loadu_si256(a.as_ptr().add(i + k * 32).cast());
                let vb = _mm256_loadu_si256(b.as_ptr().add(i + k * 32).cast());
                let products = |va, vb| _mm256_madd_epi16(_mm256_mullo_epi16(va, vb), ones);
                let low = products(
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(va)),
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vb)),
                );
                let high = products(
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256(va, 1)),
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vb, 1)),
                );
                *slot = _mm256_add_epi32(*slot, _mm256_add_epi32(low, high));
            }
            i += 64;
        }
        let sum = _mm256_add_epi32(acc[0], acc[1]);
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
        lanes.into_iter().sum()
    };
    let mut sum = reduced;
    for i in i..a.len() {
        sum += i32::from(a[i]) * i32::from(b[i]);
    }
    sum
}

/// Dot product of two i8 slices, AVX-512 VNNI. `_mm512_dpbusd_epi32` computes
/// four-byte-group `unsigned * signed -> i32` dot products in one
/// instruction - the ISA gives us an actual multiply-accumulate instruction
/// here, not just wider registers for AVX2's widen-then-`vpmaddwd` trick.
///
/// `dpbusd` requires its first byte operand unsigned and its second signed,
/// but `dot_int8` has two *signed* operands. Standard fixup: flipping the
/// sign bit of every byte of `a` (`XOR 0x80`) reinterprets it as the unsigned
/// value `u8 = i8 + 128` (mod 256) without changing any bits `dpbusd` reads
/// differently; then `i8 = u8 - 128`, so:
/// `dot(a, b) = sum(a_i8 * b_i8) = sum((u8_a - 128) * b_i8)
///            = dpbusd(u8_a, b) - 128 * sum(b_i8)`
/// `sum(b_i8)` is itself obtained via the same instruction, multiplying `b`
/// by an all-ones unsigned operand.
///
/// # Safety
///
/// The current CPU must support AVX-512F/BW/VNNI, and both slices must have
/// the same length.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[must_use]
pub unsafe fn dot_int8_avx512(a: &[i8], b: &[i8]) -> i32 {
    // The loop bound comes from `a`, the loads come from both: a shorter `b`
    // would be read past its end. The dispatcher checks this; a caller reaching
    // the kernel directly does not go through the dispatcher.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::x86_64::{
        _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_storeu_si512, _mm512_xor_si512,
    };

    let block = a.len() - (a.len() % 64);
    let mut i = 0;
    // SAFETY: the caller selected AVX-512F/BW/VNNI. Each 512-bit load reads
    // 64 i8 values at `i < block <= a.len() == b.len()`. `dpbusd` widens its
    // four-byte-group products to i32 with no overflow risk at this input
    // size (i8 range keeps each product well within i32).
    let (dot_reduced, bsum_reduced) = unsafe {
        let sign_flip = _mm512_set1_epi8(-128); // 0x80 in every byte lane
        let ones = _mm512_set1_epi8(1);
        let mut dot_acc = _mm512_setzero_si512();
        let mut bsum_acc = _mm512_setzero_si512();
        while i < block {
            let va = _mm512_loadu_si512(a.as_ptr().add(i).cast());
            let vb = _mm512_loadu_si512(b.as_ptr().add(i).cast());
            let va_unsigned = _mm512_xor_si512(va, sign_flip);
            dot_acc = _mm512_dpbusd_epi32(dot_acc, va_unsigned, vb);
            bsum_acc = _mm512_dpbusd_epi32(bsum_acc, ones, vb);
            i += 64;
        }
        let mut dot_lanes = [0i32; 16];
        let mut bsum_lanes = [0i32; 16];
        _mm512_storeu_si512(dot_lanes.as_mut_ptr().cast(), dot_acc);
        _mm512_storeu_si512(bsum_lanes.as_mut_ptr().cast(), bsum_acc);
        (
            dot_lanes.into_iter().sum::<i32>(),
            bsum_lanes.into_iter().sum::<i32>(),
        )
    };
    let mut sum = dot_reduced - 128 * bsum_reduced;
    for i in i..a.len() {
        sum += i32::from(a[i]) * i32::from(b[i]);
    }
    sum
}

/// `sqrt` of the sum of squares of `a`, accumulated exactly as [`cosine_f32`]
/// accumulates its first operand's: with [`cosine_f32_normed`] it gives the
/// same bits as `cosine_f32(a, b)` without summing `a`'s squares again for
/// every `b` - a query reranked against many rows.
#[must_use]
pub fn norm_f32(a: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        norm_f32_neon(a)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both target features were checked immediately above.
            return unsafe { norm_f32_avx2(a) };
        }
        norm_f32_scalar(a)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        norm_f32_scalar(a)
    }
}

/// [`cosine_f32`]`(a, b)`, `a`'s norm given as [`norm_f32`]`(a)`: the same
/// bits.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn cosine_f32_normed(a: &[f32], a_norm: f32, b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    #[cfg(target_arch = "aarch64")]
    {
        cosine_f32_normed_neon(a, a_norm, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both target features were checked immediately above.
            return unsafe { cosine_f32_normed_avx2(a, a_norm, b) };
        }
        cosine_f32_normed_scalar(a, a_norm, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        cosine_f32_normed_scalar(a, a_norm, b)
    }
}

/// Scalar reference of [`norm_f32`], [`cosine_f32_scalar`]'s order.
#[must_use]
pub fn norm_f32_scalar(a: &[f32]) -> f32 {
    let mut na = 0.0f64;
    for x in a {
        na += f64::from(*x) * f64::from(*x);
    }
    na.sqrt() as f32
}

/// Scalar reference of [`cosine_f32_normed`], [`cosine_f32_scalar`]'s order.
#[must_use]
pub fn cosine_f32_normed_scalar(a: &[f32], a_norm: f32, b: &[f32]) -> f32 {
    let (mut dot, mut nb) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        nb += y * y;
    }
    finish_scalar(a, a_norm, dot, nb)
}

/// [`norm_f32`], NEON: [`cosine_f32_neon`]'s blocks, accumulators and tail.
#[cfg(target_arch = "aarch64")]
#[must_use]
pub fn norm_f32_neon(a: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = a.len();
    let block = n - (n % 16);
    let mut i = 0;
    // SAFETY: each load reads 4 f32 at `i + k*4 < block <= n`. Reads only.
    let mut sna = unsafe {
        let mut na = [vdupq_n_f32(0.0); 4];
        while i < block {
            for (k, na_k) in na.iter_mut().enumerate() {
                let va = vld1q_f32(a.as_ptr().add(i + k * 4));
                *na_k = vfmaq_f32(*na_k, va, va);
            }
            i += 16;
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(na[0], na[1]), vaddq_f32(na[2], na[3])))
    };
    for x in &a[i..] {
        sna += x * x;
    }
    sna.sqrt()
}

/// [`cosine_f32_normed`], NEON: [`cosine_f32_neon`] without the first
/// operand's squares.
#[cfg(target_arch = "aarch64")]
#[must_use]
pub fn cosine_f32_normed_neon(a: &[f32], a_norm: f32, b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = a.len();
    let block = n - (n % 16);
    let mut i = 0;
    // SAFETY: each load reads 4 f32 at `i + k*4 < block <= n` from slices of
    // equal length. Reads only.
    let (mut sdot, mut snb) = unsafe {
        let mut dot = [vdupq_n_f32(0.0); 4];
        let mut nb = [vdupq_n_f32(0.0); 4];
        while i < block {
            for k in 0..4 {
                let va = vld1q_f32(a.as_ptr().add(i + k * 4));
                let vb = vld1q_f32(b.as_ptr().add(i + k * 4));
                dot[k] = vfmaq_f32(dot[k], va, vb);
                nb[k] = vfmaq_f32(nb[k], vb, vb);
            }
            i += 16;
        }
        let dot = vaddq_f32(vaddq_f32(dot[0], dot[1]), vaddq_f32(dot[2], dot[3]));
        let nb = vaddq_f32(vaddq_f32(nb[0], nb[1]), vaddq_f32(nb[2], nb[3]));
        (vaddvq_f32(dot), vaddvq_f32(nb))
    };
    for i in i..n {
        sdot += a[i] * b[i];
        snb += b[i] * b[i];
    }
    finish_cosine(a, b, sdot, a_norm, snb.sqrt())
}

/// [`norm_f32`], AVX2 plus FMA: [`cosine_f32_avx2`]'s blocks and reduction.
///
/// # Safety
///
/// The current CPU must support AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse3")]
#[must_use]
pub unsafe fn norm_f32_avx2(a: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm256_add_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };
    let n = a.len();
    let block = n - (n % 32);
    let mut i = 0;
    // SAFETY: the caller selected AVX2 and FMA; each load reads 8 f32 at
    // `i + k*8 < block <= n`. Reads only.
    let mut sna = unsafe {
        let mut na = [_mm256_setzero_ps(); 4];
        while i < block {
            for (k, na_k) in na.iter_mut().enumerate() {
                let va = _mm256_loadu_ps(a.as_ptr().add(i + k * 8));
                *na_k = _mm256_fmadd_ps(va, va, *na_k);
            }
            i += 32;
        }
        let sum = _mm256_add_ps(_mm256_add_ps(na[0], na[1]), _mm256_add_ps(na[2], na[3]));
        let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        let sum = _mm_add_ps(sum, _mm_movehdup_ps(sum));
        _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehl_ps(sum, sum)))
    };
    for x in &a[i..] {
        sna += x * x;
    }
    sna.sqrt()
}

/// [`cosine_f32_normed`], AVX2 plus FMA: [`cosine_f32_avx2`] without the
/// first operand's squares.
///
/// # Safety
///
/// The current CPU must support AVX2 and FMA, and both slices must have the
/// same length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse3")]
#[must_use]
pub unsafe fn cosine_f32_normed_avx2(a: &[f32], a_norm: f32, b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm256_add_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };
    let n = a.len();
    let block = n - (n % 32);
    let mut i = 0;
    // SAFETY: as `cosine_f32_avx2`.
    let (mut sdot, mut snb) = unsafe {
        let mut dot = [_mm256_setzero_ps(); 4];
        let mut nb = [_mm256_setzero_ps(); 4];
        while i < block {
            for k in 0..4 {
                let va = _mm256_loadu_ps(a.as_ptr().add(i + k * 8));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i + k * 8));
                dot[k] = _mm256_fmadd_ps(va, vb, dot[k]);
                nb[k] = _mm256_fmadd_ps(vb, vb, nb[k]);
            }
            i += 32;
        }
        let reduce = |acc: [std::arch::x86_64::__m256; 4]| {
            let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            let sum = _mm_add_ps(sum, _mm_movehdup_ps(sum));
            _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehl_ps(sum, sum)))
        };
        (reduce(dot), reduce(nb))
    };
    for i in i..n {
        sdot += a[i] * b[i];
        snb += b[i] * b[i];
    }
    finish_cosine(a, b, sdot, a_norm, snb.sqrt())
}

/// Cosine similarity of two f32 slices. Result in `[-1.0, 1.0]`.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    #[cfg(target_arch = "aarch64")]
    {
        cosine_f32_neon(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both target features were checked immediately above.
            return unsafe { cosine_f32_avx2(a, b) };
        }
        cosine_f32_scalar(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        cosine_f32_scalar(a, b)
    }
}

/// Dot product of two f32 slices. Scalar reference; `.sum()` does not
/// auto-vectorize (f32 addition is non-associative).
#[must_use]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Dot product, NEON. 16 f32 per iteration over 4 independent accumulator groups
/// to hide FMA latency - same shape as [`cosine_f32_neon`] without the two norm
/// reductions, so ~3x fewer FMAs when the norms are already known.
#[cfg(target_arch = "aarch64")]
#[must_use]
pub fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    // The loop bound comes from `a`, the loads come from both: a shorter `b`
    // would be read past its end. The dispatcher checks this; a caller reaching
    // the kernel directly does not go through the dispatcher.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = a.len();
    let block = n - (n % 16);
    let mut i = 0;
    // SAFETY: each `vld1q_f32` reads 4 f32 at offset `i + k*4 < block <= n`, in
    // bounds for both slices (caller guarantees equal length). Reads only, no
    // aliasing. NEON is baseline on aarch64.
    let mut sdot = unsafe {
        let mut dot = [vdupq_n_f32(0.0); 4];
        while i < block {
            for (k, d) in dot.iter_mut().enumerate() {
                let va = vld1q_f32(a.as_ptr().add(i + k * 4));
                let vb = vld1q_f32(b.as_ptr().add(i + k * 4));
                *d = vfmaq_f32(*d, va, vb);
            }
            i += 16;
        }
        let dot = vaddq_f32(vaddq_f32(dot[0], dot[1]), vaddq_f32(dot[2], dot[3]));
        vaddvq_f32(dot)
    };
    for i in i..n {
        sdot += a[i] * b[i];
    }
    sdot
}

/// Dot product, AVX2 plus FMA. Four accumulators hide FMA latency while each
/// iteration consumes 32 f32 values. The caller must check CPU support before
/// calling this function.
///
/// # Safety
///
/// The current CPU must support AVX2 and FMA, and both slices must have the
/// same length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse3")]
#[must_use]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    // The loop bound comes from `a`, the loads come from both: a shorter `b`
    // would be read past its end. The dispatcher checks this; a caller reaching
    // the kernel directly does not go through the dispatcher.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm256_add_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };

    let block = a.len() - (a.len() % 32);
    let mut i = 0;
    // SAFETY: the caller selected AVX2 and FMA at runtime. Each load reads 8
    // f32 values at `i + k*8 < block <= a.len() == b.len()`. The slices are
    // read-only and unaligned loads accept every valid slice alignment.
    let reduced = unsafe {
        let mut acc = [_mm256_setzero_ps(); 4];
        while i < block {
            for (k, slot) in acc.iter_mut().enumerate() {
                let va = _mm256_loadu_ps(a.as_ptr().add(i + k * 8));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i + k * 8));
                *slot = _mm256_fmadd_ps(va, vb, *slot);
            }
            i += 32;
        }
        let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        let sum = _mm_add_ps(sum, _mm_movehdup_ps(sum));
        _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehl_ps(sum, sum)))
    };
    let mut sum = reduced;
    for i in i..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Dot product of two f32 slices.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    #[cfg(target_arch = "aarch64")]
    {
        dot_f32_neon(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both target features were checked immediately above.
            return unsafe { dot_f32_avx2(a, b) };
        }
        dot_f32_scalar(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_f32_scalar(a, b)
    }
}

/// Sum of the squared differences of two f32 slices. Scalar reference.
#[must_use]
pub fn l2_squared_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Sum of squared differences, NEON: the shape of [`dot_f32_neon`].
#[cfg(target_arch = "aarch64")]
#[must_use]
pub fn l2_squared_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    // The loop bound comes from `a`, the loads come from both.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vsubq_f32};
    let n = a.len();
    let block = n - (n % 16);
    let mut i = 0;
    // SAFETY: each `vld1q_f32` reads 4 f32 at offset `i + k*4 < block <= n`, in
    // bounds for both slices (equal lengths, asserted above). Reads only. NEON
    // is baseline on aarch64.
    let mut sum = unsafe {
        let mut acc = [vdupq_n_f32(0.0); 4];
        while i < block {
            for (k, slot) in acc.iter_mut().enumerate() {
                let va = vld1q_f32(a.as_ptr().add(i + k * 4));
                let vb = vld1q_f32(b.as_ptr().add(i + k * 4));
                let d = vsubq_f32(va, vb);
                *slot = vfmaq_f32(*slot, d, d);
            }
            i += 16;
        }
        vaddvq_f32(vaddq_f32(
            vaddq_f32(acc[0], acc[1]),
            vaddq_f32(acc[2], acc[3]),
        ))
    };
    for i in i..n {
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    }
    sum
}

/// Sum of squared differences, AVX2 plus FMA: the shape of [`dot_f32_avx2`].
///
/// # Safety
///
/// The current CPU must support AVX2 and FMA, and both slices must have the
/// same length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse3")]
#[must_use]
pub unsafe fn l2_squared_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    // The loop bound comes from `a`, the loads come from both.
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps, _mm256_add_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps, _mm256_sub_ps,
    };

    let block = a.len() - (a.len() % 32);
    let mut i = 0;
    // SAFETY: the caller selected AVX2 and FMA at runtime. Each load reads 8
    // f32 values at `i + k*8 < block <= a.len() == b.len()`. The slices are
    // read-only and unaligned loads accept every valid slice alignment.
    let mut sum = unsafe {
        let mut acc = [_mm256_setzero_ps(); 4];
        while i < block {
            for (k, slot) in acc.iter_mut().enumerate() {
                let va = _mm256_loadu_ps(a.as_ptr().add(i + k * 8));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i + k * 8));
                let d = _mm256_sub_ps(va, vb);
                *slot = _mm256_fmadd_ps(d, d, *slot);
            }
            i += 32;
        }
        let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        let sum = _mm_add_ps(sum, _mm_movehdup_ps(sum));
        _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehl_ps(sum, sum)))
    };
    for i in i..a.len() {
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    }
    sum
}

/// Sum of the squared differences of two f32 slices: infinite when it passes
/// `f32::MAX`.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn l2_squared_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    #[cfg(target_arch = "aarch64")]
    {
        l2_squared_f32_neon(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both target features were checked immediately above.
            return unsafe { l2_squared_f32_avx2(a, b) };
        }
        l2_squared_f32_scalar(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        l2_squared_f32_scalar(a, b)
    }
}

/// Hamming distance (number of differing bits) of two byte slices.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn hamming_binary(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vpopcntdq")
        {
            // SAFETY: all three target features were checked immediately above.
            return unsafe { hamming_binary_avx512(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was checked immediately above.
            return unsafe { hamming_binary_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        hamming_binary_neon(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        hamming_binary_scalar(a, b)
    }
}

/// Dot product of two i8 slices, accumulated in i32.
///
/// Dispatches to AVX2 on supporting x86 CPUs. `AArch64` keeps the scalar path:
/// LLVM auto-vectorizes its widening multiply-accumulate better than baseline
/// NEON can without the `dotprod` extension.
///
/// # Panics
///
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot_int8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            // SAFETY: all three target features were checked immediately above.
            return unsafe { dot_int8_avx512(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was checked immediately above.
            return unsafe { dot_int8_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Only the sdot kernel is dispatched: the baseline-NEON `vmull` path
        // measures slower than the auto-vectorized scalar (40ns vs 23ns at
        // dim 1024 on M-series), which is why no plain-NEON arm exists here.
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: dotprod was checked immediately above.
            return unsafe { dot_int8_sdot(a, b) };
        }
    }
    dot_int8_scalar(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_popcount_domain_ends_where_a_u32_can_hold_every_bit() {
        assert_eq!(MAX_POPCOUNT_BYTES as u64 * 8, u64::from(u32::MAX) / 8 * 8);
        assert!((MAX_POPCOUNT_BYTES as u64 + 1) * 8 > u64::from(u32::MAX));
        assert_popcount_domain(0);
        assert_popcount_domain(MAX_POPCOUNT_BYTES);
        assert!(
            std::panic::catch_unwind(|| assert_popcount_domain(MAX_POPCOUNT_BYTES + 1)).is_err()
        );
    }

    /// Refused before any byte is read: the zeroed buffers are never touched.
    #[test]
    #[should_panic(expected = "the u32 result is exact up to")]
    fn hamming_past_the_domain_is_refused() {
        let a = vec![0u8; MAX_POPCOUNT_BYTES + 1];
        let _ = hamming_binary(&a, &a);
    }

    /// Every kernel against an f64 sum, across the lane boundaries.
    #[test]
    fn l2_squared_kernels_match_an_f64_sum() {
        for len in [0, 1, 3, 4, 15, 16, 17, 31, 32, 33, 63, 65, 768] {
            let a: Vec<f32> = (0..len)
                .map(|i| ((i * 37 % 19) as f32 - 9.0) / 7.0)
                .collect();
            let b: Vec<f32> = (0..len)
                .map(|i| ((i * 53 % 23) as f32 - 11.0) / 5.0)
                .collect();
            let want = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                .sum::<f64>() as f32;
            #[allow(unused_mut)]
            let mut kernels = vec![l2_squared_f32_scalar(&a, &b), l2_squared_f32(&a, &b)];
            #[cfg(target_arch = "aarch64")]
            kernels.push(l2_squared_f32_neon(&a, &b));
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: both target features were checked immediately above.
                kernels.push(unsafe { l2_squared_f32_avx2(&a, &b) });
            }
            for got in kernels {
                assert!(
                    (got - want).abs() <= 1e-5 * want,
                    "len {len}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn l2_matches_an_f64_sum_across_the_lane_boundaries() {
        for len in [0, 1, 7, 8, 9, 15, 16, 17, 31, 33, 768] {
            let a: Vec<f32> = (0..len)
                .map(|i| ((i * 37 % 19) as f32 - 9.0) / 7.0)
                .collect();
            let b: Vec<f32> = (0..len)
                .map(|i| ((i * 53 % 23) as f32 - 11.0) / 5.0)
                .collect();
            let want = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
                .sum::<f64>()
                .sqrt() as f32;
            let got = l2_f32(&a, &b);
            assert!(
                (got - want).abs() <= 1e-5 * want,
                "len {len}: {got} vs {want}"
            );
        }
    }

    /// The square of a difference leaves f32 before the difference does.
    #[test]
    fn l2_is_finite_where_its_square_is_not() {
        assert_eq!(l2_f32(&[1e19], &[-1e19]), 2e19);
        let (a, b) = (vec![1e18f32; 100], vec![-1e18f32; 100]);
        assert_eq!(l2_f32(&a, &b), 2e19);
    }

    #[test]
    fn l2_of_tiny_differences_is_never_nan_and_keeps_the_order() {
        let q = [0.0f32; 9];
        let mut last = 0.0;
        for x in [0.0f32, f32::from_bits(1), 1e-30, 1e-22, 1e-19, 1e-10] {
            let mut v = q;
            v[8] = x;
            let d = l2_f32(&q, &v);
            assert!(d >= last, "{x}: {d} under {last}");
            last = d;
        }
        assert_eq!(l2_f32(&[0.5; 17], &[0.5; 17]), 0.0);
    }

    #[test]
    fn cosine_identical_vectors() {
        let v = &[1.0f32, 2.0, 3.0, 4.0, 5.0];
        assert!((cosine_f32(v, v) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn cosine_orthogonal_vectors() {
        let a = &[1.0f32, 0.0, 0.0, 0.0];
        let b = &[0.0f32, 1.0, 0.0, 0.0];
        assert!(cosine_f32(a, b).abs() < 1e-6);
    }

    #[test]
    #[allow(clippy::float_cmp)] // returns the exact literal 0.0 on a zero norm
    fn cosine_zero_vector_returns_zero() {
        let z = &[0.0f32; 5];
        let v = &[1.0f32, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(cosine_f32(z, v), 0.0);
    }

    #[test]
    fn cosine_non_multiple_of_4_dim() {
        // Exercises the scalar remainder tail (dim 7 = 4 lanes + 3).
        let a = &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        assert!((cosine_f32(a, a) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn hamming_identical() {
        let a = &[0xFFu8, 0x00, 0xAB, 0xCD];
        assert_eq!(hamming_binary(a, a), 0);
    }

    #[test]
    fn hamming_all_different() {
        let a = &[0xFFu8; 20];
        let b = &[0x00u8; 20];
        assert_eq!(hamming_binary(a, b), 160); // 20 bytes * 8 bits
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn dot_int8_sdot_matches_scalar_on_random_and_ragged_lengths() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i8
        };
        // Ragged lengths cover the 64-wide block, its tail, and the empty case.
        for n in [0usize, 1, 15, 63, 64, 65, 100, 512, 1000, 1024, 1536] {
            let a: Vec<i8> = (0..n).map(|_| next()).collect();
            let b: Vec<i8> = (0..n).map(|_| next()).collect();
            // SAFETY: dotprod was checked at the top of the test.
            let got = unsafe { dot_int8_sdot(&a, &b) };
            assert_eq!(got, dot_int8_scalar(&a, &b), "length {n}");
        }
    }

    #[test]
    fn dot_int8_basic() {
        let a = &[1i8, 2, 3];
        let b = &[4i8, 5, 6];
        assert_eq!(dot_int8(a, b), 4 + 10 + 18);
    }

    #[test]
    fn dot_int8_long_with_negatives() {
        let a: Vec<i8> = (0i8..40).map(|i| i % 7 - 3).collect();
        let b: Vec<i8> = (0i8..40).map(|i| i % 5 - 2).collect();
        let expect = dot_int8_scalar(&a, &b);
        assert_eq!(dot_int8(&a, &b), expect);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_f32_kernels_match_scalar_for_unaligned_tail() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }

        let a: Vec<f32> = (0..259).map(|i| (i as f32 - 97.0) / 31.0).collect();
        let b: Vec<f32> = (0..259).map(|i| (73.0 - i as f32) / 19.0).collect();
        let a = &a[1..258];
        let b = &b[1..258];

        let dot = unsafe { dot_f32_avx2(a, b) };
        let cosine = unsafe { cosine_f32_avx2(a, b) };
        assert!((dot - dot_f32_scalar(a, b)).abs() < 1e-3);
        assert!((cosine - cosine_f32_scalar(a, b)).abs() < 1e-5);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_int8_kernel_matches_scalar_for_unaligned_tail() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let a: Vec<i8> = (0..259).map(|i| (i as i8).wrapping_mul(19)).collect();
        let b: Vec<i8> = (0..259)
            .map(|i| (71i8).wrapping_sub((i as i8).wrapping_mul(13)))
            .collect();
        let a = &a[1..258];
        let b = &b[1..258];
        let dot = unsafe { dot_int8_avx2(a, b) };
        assert_eq!(dot, dot_int8_scalar(a, b));
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[test]
    fn avx512_int8_kernel_matches_scalar_for_unaligned_tail() {
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni"))
        {
            return;
        }
        let a: Vec<i8> = (0..259).map(|i| (i as i8).wrapping_mul(19)).collect();
        let b: Vec<i8> = (0..259)
            .map(|i| (71i8).wrapping_sub((i as i8).wrapping_mul(13)))
            .collect();
        let a = &a[1..258];
        let b = &b[1..258];
        let dot = unsafe { dot_int8_avx512(a, b) };
        assert_eq!(dot, dot_int8_scalar(a, b));
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[test]
    fn avx512_int8_extremes_i8_min_max() {
        // i8::MIN * i8::MIN is the largest-magnitude product this kernel
        // ever sees (16384); confirms the sign-flip fixup doesn't overflow
        // or misfire at the boundary values the trick is riskiest for.
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni"))
        {
            return;
        }
        let a = vec![i8::MIN; 128];
        let b = vec![i8::MIN; 128];
        assert_eq!(unsafe { dot_int8_avx512(&a, &b) }, dot_int8_scalar(&a, &b));
        let a = vec![i8::MAX; 128];
        let b = vec![i8::MIN; 128];
        assert_eq!(unsafe { dot_int8_avx512(&a, &b) }, dot_int8_scalar(&a, &b));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_hamming_kernel_matches_scalar_for_unaligned_tail() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let a: Vec<u8> = (0..259).map(|i| (i as u8).wrapping_mul(19)).collect();
        let b: Vec<u8> = (0..259)
            .map(|i| (71u8).wrapping_sub((i as u8).wrapping_mul(13)))
            .collect();
        let a = &a[1..258];
        let b = &b[1..258];
        let distance = unsafe { hamming_binary_avx2(a, b) };
        assert_eq!(distance, hamming_binary_scalar(a, b));
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[test]
    fn avx512_hamming_kernel_matches_scalar_for_unaligned_tail() {
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vpopcntdq"))
        {
            return;
        }
        let a: Vec<u8> = (0..259).map(|i| (i as u8).wrapping_mul(19)).collect();
        let b: Vec<u8> = (0..259)
            .map(|i| (71u8).wrapping_sub((i as u8).wrapping_mul(13)))
            .collect();
        let a = &a[1..258];
        let b = &b[1..258];
        let distance = unsafe { hamming_binary_avx512(a, b) };
        assert_eq!(distance, hamming_binary_scalar(a, b));
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[test]
    fn avx512_and_popcnt_matches_avx2_and_scalar() {
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vpopcntdq"))
        {
            return;
        }
        let a: Vec<u8> = (0..259).map(|i| (i as u8).wrapping_mul(37)).collect();
        let b: Vec<u8> = (0..259).map(|i| (i as u8).wrapping_mul(53)).collect();
        let a = &a[1..258];
        let b = &b[1..258];
        let avx512 = unsafe { and_popcnt_avx512(a, b) };
        let scalar: u32 = a.iter().zip(b).map(|(&x, &y)| (x & y).count_ones()).sum();
        assert_eq!(avx512, scalar);
        if std::is_x86_feature_detected!("avx2") {
            assert_eq!(avx512, unsafe { and_popcnt_avx2(a, b) });
        }
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[test]
    fn avx512_hamming_matches_dispatched_hamming_binary() {
        // The dispatcher should prefer AVX-512 when the feature is compiled
        // in and the CPU supports it; confirm it agrees with calling the
        // kernel directly (regression guard for the dispatch order itself).
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vpopcntdq"))
        {
            return;
        }
        let a: Vec<u8> = (0..300).map(|i| (i as u8).wrapping_mul(7)).collect();
        let b: Vec<u8> = (0..300).map(|i| (i as u8).wrapping_mul(11)).collect();
        assert_eq!(hamming_binary(&a, &b), unsafe {
            hamming_binary_avx512(&a, &b)
        });
    }

    /// Every length up to 300 and past the u16 flush window, at every start
    /// offset mod 16, for the XOR and AND popcount kernels of each ISA.
    fn popcount_cases() -> Vec<(Vec<u8>, Vec<u8>)> {
        let a: Vec<u8> = (0..1100)
            .map(|i| (i as u8).wrapping_mul(37) ^ (i >> 8) as u8)
            .collect();
        let b: Vec<u8> = (0..1100)
            .map(|i| (i as u8).wrapping_mul(53).wrapping_add(11))
            .collect();
        let mut cases = Vec::new();
        for n in 0..=300 {
            let off = n % 16;
            cases.push((a[off..off + n].to_vec(), b[off + 1..off + 1 + n].to_vec()));
        }
        for n in [4095 * 64, 4095 * 64 + 16, 4096 * 64 + 17] {
            cases.push((vec![0xFF; n], vec![0x0F; n]));
        }
        cases
    }

    fn assert_popcount_kernels(
        name: &str,
        xor: impl Fn(&[u8], &[u8]) -> u32,
        and: impl Fn(&[u8], &[u8]) -> u32,
    ) {
        for (a, b) in popcount_cases() {
            let want_and: u32 = a.iter().zip(&b).map(|(&x, &y)| (x & y).count_ones()).sum();
            assert_eq!(
                xor(&a, &b),
                hamming_binary_scalar(&a, &b),
                "{name} xor, len {}",
                a.len()
            );
            assert_eq!(and(&a, &b), want_and, "{name} and, len {}", a.len());
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_popcount_kernels_match_scalar_at_every_length() {
        assert_popcount_kernels("neon", hamming_binary_neon, and_popcnt_neon);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_popcount_kernels_match_scalar_at_every_length() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // SAFETY: AVX2 was checked above; the cases have equal lengths.
        assert_popcount_kernels(
            "avx2",
            |a, b| unsafe { hamming_binary_avx2(a, b) },
            |a, b| unsafe { and_popcnt_avx2(a, b) },
        );
    }

    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    #[test]
    fn avx512_popcount_kernels_match_scalar_at_every_length() {
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vpopcntdq"))
        {
            return;
        }
        // SAFETY: the three features were checked above; equal lengths.
        assert_popcount_kernels(
            "avx512",
            |a, b| unsafe { hamming_binary_avx512(a, b) },
            |a, b| unsafe { and_popcnt_avx512(a, b) },
        );
    }

    // ── proptest: NEON kernels must match their scalar reference ─────────────

    #[cfg(target_arch = "aarch64")]
    proptest::proptest! {
        #[test]
        fn prop_cosine_neon_matches_scalar(
            pairs in proptest::collection::vec(
                (-1.0f32..1.0, -1.0f32..1.0), 1..600,
            ),
        ) {
            let a: Vec<f32> = pairs.iter().map(|&(x, _)| x).collect();
            let b: Vec<f32> = pairs.iter().map(|&(_, y)| y).collect();
            let neon = cosine_f32_neon(&a, &b);
            let scalar = cosine_f32_scalar(&a, &b);
            // FMA vs sequential summation differ only in rounding.
            proptest::prop_assert!(
                (neon - scalar).abs() < 1e-3,
                "neon={neon} scalar={scalar}",
            );
        }

        #[test]
        fn prop_hamming_neon_matches_scalar(
            pairs in proptest::collection::vec(
                (proptest::num::u8::ANY, proptest::num::u8::ANY), 0..600,
            ),
        ) {
            let a: Vec<u8> = pairs.iter().map(|&(x, _)| x).collect();
            let b: Vec<u8> = pairs.iter().map(|&(_, y)| y).collect();
            // Integer kernel: must match exactly.
            proptest::prop_assert_eq!(
                hamming_binary_neon(&a, &b),
                hamming_binary_scalar(&a, &b),
            );
        }

        #[test]
        fn prop_dot_int8_neon_matches_scalar(
            pairs in proptest::collection::vec(
                (proptest::num::i8::ANY, proptest::num::i8::ANY), 0..600,
            ),
        ) {
            let a: Vec<i8> = pairs.iter().map(|&(x, _)| x).collect();
            let b: Vec<i8> = pairs.iter().map(|&(_, y)| y).collect();
            // Integer kernel: must match exactly.
            proptest::prop_assert_eq!(dot_int8_neon(&a, &b), dot_int8_scalar(&a, &b));
        }
    }

    #[cfg(target_arch = "x86_64")]
    proptest::proptest! {
        #[test]
        fn prop_dot_int8_avx2_matches_scalar(
            pairs in proptest::collection::vec(
                (proptest::num::i8::ANY, proptest::num::i8::ANY), 0..600,
            ),
        ) {
            if std::is_x86_feature_detected!("avx2") {
                let a: Vec<i8> = pairs.iter().map(|&(x, _)| x).collect();
                let b: Vec<i8> = pairs.iter().map(|&(_, y)| y).collect();
                proptest::prop_assert_eq!(
                    unsafe { dot_int8_avx2(&a, &b) },
                    dot_int8_scalar(&a, &b),
                );
            }
        }

        #[cfg(feature = "avx512")]
        #[test]
        fn prop_dot_int8_avx512_matches_scalar(
            pairs in proptest::collection::vec(
                (proptest::num::i8::ANY, proptest::num::i8::ANY), 0..600,
            ),
        ) {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vnni")
            {
                let a: Vec<i8> = pairs.iter().map(|&(x, _)| x).collect();
                let b: Vec<i8> = pairs.iter().map(|&(_, y)| y).collect();
                proptest::prop_assert_eq!(
                    unsafe { dot_int8_avx512(&a, &b) },
                    dot_int8_scalar(&a, &b),
                );
            }
        }

        #[test]
        fn prop_hamming_avx2_matches_scalar(
            pairs in proptest::collection::vec(
                (proptest::num::u8::ANY, proptest::num::u8::ANY), 0..600,
            ),
        ) {
            if std::is_x86_feature_detected!("avx2") {
                let a: Vec<u8> = pairs.iter().map(|&(x, _)| x).collect();
                let b: Vec<u8> = pairs.iter().map(|&(_, y)| y).collect();
                proptest::prop_assert_eq!(
                    unsafe { hamming_binary_avx2(&a, &b) },
                    hamming_binary_scalar(&a, &b),
                );
            }
        }

        #[cfg(feature = "avx512")]
        #[test]
        fn prop_hamming_avx512_matches_scalar(
            pairs in proptest::collection::vec(
                (proptest::num::u8::ANY, proptest::num::u8::ANY), 0..600,
            ),
        ) {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vpopcntdq")
            {
                let a: Vec<u8> = pairs.iter().map(|&(x, _)| x).collect();
                let b: Vec<u8> = pairs.iter().map(|&(_, y)| y).collect();
                proptest::prop_assert_eq!(
                    unsafe { hamming_binary_avx512(&a, &b) },
                    hamming_binary_scalar(&a, &b),
                );
            }
        }
    }
}

#[cfg(test)]
mod normed_tests {
    use super::*;

    fn rows(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// The query's norm taken once gives the same bits as the cosine that
    /// sums it per row: on every kernel this target has, on dims with and
    /// without a tail, a zero query and a zero row.
    #[test]
    fn a_normed_cosine_is_the_cosine_bit_for_bit() {
        for dim in [
            1usize, 3, 15, 16, 17, 31, 32, 33, 63, 100, 104, 384, 768, 1020, 1536,
        ] {
            let q = rows(dim as u64, dim);
            for r in 0..8u64 {
                let b = rows(1000 + r * 7 + dim as u64, dim);
                assert_eq!(
                    cosine_f32_normed(&q, norm_f32(&q), &b).to_bits(),
                    cosine_f32(&q, &b).to_bits(),
                    "dim {dim}"
                );
                assert_eq!(
                    cosine_f32_normed_scalar(&q, norm_f32_scalar(&q), &b).to_bits(),
                    cosine_f32_scalar(&q, &b).to_bits(),
                    "scalar dim {dim}"
                );
            }
            let zero = vec![0.0f32; dim];
            assert_eq!(
                cosine_f32_normed(&zero, norm_f32(&zero), &q).to_bits(),
                cosine_f32(&zero, &q).to_bits()
            );
            assert_eq!(
                cosine_f32_normed(&q, norm_f32(&q), &zero).to_bits(),
                cosine_f32(&q, &zero).to_bits()
            );
        }
    }

    /// Nanoseconds per rerank of 80 rows, the cosine against the normed one,
    /// for the A/B. Ignored without `SKEG_B5_RESULT`.
    #[test]
    #[ignore = "measurement: needs SKEG_B5_RESULT"]
    fn rerank_cost() {
        let out = std::env::var("SKEG_B5_RESULT").expect("SKEG_B5_RESULT");
        let mut lines = Vec::new();
        for dim in [384usize, 768, 1024, 1536] {
            let q = rows(7, dim);
            let rs: Vec<Vec<f32>> = (0..80u64).map(|r| rows(100 + r, dim)).collect();
            let time = |f: &dyn Fn() -> f32| {
                let mut best = f64::MAX;
                for _ in 0..7 {
                    let t = std::time::Instant::now();
                    for _ in 0..2_000 {
                        std::hint::black_box(f());
                    }
                    best = best.min(t.elapsed().as_nanos() as f64 / 2_000.0);
                }
                best
            };
            let old = time(&|| {
                rs.iter()
                    .map(|b| cosine_f32(std::hint::black_box(&q), b))
                    .sum()
            });
            let new = time(&|| {
                let qn = norm_f32(std::hint::black_box(&q));
                rs.iter().map(|b| cosine_f32_normed(&q, qn, b)).sum()
            });
            lines.push(format!("{{\"dim\": {dim}, \"cosine_ns\": {old:.1}, \"normed_ns\": {new:.1}, \"ratio\": {:.3}}}", new / old));
        }
        std::fs::write(out, format!("[{}]\n", lines.join(",\n"))).unwrap();
    }
}

#[cfg(test)]
mod admitted_rows_tests {
    use super::*;

    /// The server's admission of a dense row: finite components and a finite
    /// squared norm, summed in this order with `mul_add`.
    fn admitted(v: &[f32]) -> bool {
        v.iter().all(|x| x.is_finite())
            && v.iter().fold(0.0f32, |s, x| x.mul_add(*x, s)).is_finite()
    }

    fn truth(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (f64::from(*x), f64::from(*y));
            d += x * y;
            na += x * x;
            nb += y * y;
        }
        d / (na.sqrt() * nb.sqrt())
    }

    /// Components spread over both signs, scaled to `length` in `f64`.
    fn spread(dim: usize, length: f64) -> Vec<f32> {
        let raw: Vec<f64> = (0..dim)
            .map(|j| ((j * 977 + 131) % 1000) as f64 / 1000.0 - 0.5)
            .collect();
        let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
        raw.iter().map(|x| (x / norm * length) as f32).collect()
    }

    /// Each kernel's score of `a` against `b` that is not within 1e-3 of the
    /// cosine in `f64`.
    fn wrong_scores(what: &str, a: &[f32], b: &[f32]) -> Vec<String> {
        let want = truth(a, b);
        let plain = cosine_f32_scalar(a, b);
        let normed = cosine_f32_normed_scalar(a, norm_f32_scalar(a), b);
        let dispatch = cosine_f32(a, b);
        let normed_dispatch = cosine_f32_normed(a, norm_f32(a), b);
        [
            ("scalar", plain),
            ("normed scalar", normed),
            ("dispatch", dispatch),
            ("normed dispatch", normed_dispatch),
        ]
        .into_iter()
        .filter(|(_, got)| {
            (f64::from(*got) - want).abs().partial_cmp(&1e-3) != Some(std::cmp::Ordering::Less)
        })
        .map(|(kernel, got)| format!("{kernel} {what}: {got} for {want}"))
        .collect()
    }

    /// Every admitted row, at the top of the admitted lengths and far below
    /// the smallest normal square, scores within 1e-3 of the cosine in `f64`
    /// on the scalar kernels and on the kernels this target dispatches to,
    /// plain and normed, in both orders.
    #[test]
    fn the_cosine_kernels_score_every_admitted_row() {
        let top = f64::from(f32::MAX).sqrt();
        let mut wrong = Vec::new();
        let mut checked = 0;
        let mut check = |what: &str, a: &[f32], b: &[f32]| {
            checked += 1;
            wrong.extend(wrong_scores(what, a, b));
        };
        // Two rows at the top whose squared norms fit in f32 and whose dot does not.
        let a = [f32::from_bits(0x5f43_a9fd), f32::from_bits(0xdf25_149f)];
        let b = [f32::from_bits(0x5f43_a9fc), f32::from_bits(0xdf25_14a0)];
        assert!(admitted(&a) && admitted(&b), "both rows are admitted");
        assert!(
            !a.iter()
                .zip(&b)
                .fold(0.0f32, |s, (x, y)| s + x * y)
                .is_finite(),
            "their dot leaves f32"
        );
        check("near-parallel at the top", &a, &b);
        check("near-parallel at the top", &b, &a);
        // Components on the subnormal grid: the norm is not a normal f32 either.
        let tiny = [f32::from_bits(2), f32::from_bits(3)];
        assert!(admitted(&tiny), "a row of subnormal components is admitted");
        check("subnormal components", &tiny, &tiny);
        check("subnormal components", &tiny, &[0.6, 0.8]);
        // Constant rows, cosine 1, at the largest dim the server admits: every
        // product below the normal range while the sums are not; one long f32
        // sum of equal terms, at its worst near (1.8977, 1.1012).
        for dim in [1024usize, 65_536] {
            let least = f64::from(least_norm(dim)) / (dim as f64).sqrt();
            for (x, y) in [
                (4.3e-22, 4.73e-22),
                (5e-22, 7e-22),
                (least * 0.99, least * 1.01),
                (least * 1.01, least * 1.5),
                (1.0, 1.1),
                (1.897_741_1, 1.101_240_2),
            ] {
                let (a, b) = (vec![x as f32; dim], vec![y as f32; dim]);
                assert!(
                    admitted(&a) && admitted(&b),
                    "constant rows {x:e}, {y:e} are admitted"
                );
                let what = format!("constant dim {dim} {x:e}/{y:e}");
                check(&what, &a, &b);
                check(&what, &b, &a);
            }
        }
        for dim in [3usize, 8, 16, 17, 64, 128, 1024, 65_536] {
            for length in [top, top * 0.99999, top * 0.999, 1e-20, 1e-25, 1e-30, 1e-38] {
                let row = spread(dim, length);
                if !admitted(&row) {
                    continue;
                }
                for other in [spread(dim, 1.0), row.clone()] {
                    let what = format!("dim {dim} length {length:e}");
                    check(&what, &row, &other);
                    check(&what, &other, &row);
                }
            }
        }
        assert!(checked > 150, "only {checked} pairs reached the kernels");
        assert!(wrong.is_empty(), "admitted rows scored wrong: {wrong:#?}");
    }
}
