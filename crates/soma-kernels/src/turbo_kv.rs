// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! **Fast-TurboQuant** online KV-cache compressor (`arXiv:2606.21448` + `arXiv:2504.19874`).
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero-heap-allocation implementation:
//! 1. **Multiplier-free Fast Walsh-Hadamard Transform ([`fwht_inplace`])** paired with
//!    deterministic Rademacher `±1` sign flips (`S_1`) spreads channel outliers uniformly
//!    across all `D` coordinates — additions & subtractions only, **0 multiplies during
//!    rotation**.
//! 2. **Universal Lloyd-Max Gaussian MSE quantization** (2-bit, 3-bit, or 4-bit symmetric
//!    codebooks optimal for `N(0, 1)` scaled by `||k||_2 / sqrt(D)`). Zero per-channel
//!    calibration and zero outlier tables required.
//! 3. **1-bit QJL residual sign projection (`arXiv:2504.19874`)** using a second
//!    independent Rademacher-FWHT transform (`R_2`) on the quantization residual
//!    `r = y - y_hat`. Storing 1 sign bit per dimension plus `||r||_2` eliminates the
//!    Lloyd-Max shrinkage bias AND cuts single-sample inner-product variance by ~43%
//!    (`pi/2 - 1 ≈ 0.571` vs `1.0`).
//!
//! ## Serialized Layout (`compressed_bytes = 8 + mse_bytes + qjl_bytes`)
//! - `bytes[0..4]`: `k_scale = ||k||_2 / sqrt(D)` (little-endian `f32`)
//! - `bytes[4..8]`: `r_scale = ||r||_2 * sqrt(pi / 2) / D` (little-endian `f32`)
//! - `bytes[8 .. 8 + mse_bytes]`: bit-packed 2-bit / 3-bit / 4-bit centroid indices
//! - `bytes[8 + mse_bytes ..]`: bit-packed 1-bit QJL residual sign sketch
//!
//! For `head_dim = 128`:
//! - FP16 baseline: `256 bytes/token/head` (FP32: `512 bytes/token/head`)
//! - [`TurboKvMode::Bits3Qjl1`]: `48 + 16 + 8 = 72 bytes` (**3.56× vs FP16, 7.11× vs FP32**)
//! - [`TurboKvMode::Bits2Qjl1`]: `32 + 16 + 8 = 56 bytes` (**4.57× vs FP16, 9.14× vs FP32**)
//! - [`TurboKvMode::Bits4Qjl1`]: `64 + 16 + 8 = 88 bytes` (**2.91× vs FP16, 5.82× vs FP32**)

use crate::math::{abs_f32, sqrt_f32};
use crate::KernelError;

/// Maximum supported KV head dimension (stack scratch sizing).
pub const TURBO_KV_MAX_DIM: usize = 256;

/// Header size in bytes: `k_scale: f32` + `r_scale: f32`.
pub const TURBO_KV_HEADER_BYTES: usize = 8;

/// Exact `sqrt(pi / 2)` scaling constant for unbiased 1-bit QJL inner-product estimation.
const SQRT_PI_OVER_2: f32 = 1.253_314_137_315_500_1;

/// Exact 2-bit symmetric Lloyd-Max centroids for standard normal `N(0, 1)`.
/// Theoretical MSE distortion = `0.117482` (`9.30 dB` SQNR).
pub const LLOYD_MAX_2BIT: [f32; 4] = [-1.510_417_61, -0.452_780_03, 0.452_780_03, 1.510_417_61];
const BOUNDS_2BIT: [f32; 3] = [-0.981_598_82, 0.0, 0.981_598_82];

/// Exact 3-bit symmetric Lloyd-Max centroids for standard normal `N(0, 1)`.
/// Theoretical MSE distortion = `0.034548` (`14.62 dB` SQNR).
pub const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.151_945_70,
    -1.343_909_28,
    -0.756_005_28,
    -0.245_094_18,
    0.245_094_18,
    0.756_005_28,
    1.343_909_28,
    2.151_945_70,
];
const BOUNDS_3BIT: [f32; 7] = [
    -1.747_927_49,
    -1.049_957_28,
    -0.500_549_73,
    0.0,
    0.500_549_73,
    1.049_957_28,
    1.747_927_49,
];

/// Exact 4-bit symmetric Lloyd-Max centroids for standard normal `N(0, 1)`.
/// Theoretical MSE distortion = `0.009501` (`20.22 dB` SQNR).
pub const LLOYD_MAX_4BIT: [f32; 16] = [
    -2.732_896_76,
    -2.069_364_26,
    -1.618_400_44,
    -1.256_564_85,
    -0.942_629_10,
    -0.656_981_75,
    -0.388_188_71,
    -0.128_443_00,
    0.128_443_00,
    0.388_188_71,
    0.656_981_75,
    0.942_629_10,
    1.256_564_85,
    1.618_400_44,
    2.069_364_26,
    2.732_896_76,
];
const BOUNDS_4BIT: [f32; 15] = [
    -2.401_130_51,
    -1.843_882_35,
    -1.437_482_64,
    -1.099_596_97,
    -0.799_805_43,
    -0.522_585_23,
    -0.258_315_86,
    0.0,
    0.258_315_86,
    0.522_585_23,
    0.799_805_43,
    1.099_596_97,
    1.437_482_64,
    1.843_882_35,
    2.401_130_51,
];

/// Fast-TurboQuant bit budget for the MSE stage (+ always 1-bit QJL residual sketch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TurboKvMode {
    /// 2-bit Lloyd-Max MSE + 1-bit QJL residual (`56 B` at `D=128`, `4.57×` vs FP16).
    Bits2Qjl1 = 2,
    /// 3-bit Lloyd-Max MSE + 1-bit QJL residual (`72 B` at `D=128`, `3.56×` vs FP16).
    Bits3Qjl1 = 3,
    /// 4-bit Lloyd-Max MSE + 1-bit QJL residual (`88 B` at `D=128`, `2.91×` vs FP16).
    Bits4Qjl1 = 4,
}

impl TurboKvMode {
    /// Bits per dimension allocated to the MSE Lloyd-Max stage.
    #[inline]
    pub const fn mse_bits(self) -> usize {
        self as usize
    }

    /// Packed byte count of the MSE stage for vector dimension `dim`.
    #[inline]
    pub const fn mse_bytes(self, dim: usize) -> usize {
        (dim * self.mse_bits()) / 8
    }

    /// Packed byte count of the 1-bit QJL residual sign sketch for dimension `dim`.
    #[inline]
    pub const fn qjl_bytes(dim: usize) -> usize {
        dim / 8
    }
}

/// Returns `true` for supported Fast-TurboQuant head dimensions (`32 | 64 | 128 | 256`).
#[inline]
pub const fn is_valid_turbo_dim(dim: usize) -> bool {
    matches!(dim, 32 | 64 | 128 | 256)
}

/// SplitMix64 mixing function for deterministic Rademacher sign masks.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Build a 256-bit Rademacher sign mask (`bit == 1` => negate element).
const fn build_sign_mask(seed: u64) -> [u64; 4] {
    [
        splitmix64(seed ^ 0x0123_4567_89ab_cdef),
        splitmix64(seed ^ 0xfedc_ba98_7654_3210),
        splitmix64(seed ^ 0xa5a5_5a5a_f0f0_0f0f),
        splitmix64(seed ^ 0x5555_aaaa_3333_cccc),
    ]
}

/// Precomputed 16-entry sign-bit XOR mask table for branchless 4-lane Rademacher flips
/// (`bit == 1` => XOR `0x8000_0000` to negate).
const SIGN_XOR_LUT: [[u32; 4]; 16] = {
    let mut lut = [[0u32; 4]; 16];
    let mut i = 0usize;
    while i < 16 {
        lut[i] = [
            if (i & 1) != 0 { 0x8000_0000 } else { 0 },
            if (i & 2) != 0 { 0x8000_0000 } else { 0 },
            if (i & 4) != 0 { 0x8000_0000 } else { 0 },
            if (i & 8) != 0 { 0x8000_0000 } else { 0 },
        ];
        i += 1;
    }
    lut
};

/// Precomputed 16-entry QJL sign multiplier table (`bit == 1` => `+1.0`, `bit == 0` => `-1.0`).
/// Lets `dot_qjl_packed` emit branchless 4-lane `fmla` with zero integer/FP domain crossing.
const QJL_SIGN_F32_LUT: [[f32; 4]; 16] = {
    let mut lut = [[0.0f32; 4]; 16];
    let mut i = 0usize;
    while i < 16 {
        lut[i] = [
            if (i & 1) != 0 { 1.0 } else { -1.0 },
            if (i & 2) != 0 { 1.0 } else { -1.0 },
            if (i & 4) != 0 { 1.0 } else { -1.0 },
            if (i & 8) != 0 { 1.0 } else { -1.0 },
        ];
        i += 1;
    }
    lut
};

/// Precomputed 256-entry 2-bit Lloyd-Max centroid quad LUT (4 KB, L1-resident).
/// Maps each packed byte directly to its `[f32; 4]` centroids for single-load SIMD `fmla`.
const LLOYD_MAX_2BIT_QUAD_LUT: [[f32; 4]; 256] = {
    let mut lut = [[0.0f32; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        lut[b] = [
            LLOYD_MAX_2BIT[b & 0x03],
            LLOYD_MAX_2BIT[(b >> 2) & 0x03],
            LLOYD_MAX_2BIT[(b >> 4) & 0x03],
            LLOYD_MAX_2BIT[(b >> 6) & 0x03],
        ];
        b += 1;
    }
    lut
};

/// Precomputed 64-entry 3-bit Lloyd-Max centroid pair LUT (512 B, L1-resident).
const LLOYD_MAX_3BIT_PAIR_LUT: [[f32; 2]; 64] = {
    let mut lut = [[0.0f32; 2]; 64];
    let mut p = 0usize;
    while p < 64 {
        lut[p] = [LLOYD_MAX_3BIT[p & 0x07], LLOYD_MAX_3BIT[(p >> 3) & 0x07]];
        p += 1;
    }
    lut
};

/// Precomputed 256-entry 4-bit Lloyd-Max centroid pair LUT (2 KB, L1-resident).
const LLOYD_MAX_4BIT_PAIR_LUT: [[f32; 2]; 256] = {
    let mut lut = [[0.0f32; 2]; 256];
    let mut b = 0usize;
    while b < 256 {
        lut[b] = [LLOYD_MAX_4BIT[b & 0x0f], LLOYD_MAX_4BIT[(b >> 4) & 0x0f]];
        b += 1;
    }
    lut
};

/// Normal-range threshold where `sum(x_i^2)` for `d <= 256` cannot overflow or underflow `f32`.
const NORM_FAST_MIN: f32 = 1e-15;
const NORM_FAST_MAX: f32 = 1e15;

/// Copy `src` into `dst`, apply deterministic Rademacher sign flips (`±1`), and return
/// `false` if any input element is non-finite (`NaN` or `±Inf`). Branchless 4-lane SIMD loop.
#[inline]
fn copy_apply_signs_check_finite(src: &[f32], dst: &mut [f32], mask: &[u64; 4]) -> bool {
    let n = src.len().min(dst.len());
    let src = &src[..n];
    let dst = &mut dst[..n];
    let mut bad = [0u32; 4];
    let mut word_idx = 0usize;
    for (sc64, dc64) in src.chunks(64).zip(dst.chunks_mut(64)) {
        let mut bits = mask[word_idx];
        word_idx += 1;
        let mut s_it = sc64.chunks_exact(4);
        let mut d_it = dc64.chunks_exact_mut(4);
        for (s4, d4) in s_it.by_ref().zip(d_it.by_ref()) {
            let m = SIGN_XOR_LUT[(bits & 0x0f) as usize];
            bits >>= 4;
            let raw = [s4[0].to_bits(), s4[1].to_bits(), s4[2].to_bits(), s4[3].to_bits()];
            let out = [
                f32::from_bits(raw[0] ^ m[0]),
                f32::from_bits(raw[1] ^ m[1]),
                f32::from_bits(raw[2] ^ m[2]),
                f32::from_bits(raw[3] ^ m[3]),
            ];
            d4.copy_from_slice(&out);
            for k in 0..4 {
                bad[k] |= ((raw[k] & 0x7f80_0000) == 0x7f80_0000) as u32;
            }
        }
        for (sv, dv) in s_it.remainder().iter().zip(d_it.into_remainder().iter_mut()) {
            let raw = sv.to_bits();
            bad[0] |= ((raw & 0x7f80_0000) == 0x7f80_0000) as u32;
            let sign = if (bits & 1) != 0 { 0x8000_0000 } else { 0 };
            *dv = f32::from_bits(raw ^ sign);
            bits >>= 1;
        }
    }
    (bad[0] | bad[1] | bad[2] | bad[3]) == 0
}

/// Apply deterministic Rademacher sign flips (`±1`) in place — **0 multiplications**,
/// branchless 4-lane XOR mask via [`SIGN_XOR_LUT`].
#[inline]
fn apply_signs_inplace(x: &mut [f32], mask: &[u64; 4]) {
    let mut word_idx = 0usize;
    for c64 in x.chunks_mut(64) {
        let mut bits = mask[word_idx];
        word_idx += 1;
        let mut it = c64.chunks_exact_mut(4);
        for c4 in it.by_ref() {
            let m = SIGN_XOR_LUT[(bits & 0x0f) as usize];
            bits >>= 4;
            c4[0] = f32::from_bits(c4[0].to_bits() ^ m[0]);
            c4[1] = f32::from_bits(c4[1].to_bits() ^ m[1]);
            c4[2] = f32::from_bits(c4[2].to_bits() ^ m[2]);
            c4[3] = f32::from_bits(c4[3].to_bits() ^ m[3]);
        }
        for v in it.into_remainder().iter_mut() {
            let sign = if (bits & 1) != 0 { 0x8000_0000 } else { 0 };
            *v = f32::from_bits(v.to_bits() ^ sign);
            bits >>= 1;
        }
    }
}

/// Helper: radix-4 stage pair `(HALF, 2 * HALF)` on slices whose chunk stride is compile-time known.
/// Fixed offsets eliminate LLVM's runtime aliasing checks, scalar fallbacks, and stack spills.
#[inline]
fn fwht_r4_stage<const HALF: usize>(x: &mut [f32]) {
    debug_assert_eq!(HALF % 4, 0);
    let stride = HALF * 4;
    for blk in x.chunks_exact_mut(stride) {
        let mut off = 0usize;
        while off < HALF {
            let a = off;
            let b = off + HALF;
            let c = off + HALF * 2;
            let d = off + HALF * 3;
            let u0 = [blk[a], blk[a + 1], blk[a + 2], blk[a + 3]];
            let u1 = [blk[b], blk[b + 1], blk[b + 2], blk[b + 3]];
            let u2 = [blk[c], blk[c + 1], blk[c + 2], blk[c + 3]];
            let u3 = [blk[d], blk[d + 1], blk[d + 2], blk[d + 3]];
            let mut r0 = [0.0f32; 4];
            let mut r1 = [0.0f32; 4];
            let mut r2 = [0.0f32; 4];
            let mut r3 = [0.0f32; 4];
            for k in 0..4 {
                let s0 = u0[k] + u1[k];
                let d0 = u0[k] - u1[k];
                let s1 = u2[k] + u3[k];
                let d1 = u2[k] - u3[k];
                r0[k] = s0 + s1;
                r1[k] = d0 + d1;
                r2[k] = s0 - s1;
                r3[k] = d0 - d1;
            }
            blk[a..a + 4].copy_from_slice(&r0);
            blk[b..b + 4].copy_from_slice(&r1);
            blk[c..c + 4].copy_from_slice(&r2);
            blk[d..d + 4].copy_from_slice(&r3);
            off += 4;
        }
    }
}

/// Helper: single trailing radix-2 stage `HALF` with compile-time stride.
#[inline]
fn fwht_r2_stage<const HALF: usize>(x: &mut [f32]) {
    debug_assert_eq!(HALF % 4, 0);
    let stride = HALF * 2;
    for blk in x.chunks_exact_mut(stride) {
        let mut off = 0usize;
        while off < HALF {
            let a = off;
            let b = off + HALF;
            let u = [blk[a], blk[a + 1], blk[a + 2], blk[a + 3]];
            let v = [blk[b], blk[b + 1], blk[b + 2], blk[b + 3]];
            let add = [u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3]];
            let sub = [u[0] - v[0], u[1] - v[1], u[2] - v[2], u[3] - v[3]];
            blk[a..a + 4].copy_from_slice(&add);
            blk[b..b + 4].copy_from_slice(&sub);
            off += 4;
        }
    }
}

/// Helper: stages `half = 1` and `half = 2` as a 4-wide radix-4 butterfly.
/// Keeping the body to 1 quad lets LLVM's loop vectorizer emit `ld4.4s`/`st4.4s` SIMD cleanly.
#[inline]
fn fwht_stage_1_2(x: &mut [f32]) {
    for q in x.chunks_exact_mut(4) {
        let a = q[0];
        let b = q[1];
        let c = q[2];
        let d = q[3];
        let s0 = a + b;
        let d0 = a - b;
        let s1 = c + d;
        let d1 = c - d;
        q[0] = s0 + s1;
        q[1] = d0 + d1;
        q[2] = s0 - s1;
        q[3] = d0 - d1;
    }
}

/// Cold generic fallback for powers of 2 outside `{1, 2, 32, 64, 128, 256}`.
/// Out-of-line so `fwht_inplace` keeps zero callee-save / stack-frame overhead on hot KV dims.
#[cold]
#[inline(never)]
fn fwht_generic_fallback(x: &mut [f32]) {
    let n = x.len();
    fwht_stage_1_2(x);
    let mut half = 4usize;
    while (half << 1) < n {
        let stride = half << 2;
        for blk in x.chunks_exact_mut(stride) {
            let (ab, cd) = blk.split_at_mut(half << 1);
            let (a, b) = ab.split_at_mut(half);
            let (c, d) = cd.split_at_mut(half);
            for (((qa, qb), qc), qd) in a
                .chunks_exact_mut(4)
                .zip(b.chunks_exact_mut(4))
                .zip(c.chunks_exact_mut(4))
                .zip(d.chunks_exact_mut(4))
            {
                let u0 = [qa[0], qa[1], qa[2], qa[3]];
                let u1 = [qb[0], qb[1], qb[2], qb[3]];
                let u2 = [qc[0], qc[1], qc[2], qc[3]];
                let u3 = [qd[0], qd[1], qd[2], qd[3]];
                let mut r0 = [0.0f32; 4];
                let mut r1 = [0.0f32; 4];
                let mut r2 = [0.0f32; 4];
                let mut r3 = [0.0f32; 4];
                for k in 0..4 {
                    let s0 = u0[k] + u1[k];
                    let d0 = u0[k] - u1[k];
                    let s1 = u2[k] + u3[k];
                    let d1 = u2[k] - u3[k];
                    r0[k] = s0 + s1;
                    r1[k] = d0 + d1;
                    r2[k] = s0 - s1;
                    r3[k] = d0 - d1;
                }
                qa.copy_from_slice(&r0);
                qb.copy_from_slice(&r1);
                qc.copy_from_slice(&r2);
                qd.copy_from_slice(&r3);
            }
        }
        half = stride;
    }
    if half < n {
        let stride = half << 1;
        for blk in x.chunks_exact_mut(stride) {
            let (left, right) = blk.split_at_mut(half);
            for (l, r) in left.chunks_exact_mut(4).zip(right.chunks_exact_mut(4)) {
                let u = [l[0], l[1], l[2], l[3]];
                let v = [r[0], r[1], r[2], r[3]];
                let add = [u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3]];
                let sub = [u[0] - v[0], u[1] - v[1], u[2] - v[2], u[3] - v[3]];
                l.copy_from_slice(&add);
                r.copy_from_slice(&sub);
            }
        }
    }
}

/// Multiplier-free in-place Fast Walsh-Hadamard Transform (`H * x`).
///
/// Requires `x.len()` to be a non-zero power of 2. Uses strictly additions and
/// subtractions (**0 multiplications**). Satisfies the involution identity
/// `fwht_inplace(fwht_inplace(x)) == D * x` and is bit-exact with the canonical
/// radix-2 butterfly schedule.
///
/// Unrolls stages `half = 1` & `2` as a 4-wide radix-4 butterfly and dispatches
/// supported KV dimensions (`32 | 64 | 128 | 256`) through compile-time-strided
/// radix-4/radix-2 stages so LLVM eliminates aliasing checks and spills and emits
/// pure 4-wide SIMD `fadd.4s`/`fsub.4s` instructions.
pub fn fwht_inplace(x: &mut [f32]) -> Result<(), KernelError> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(KernelError::UnalignedDimension);
    }
    match n {
        1 => Ok(()),
        2 => {
            let u = x[0];
            let v = x[1];
            x[0] = u + v;
            x[1] = u - v;
            Ok(())
        }
        32 => {
            fwht_stage_1_2(x);
            fwht_r4_stage::<4>(x);
            fwht_r2_stage::<16>(x);
            Ok(())
        }
        64 => {
            fwht_stage_1_2(x);
            fwht_r4_stage::<4>(x);
            fwht_r4_stage::<16>(x);
            Ok(())
        }
        128 => {
            fwht_stage_1_2(x);
            fwht_r4_stage::<4>(x);
            fwht_r4_stage::<16>(x);
            fwht_r2_stage::<64>(x);
            Ok(())
        }
        256 => {
            fwht_stage_1_2(x);
            fwht_r4_stage::<4>(x);
            fwht_r4_stage::<16>(x);
            fwht_r4_stage::<64>(x);
            Ok(())
        }
        _ => {
            fwht_generic_fallback(x);
            Ok(())
        }
    }
}

/// Normalized orthonormal Fast Walsh-Hadamard Transform (`H * x / sqrt(D)`).
///
/// Satisfies exact orthogonality `⟨H_norm(x), H_norm(y)⟩ = ⟨x, y⟩` and exact
/// involution `H_norm(H_norm(x)) = x`.
pub fn fwht_normalized_inplace(x: &mut [f32]) -> Result<(), KernelError> {
    fwht_inplace(x)?;
    let inv_sqrt_n = 1.0 / sqrt_f32(x.len() as f32);
    for v in x.iter_mut() {
        *v *= inv_sqrt_n;
    }
    Ok(())
}

/// Pre-rotated query vector ready to dot against any number of compressed KV entries.
///
/// Constructed once per attention query via [`TurboKvCodec::prepare_query`] with zero
/// heap allocation.
#[derive(Clone, Copy, Debug)]
pub struct PreparedQuery {
    dim: usize,
    /// Orthonormal rotated query `R_1(q) = H_norm(S_1 * q)`.
    pub q_rot: [f32; TURBO_KV_MAX_DIM],
    /// Unnormalized QJL query `H(S_2 * R_1(q))`. Paired with `r_scale = ||r||_2 * sqrt(pi/2) / D`.
    pub q_qjl: [f32; TURBO_KV_MAX_DIM],
}

impl PreparedQuery {
    /// Active head dimension stored in this prepared query.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// Fast-TurboQuant codec for a fixed `(dim, mode, seed)` configuration.
///
/// Pure value type (`Copy`, zero heap allocation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurboKvCodec {
    dim: usize,
    mode: TurboKvMode,
    seed: u64,
    inv_sqrt_dim: f32,
    qjl_r_factor: f32,
    signs_mse: [u64; 4],
    signs_qjl: [u64; 4],
}

impl TurboKvCodec {
    /// Create a new Fast-TurboQuant codec for `dim ∈ {32, 64, 128, 256}`.
    pub fn new(dim: usize, mode: TurboKvMode, seed: u64) -> Result<Self, KernelError> {
        if !is_valid_turbo_dim(dim) {
            return Err(KernelError::UnalignedDimension);
        }
        let d_f32 = dim as f32;
        let inv_sqrt_dim = 1.0 / sqrt_f32(d_f32);
        // Combined with unnormalized H(S_2 * R_1(q)) in PreparedQuery::q_qjl:
        //   r_norm * sqrt(pi / (2 * D)) * <R_2(q_rot), sign(R_2(r))>
        // = r_norm * sqrt(pi / 2) / D   * <H(S_2 * q_rot), sign(H(S_2 * r))>
        let qjl_r_factor = SQRT_PI_OVER_2 / d_f32;
        let signs_mse = build_sign_mask(seed);
        let signs_qjl = build_sign_mask(splitmix64(seed ^ 0x9e37_79b9_7f4a_7c15));
        Ok(Self {
            dim,
            mode,
            seed,
            inv_sqrt_dim,
            qjl_r_factor,
            signs_mse,
            signs_qjl,
        })
    }

    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub const fn mode(&self) -> TurboKvMode {
        self.mode
    }

    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Exact serialized byte size per compressed KV vector.
    #[inline]
    pub const fn compressed_bytes_for(dim: usize, mode: TurboKvMode) -> usize {
        TURBO_KV_HEADER_BYTES + mode.mse_bytes(dim) + TurboKvMode::qjl_bytes(dim)
    }

    /// Exact serialized byte size per compressed KV vector for this codec.
    #[inline]
    pub const fn compressed_bytes(&self) -> usize {
        Self::compressed_bytes_for(self.dim, self.mode)
    }

    /// Baseline FP16 vector size in bytes (`2 * dim`).
    #[inline]
    pub const fn fp16_bytes(&self) -> usize {
        self.dim * 2
    }

    /// Baseline FP32 vector size in bytes (`4 * dim`).
    #[inline]
    pub const fn fp32_bytes(&self) -> usize {
        self.dim * 4
    }

    /// Compression ratio relative to FP16 KV cache.
    #[inline]
    pub fn compression_ratio_vs_fp16(&self) -> f32 {
        (self.fp16_bytes() as f32) / (self.compressed_bytes() as f32)
    }

    /// Compression ratio relative to FP32 KV cache.
    #[inline]
    pub fn compression_ratio_vs_fp32(&self) -> f32 {
        (self.fp32_bytes() as f32) / (self.compressed_bytes() as f32)
    }

    /// Compress a single FP32 key/value vector `k` (length `dim`) into `out`
    /// (length `self.compressed_bytes()`). Zero heap allocations.
    pub fn compress(&self, k: &[f32], out: &mut [u8]) -> Result<(), KernelError> {
        let d = self.dim;
        let expected_out = self.compressed_bytes();
        if k.len() != d || out.len() != expected_out {
            return Err(KernelError::DimensionMismatch);
        }

        // 1. Fuse finite-check + copy + R_1 sign flips before mutating `out`.
        let mut buf = [0.0f32; TURBO_KV_MAX_DIM];
        let y = &mut buf[..d];
        if !copy_apply_signs_check_finite(k, y, &self.signs_mse) {
            return Err(KernelError::InvalidParameter);
        }
        fwht_inplace(y)?;

        // Scale by `1 / sqrt(D)` while tracking `max_abs`, non-finiteness, and 4-lane `raw_norm_sq`.
        let inv_sqrt_d = self.inv_sqrt_dim;
        let mut bad = [0u32; 4];
        let mut max_vec = [0.0f32; 4];
        let mut sq_vec = [0.0f32; 4];
        for c4 in y.chunks_exact_mut(4) {
            let scaled = [
                c4[0] * inv_sqrt_d,
                c4[1] * inv_sqrt_d,
                c4[2] * inv_sqrt_d,
                c4[3] * inv_sqrt_d,
            ];
            c4.copy_from_slice(&scaled);
            for j in 0..4 {
                bad[j] |= ((scaled[j].to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
                let av = abs_f32(scaled[j]);
                if av > max_vec[j] {
                    max_vec[j] = av;
                }
                sq_vec[j] += scaled[j] * scaled[j];
            }
        }
        if (bad[0] | bad[1] | bad[2] | bad[3]) != 0 {
            return Err(KernelError::InvalidParameter);
        }
        let m01 = if max_vec[0] > max_vec[1] { max_vec[0] } else { max_vec[1] };
        let m23 = if max_vec[2] > max_vec[3] { max_vec[2] } else { max_vec[3] };
        let max_abs = if m01 > m23 { m01 } else { m23 };

        if max_abs == 0.0 {
            out.fill(0);
            return Ok(());
        }

        // Fast normal-range norm (no overflow/underflow for `d <= 256`); fall back to
        // `max_abs`-rescaled summation for extreme finite `f32` norms.
        let k_scale = if max_abs >= NORM_FAST_MIN && max_abs <= NORM_FAST_MAX {
            let raw_norm_sq = (sq_vec[0] + sq_vec[1]) + (sq_vec[2] + sq_vec[3]);
            sqrt_f32(raw_norm_sq) * inv_sqrt_d
        } else if max_abs >= f32::MIN_POSITIVE {
            let inv_max = 1.0 / max_abs;
            let mut sum = [0.0f32; 4];
            for c4 in y.chunks_exact(4) {
                for j in 0..4 {
                    let t = c4[j] * inv_max;
                    sum[j] += t * t;
                }
            }
            (sqrt_f32((sum[0] + sum[1]) + (sum[2] + sum[3])) * inv_sqrt_d) * max_abs
        } else {
            let mut sum = [0.0f32; 4];
            for c4 in y.chunks_exact(4) {
                for j in 0..4 {
                    let t = c4[j] / max_abs;
                    sum[j] += t * t;
                }
            }
            (sqrt_f32((sum[0] + sum[1]) + (sum[2] + sum[3])) * inv_sqrt_d) * max_abs
        };
        if !k_scale.is_finite() {
            return Err(KernelError::InvalidParameter);
        }
        if k_scale == 0.0 {
            out.fill(0);
            return Ok(());
        }
        let inv_k_scale = if k_scale >= f32::MIN_POSITIVE {
            1.0 / k_scale
        } else {
            0.0
        };

        let mse_bytes = self.mode.mse_bytes(d);
        let (header, rest) = out.split_at_mut(TURBO_KV_HEADER_BYTES);
        let (mse_dst, qjl_dst) = rest.split_at_mut(mse_bytes);

        // 2. Branchless Lloyd-Max MSE quantization + direct bit-packing + residual + norm tracking.
        //    Since `y` and `k_scale` and centroids are strictly finite, any overflow in
        //    `r = y - k_scale * centroid` becomes `±Inf`, caught by `!r_max.is_finite()`.
        let mut r_max_vec = [0.0f32; 4];
        let mut r_sq_vec = [0.0f32; 4];
        match self.mode {
            TurboKvMode::Bits2Qjl1 => {
                for (out_byte, y4) in mse_dst.iter_mut().zip(y.chunks_exact_mut(4)) {
                    let yv = [y4[0], y4[1], y4[2], y4[3]];
                    let z = if inv_k_scale != 0.0 {
                        [
                            yv[0] * inv_k_scale,
                            yv[1] * inv_k_scale,
                            yv[2] * inv_k_scale,
                            yv[3] * inv_k_scale,
                        ]
                    } else {
                        [yv[0] / k_scale, yv[1] / k_scale, yv[2] / k_scale, yv[3] / k_scale]
                    };
                    let idx = [
                        quantize_2bit(z[0]),
                        quantize_2bit(z[1]),
                        quantize_2bit(z[2]),
                        quantize_2bit(z[3]),
                    ];
                    *out_byte = idx[0] | (idx[1] << 2) | (idx[2] << 4) | (idx[3] << 6);
                    let c = LLOYD_MAX_2BIT_QUAD_LUT[*out_byte as usize];
                    let r = [
                        yv[0] - k_scale * c[0],
                        yv[1] - k_scale * c[1],
                        yv[2] - k_scale * c[2],
                        yv[3] - k_scale * c[3],
                    ];
                    y4.copy_from_slice(&r);
                    for j in 0..4 {
                        let ar = abs_f32(r[j]);
                        if ar > r_max_vec[j] {
                            r_max_vec[j] = ar;
                        }
                        r_sq_vec[j] += r[j] * r[j];
                    }
                }
            }
            TurboKvMode::Bits3Qjl1 => {
                for (out_c, y8) in mse_dst.chunks_exact_mut(3).zip(y.chunks_exact_mut(8)) {
                    let yv0 = [y8[0], y8[1], y8[2], y8[3]];
                    let yv1 = [y8[4], y8[5], y8[6], y8[7]];
                    let (z0, z1) = if inv_k_scale != 0.0 {
                        (
                            [
                                yv0[0] * inv_k_scale,
                                yv0[1] * inv_k_scale,
                                yv0[2] * inv_k_scale,
                                yv0[3] * inv_k_scale,
                            ],
                            [
                                yv1[0] * inv_k_scale,
                                yv1[1] * inv_k_scale,
                                yv1[2] * inv_k_scale,
                                yv1[3] * inv_k_scale,
                            ],
                        )
                    } else {
                        (
                            [yv0[0] / k_scale, yv0[1] / k_scale, yv0[2] / k_scale, yv0[3] / k_scale],
                            [yv1[0] / k_scale, yv1[1] / k_scale, yv1[2] / k_scale, yv1[3] / k_scale],
                        )
                    };
                    let i0 = [
                        quantize_3bit(z0[0]),
                        quantize_3bit(z0[1]),
                        quantize_3bit(z0[2]),
                        quantize_3bit(z0[3]),
                    ];
                    let i1 = [
                        quantize_3bit(z1[0]),
                        quantize_3bit(z1[1]),
                        quantize_3bit(z1[2]),
                        quantize_3bit(z1[3]),
                    ];
                    let packed = (i0[0] as u32)
                        | ((i0[1] as u32) << 3)
                        | ((i0[2] as u32) << 6)
                        | ((i0[3] as u32) << 9)
                        | ((i1[0] as u32) << 12)
                        | ((i1[1] as u32) << 15)
                        | ((i1[2] as u32) << 18)
                        | ((i1[3] as u32) << 21);
                    out_c[0] = packed as u8;
                    out_c[1] = (packed >> 8) as u8;
                    out_c[2] = (packed >> 16) as u8;
                    let c0 = [
                        LLOYD_MAX_3BIT[i0[0] as usize],
                        LLOYD_MAX_3BIT[i0[1] as usize],
                        LLOYD_MAX_3BIT[i0[2] as usize],
                        LLOYD_MAX_3BIT[i0[3] as usize],
                    ];
                    let c1 = [
                        LLOYD_MAX_3BIT[i1[0] as usize],
                        LLOYD_MAX_3BIT[i1[1] as usize],
                        LLOYD_MAX_3BIT[i1[2] as usize],
                        LLOYD_MAX_3BIT[i1[3] as usize],
                    ];
                    let r0 = [
                        yv0[0] - k_scale * c0[0],
                        yv0[1] - k_scale * c0[1],
                        yv0[2] - k_scale * c0[2],
                        yv0[3] - k_scale * c0[3],
                    ];
                    let r1 = [
                        yv1[0] - k_scale * c1[0],
                        yv1[1] - k_scale * c1[1],
                        yv1[2] - k_scale * c1[2],
                        yv1[3] - k_scale * c1[3],
                    ];
                    y8[..4].copy_from_slice(&r0);
                    y8[4..].copy_from_slice(&r1);
                    for j in 0..4 {
                        let a0 = abs_f32(r0[j]);
                        let a1 = abs_f32(r1[j]);
                        let m = if a0 > a1 { a0 } else { a1 };
                        if m > r_max_vec[j] {
                            r_max_vec[j] = m;
                        }
                        r_sq_vec[j] += r0[j] * r0[j] + r1[j] * r1[j];
                    }
                }
            }
            TurboKvMode::Bits4Qjl1 => {
                for (out_p, y4) in mse_dst.chunks_exact_mut(2).zip(y.chunks_exact_mut(4)) {
                    let yv = [y4[0], y4[1], y4[2], y4[3]];
                    let z = if inv_k_scale != 0.0 {
                        [
                            yv[0] * inv_k_scale,
                            yv[1] * inv_k_scale,
                            yv[2] * inv_k_scale,
                            yv[3] * inv_k_scale,
                        ]
                    } else {
                        [yv[0] / k_scale, yv[1] / k_scale, yv[2] / k_scale, yv[3] / k_scale]
                    };
                    let idx = [
                        quantize_4bit(z[0]),
                        quantize_4bit(z[1]),
                        quantize_4bit(z[2]),
                        quantize_4bit(z[3]),
                    ];
                    let b0 = idx[0] | (idx[1] << 4);
                    let b1 = idx[2] | (idx[3] << 4);
                    out_p[0] = b0;
                    out_p[1] = b1;
                    let c = [
                        LLOYD_MAX_4BIT[idx[0] as usize],
                        LLOYD_MAX_4BIT[idx[1] as usize],
                        LLOYD_MAX_4BIT[idx[2] as usize],
                        LLOYD_MAX_4BIT[idx[3] as usize],
                    ];
                    let r = [
                        yv[0] - k_scale * c[0],
                        yv[1] - k_scale * c[1],
                        yv[2] - k_scale * c[2],
                        yv[3] - k_scale * c[3],
                    ];
                    y4.copy_from_slice(&r);
                    for j in 0..4 {
                        let ar = abs_f32(r[j]);
                        if ar > r_max_vec[j] {
                            r_max_vec[j] = ar;
                        }
                        r_sq_vec[j] += r[j] * r[j];
                    }
                }
            }
        }

        let rm01 = if r_max_vec[0] > r_max_vec[1] { r_max_vec[0] } else { r_max_vec[1] };
        let rm23 = if r_max_vec[2] > r_max_vec[3] { r_max_vec[2] } else { r_max_vec[3] };
        let r_max = if rm01 > rm23 { rm01 } else { rm23 };
        if !r_max.is_finite() {
            return Err(KernelError::InvalidParameter);
        }

        // Normal-range residuals skip the `1 / r_max` rescaling pass (positive scaling
        // preserves QJL signs and `d <= 256` cannot overflow/underflow FWHT in `[1e-15, 1e15]`).
        let r_scale = if r_max == 0.0 {
            0.0
        } else if r_max >= NORM_FAST_MIN && r_max <= NORM_FAST_MAX {
            let raw_r_sq = (r_sq_vec[0] + r_sq_vec[1]) + (r_sq_vec[2] + r_sq_vec[3]);
            sqrt_f32(raw_r_sq) * self.qjl_r_factor
        } else if r_max >= f32::MIN_POSITIVE {
            let inv_r_max = 1.0 / r_max;
            let mut sum = [0.0f32; 4];
            for r4 in y.chunks_exact_mut(4) {
                for j in 0..4 {
                    let t = r4[j] * inv_r_max;
                    r4[j] = t;
                    sum[j] += t * t;
                }
            }
            (sqrt_f32((sum[0] + sum[1]) + (sum[2] + sum[3])) * self.qjl_r_factor) * r_max
        } else {
            let mut sum = [0.0f32; 4];
            for r4 in y.chunks_exact_mut(4) {
                for j in 0..4 {
                    let t = r4[j] / r_max;
                    r4[j] = t;
                    sum[j] += t * t;
                }
            }
            (sqrt_f32((sum[0] + sum[1]) + (sum[2] + sum[3])) * self.qjl_r_factor) * r_max
        };
        if !r_scale.is_finite() {
            return Err(KernelError::InvalidParameter);
        }

        // 3. 1-bit QJL residual sign projection via second Rademacher-FWHT `R_2`.
        apply_signs_inplace(y, &self.signs_qjl);
        fwht_inplace(y)?;
        pack_qjl_signs(y, qjl_dst);

        header[0..4].copy_from_slice(&k_scale.to_le_bytes());
        header[4..8].copy_from_slice(&r_scale.to_le_bytes());
        Ok(())
    }

    /// Pre-rotate a query vector `q` (length `dim`) once for fast asymmetric dot products.
    pub fn prepare_query(&self, q: &[f32]) -> Result<PreparedQuery, KernelError> {
        let d = self.dim;
        if q.len() != d {
            return Err(KernelError::DimensionMismatch);
        }
        let mut pq = PreparedQuery {
            dim: d,
            q_rot: [0.0f32; TURBO_KV_MAX_DIM],
            q_qjl: [0.0f32; TURBO_KV_MAX_DIM],
        };

        // q_rot = H_norm(S_1 * q) with fused finite check + sign flips.
        let qr = &mut pq.q_rot[..d];
        if !copy_apply_signs_check_finite(q, qr, &self.signs_mse) {
            return Err(KernelError::InvalidParameter);
        }
        fwht_inplace(qr)?;
        let inv_sqrt_d = self.inv_sqrt_dim;
        let mut bad = [0u32; 4];
        for c4 in qr.chunks_exact_mut(4) {
            let scaled = [
                c4[0] * inv_sqrt_d,
                c4[1] * inv_sqrt_d,
                c4[2] * inv_sqrt_d,
                c4[3] * inv_sqrt_d,
            ];
            c4.copy_from_slice(&scaled);
            for j in 0..4 {
                bad[j] |= ((scaled[j].to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
            }
        }
        if (bad[0] | bad[1] | bad[2] | bad[3]) != 0 {
            return Err(KernelError::InvalidParameter);
        }

        // q_qjl = H(S_2 * q_rot)  (1/sqrt(D) folded into stored `r_scale`)
        let qq = &mut pq.q_qjl[..d];
        let _ = copy_apply_signs_check_finite(qr, qq, &self.signs_qjl);
        fwht_inplace(qq)?;
        let mut q_bad = [0u32; 4];
        for c4 in qq.chunks_exact(4) {
            for j in 0..4 {
                q_bad[j] |= ((c4[j].to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
            }
        }
        if (q_bad[0] | q_bad[1] | q_bad[2] | q_bad[3]) != 0 {
            return Err(KernelError::InvalidParameter);
        }

        Ok(pq)
    }

    /// Compute unbiased asymmetric dot product `<q, k_hat>` (MSE + 1-bit QJL correction)
    /// directly in the rotated domain without materializing full FP32 `k`.
    ///
    /// Rejects non-finite header scales (`k_scale`, `r_scale`) and non-finite results
    /// with `Err(KernelError::InvalidParameter)`.
    pub fn dot_prepared(
        &self,
        pq: &PreparedQuery,
        compressed_k: &[u8],
    ) -> Result<f32, KernelError> {
        let d = self.dim;
        if pq.dim != d || compressed_k.len() != self.compressed_bytes() {
            return Err(KernelError::DimensionMismatch);
        }
        let k_scale = f32::from_le_bytes([
            compressed_k[0],
            compressed_k[1],
            compressed_k[2],
            compressed_k[3],
        ]);
        let r_scale = f32::from_le_bytes([
            compressed_k[4],
            compressed_k[5],
            compressed_k[6],
            compressed_k[7],
        ]);
        if !k_scale.is_finite() || !r_scale.is_finite() {
            return Err(KernelError::InvalidParameter);
        }
        if k_scale == 0.0 && r_scale == 0.0 {
            return Ok(0.0);
        }
        let mse_bytes = self.mode.mse_bytes(d);
        let mse_src = &compressed_k[TURBO_KV_HEADER_BYTES..TURBO_KV_HEADER_BYTES + mse_bytes];
        let qjl_src = &compressed_k[TURBO_KV_HEADER_BYTES + mse_bytes..];

        let (mse_dot, qjl_dot) = dot_mse_qjl_fused(
            self.mode,
            &pq.q_rot[..d],
            &pq.q_qjl[..d],
            mse_src,
            qjl_src,
        );
        let dot = k_scale * mse_dot + r_scale * qjl_dot;
        if !dot.is_finite() {
            return Err(KernelError::InvalidParameter);
        }
        Ok(dot)
    }

    /// Compute MSE-only asymmetric dot product `<q, k_mse>` (omitting QJL residual term).
    /// Useful for ablating QJL bias/variance reduction against [`Self::dot_prepared`].
    pub fn dot_mse_only(
        &self,
        pq: &PreparedQuery,
        compressed_k: &[u8],
    ) -> Result<f32, KernelError> {
        let d = self.dim;
        if pq.dim != d || compressed_k.len() != self.compressed_bytes() {
            return Err(KernelError::DimensionMismatch);
        }
        let k_scale = f32::from_le_bytes([
            compressed_k[0],
            compressed_k[1],
            compressed_k[2],
            compressed_k[3],
        ]);
        if !k_scale.is_finite() {
            return Err(KernelError::InvalidParameter);
        }
        if k_scale == 0.0 {
            return Ok(0.0);
        }
        let mse_bytes = self.mode.mse_bytes(d);
        let mse_src = &compressed_k[TURBO_KV_HEADER_BYTES..TURBO_KV_HEADER_BYTES + mse_bytes];
        let dot = k_scale * dot_mse_packed(self.mode, &pq.q_rot[..d], mse_src);
        if !dot.is_finite() {
            return Err(KernelError::InvalidParameter);
        }
        Ok(dot)
    }

    /// Convenience one-shot asymmetric dot product `<q, k_hat>`.
    /// For scoring many cached keys against one query, prefer [`Self::prepare_query`]
    /// followed by [`Self::dot_prepared`].
    pub fn dot_compressed_query(
        &self,
        q: &[f32],
        compressed_k: &[u8],
    ) -> Result<f32, KernelError> {
        let pq = self.prepare_query(q)?;
        self.dot_prepared(&pq, compressed_k)
    }

    /// Reconstruct the MSE-stage vector in the rotated domain (`R_1(k_mse)`).
    pub fn dequantize_rotated(
        &self,
        compressed_k: &[u8],
        out: &mut [f32],
    ) -> Result<(), KernelError> {
        let d = self.dim;
        if compressed_k.len() != self.compressed_bytes() || out.len() != d {
            return Err(KernelError::DimensionMismatch);
        }
        let k_scale = f32::from_le_bytes([
            compressed_k[0],
            compressed_k[1],
            compressed_k[2],
            compressed_k[3],
        ]);
        if !k_scale.is_finite() {
            return Err(KernelError::InvalidParameter);
        }
        if k_scale == 0.0 {
            out.fill(0.0);
            return Ok(());
        }
        let mse_bytes = self.mode.mse_bytes(d);
        let mse_src = &compressed_k[TURBO_KV_HEADER_BYTES..TURBO_KV_HEADER_BYTES + mse_bytes];
        unpack_mse_scaled(self.mode, mse_src, k_scale, out);
        Ok(())
    }

    /// Reconstruct the MSE-stage vector back into the original key/value coordinate basis.
    pub fn dequantize(&self, compressed_k: &[u8], out: &mut [f32]) -> Result<(), KernelError> {
        self.dequantize_rotated(compressed_k, out)?;
        // Inverse of R_1(k) = H_norm(S_1 * k) is R_1^T(y) = S_1 * H_norm(y).
        fwht_normalized_inplace(out)?;
        apply_signs_inplace(out, &self.signs_mse);
        Ok(())
    }
}

#[inline]
fn quantize_2bit(z: f32) -> u8 {
    (z > BOUNDS_2BIT[0]) as u8 + (z > BOUNDS_2BIT[1]) as u8 + (z > BOUNDS_2BIT[2]) as u8
}

#[inline]
fn quantize_3bit(z: f32) -> u8 {
    (z > BOUNDS_3BIT[0]) as u8
        + (z > BOUNDS_3BIT[1]) as u8
        + (z > BOUNDS_3BIT[2]) as u8
        + (z > BOUNDS_3BIT[3]) as u8
        + (z > BOUNDS_3BIT[4]) as u8
        + (z > BOUNDS_3BIT[5]) as u8
        + (z > BOUNDS_3BIT[6]) as u8
}

#[inline]
fn quantize_4bit(z: f32) -> u8 {
    let lo = (z > BOUNDS_4BIT[0]) as u8
        + (z > BOUNDS_4BIT[1]) as u8
        + (z > BOUNDS_4BIT[2]) as u8
        + (z > BOUNDS_4BIT[3]) as u8
        + (z > BOUNDS_4BIT[4]) as u8
        + (z > BOUNDS_4BIT[5]) as u8
        + (z > BOUNDS_4BIT[6]) as u8
        + (z > BOUNDS_4BIT[7]) as u8;
    let hi = (z > BOUNDS_4BIT[8]) as u8
        + (z > BOUNDS_4BIT[9]) as u8
        + (z > BOUNDS_4BIT[10]) as u8
        + (z > BOUNDS_4BIT[11]) as u8
        + (z > BOUNDS_4BIT[12]) as u8
        + (z > BOUNDS_4BIT[13]) as u8
        + (z > BOUNDS_4BIT[14]) as u8;
    lo + hi
}

#[inline]
fn pack_qjl_signs(projected: &[f32], dst: &mut [u8]) {
    // `+ 0.0` normalizes `-0.0 -> +0.0` so sign bit `0` matches IEEE-754 `v >= 0.0`
    // for all finite inputs without per-lane branches or stack-spilling SIMD transposes.
    for (out_byte, c) in dst.iter_mut().zip(projected.chunks_exact(8)) {
        let s = [
            (((c[0] + 0.0).to_bits() >> 31) ^ 1) as u8,
            (((c[1] + 0.0).to_bits() >> 31) ^ 1) as u8,
            (((c[2] + 0.0).to_bits() >> 31) ^ 1) as u8,
            (((c[3] + 0.0).to_bits() >> 31) ^ 1) as u8,
            (((c[4] + 0.0).to_bits() >> 31) ^ 1) as u8,
            (((c[5] + 0.0).to_bits() >> 31) ^ 1) as u8,
            (((c[6] + 0.0).to_bits() >> 31) ^ 1) as u8,
            (((c[7] + 0.0).to_bits() >> 31) ^ 1) as u8,
        ];
        *out_byte = s[0]
            | (s[1] << 1)
            | (s[2] << 2)
            | (s[3] << 3)
            | (s[4] << 4)
            | (s[5] << 5)
            | (s[6] << 6)
            | (s[7] << 7);
    }
}

#[inline]
fn dot_mse_packed(mode: TurboKvMode, q_rot: &[f32], src: &[u8]) -> f32 {
    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    match mode {
        TurboKvMode::Bits2Qjl1 => {
            for (b2, q8) in src.chunks_exact(2).zip(q_rot.chunks_exact(8)) {
                let c0 = LLOYD_MAX_2BIT_QUAD_LUT[b2[0] as usize];
                let c1 = LLOYD_MAX_2BIT_QUAD_LUT[b2[1] as usize];
                for j in 0..4 {
                    acc0[j] += q8[j] * c0[j];
                    acc1[j] += q8[j + 4] * c1[j];
                }
            }
        }
        TurboKvMode::Bits3Qjl1 => {
            for (c, q8) in src.chunks_exact(3).zip(q_rot.chunks_exact(8)) {
                let p = (c[0] as usize) | ((c[1] as usize) << 8) | ((c[2] as usize) << 16);
                let p0 = LLOYD_MAX_3BIT_PAIR_LUT[p & 0x3f];
                let p1 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 6) & 0x3f];
                let p2 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 12) & 0x3f];
                let p3 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 18) & 0x3f];
                acc0[0] += q8[0] * p0[0];
                acc0[1] += q8[1] * p0[1];
                acc0[2] += q8[2] * p1[0];
                acc0[3] += q8[3] * p1[1];
                acc1[0] += q8[4] * p2[0];
                acc1[1] += q8[5] * p2[1];
                acc1[2] += q8[6] * p3[0];
                acc1[3] += q8[7] * p3[1];
            }
        }
        TurboKvMode::Bits4Qjl1 => {
            for (b4, q8) in src.chunks_exact(4).zip(q_rot.chunks_exact(8)) {
                let p0 = LLOYD_MAX_4BIT_PAIR_LUT[b4[0] as usize];
                let p1 = LLOYD_MAX_4BIT_PAIR_LUT[b4[1] as usize];
                let p2 = LLOYD_MAX_4BIT_PAIR_LUT[b4[2] as usize];
                let p3 = LLOYD_MAX_4BIT_PAIR_LUT[b4[3] as usize];
                acc0[0] += q8[0] * p0[0];
                acc0[1] += q8[1] * p0[1];
                acc0[2] += q8[2] * p1[0];
                acc0[3] += q8[3] * p1[1];
                acc1[0] += q8[4] * p2[0];
                acc1[1] += q8[5] * p2[1];
                acc1[2] += q8[6] * p3[0];
                acc1[3] += q8[7] * p3[1];
            }
        }
    }
    let s0 = acc0[0] + acc1[0];
    let s1 = acc0[1] + acc1[1];
    let s2 = acc0[2] + acc1[2];
    let s3 = acc0[3] + acc1[3];
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn dot_mse_qjl_fused(
    mode: TurboKvMode,
    q_rot: &[f32],
    q_qjl: &[f32],
    mse_src: &[u8],
    qjl_src: &[u8],
) -> (f32, f32) {
    let mut m0 = [0.0f32; 4];
    let mut m1 = [0.0f32; 4];
    let mut j0 = [0.0f32; 4];
    let mut j1 = [0.0f32; 4];
    match mode {
        TurboKvMode::Bits2Qjl1 => {
            for (((b2, &qb), qr), qq) in mse_src
                .chunks_exact(2)
                .zip(qjl_src.iter())
                .zip(q_rot.chunks_exact(8))
                .zip(q_qjl.chunks_exact(8))
            {
                let c0 = LLOYD_MAX_2BIT_QUAD_LUT[b2[0] as usize];
                let c1 = LLOYD_MAX_2BIT_QUAD_LUT[b2[1] as usize];
                let s0 = QJL_SIGN_F32_LUT[(qb & 0x0f) as usize];
                let s1 = QJL_SIGN_F32_LUT[(qb >> 4) as usize];
                for k in 0..4 {
                    m0[k] += qr[k] * c0[k];
                    m1[k] += qr[k + 4] * c1[k];
                    j0[k] += qq[k] * s0[k];
                    j1[k] += qq[k + 4] * s1[k];
                }
            }
        }
        TurboKvMode::Bits3Qjl1 => {
            for (((c, &qb), qr), qq) in mse_src
                .chunks_exact(3)
                .zip(qjl_src.iter())
                .zip(q_rot.chunks_exact(8))
                .zip(q_qjl.chunks_exact(8))
            {
                let p = (c[0] as usize) | ((c[1] as usize) << 8) | ((c[2] as usize) << 16);
                let p0 = LLOYD_MAX_3BIT_PAIR_LUT[p & 0x3f];
                let p1 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 6) & 0x3f];
                let p2 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 12) & 0x3f];
                let p3 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 18) & 0x3f];
                let s0 = QJL_SIGN_F32_LUT[(qb & 0x0f) as usize];
                let s1 = QJL_SIGN_F32_LUT[(qb >> 4) as usize];
                let c0 = [p0[0], p0[1], p1[0], p1[1]];
                let c1 = [p2[0], p2[1], p3[0], p3[1]];
                for k in 0..4 {
                    m0[k] += qr[k] * c0[k];
                    m1[k] += qr[k + 4] * c1[k];
                    j0[k] += qq[k] * s0[k];
                    j1[k] += qq[k + 4] * s1[k];
                }
            }
        }
        TurboKvMode::Bits4Qjl1 => {
            for (((b4, &qb), qr), qq) in mse_src
                .chunks_exact(4)
                .zip(qjl_src.iter())
                .zip(q_rot.chunks_exact(8))
                .zip(q_qjl.chunks_exact(8))
            {
                let p0 = LLOYD_MAX_4BIT_PAIR_LUT[b4[0] as usize];
                let p1 = LLOYD_MAX_4BIT_PAIR_LUT[b4[1] as usize];
                let p2 = LLOYD_MAX_4BIT_PAIR_LUT[b4[2] as usize];
                let p3 = LLOYD_MAX_4BIT_PAIR_LUT[b4[3] as usize];
                let s0 = QJL_SIGN_F32_LUT[(qb & 0x0f) as usize];
                let s1 = QJL_SIGN_F32_LUT[(qb >> 4) as usize];
                let c0 = [p0[0], p0[1], p1[0], p1[1]];
                let c1 = [p2[0], p2[1], p3[0], p3[1]];
                for k in 0..4 {
                    m0[k] += qr[k] * c0[k];
                    m1[k] += qr[k + 4] * c1[k];
                    j0[k] += qq[k] * s0[k];
                    j1[k] += qq[k + 4] * s1[k];
                }
            }
        }
    }
    let mse = ((m0[0] + m1[0]) + (m0[1] + m1[1])) + ((m0[2] + m1[2]) + (m0[3] + m1[3]));
    let qjl = ((j0[0] + j1[0]) + (j0[1] + j1[1])) + ((j0[2] + j1[2]) + (j0[3] + j1[3]));
    (mse, qjl)
}

#[inline]
fn unpack_mse_scaled(mode: TurboKvMode, src: &[u8], k_scale: f32, out: &mut [f32]) {
    match mode {
        TurboKvMode::Bits2Qjl1 => {
            for (&byte, dst) in src.iter().zip(out.chunks_exact_mut(4)) {
                let c = LLOYD_MAX_2BIT_QUAD_LUT[byte as usize];
                for j in 0..4 {
                    dst[j] = k_scale * c[j];
                }
            }
        }
        TurboKvMode::Bits3Qjl1 => {
            for (c, dst) in src.chunks_exact(3).zip(out.chunks_exact_mut(8)) {
                let p = (c[0] as usize) | ((c[1] as usize) << 8) | ((c[2] as usize) << 16);
                let p0 = LLOYD_MAX_3BIT_PAIR_LUT[p & 0x3f];
                let p1 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 6) & 0x3f];
                let p2 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 12) & 0x3f];
                let p3 = LLOYD_MAX_3BIT_PAIR_LUT[(p >> 18) & 0x3f];
                dst[0] = k_scale * p0[0];
                dst[1] = k_scale * p0[1];
                dst[2] = k_scale * p1[0];
                dst[3] = k_scale * p1[1];
                dst[4] = k_scale * p2[0];
                dst[5] = k_scale * p2[1];
                dst[6] = k_scale * p3[0];
                dst[7] = k_scale * p3[1];
            }
        }
        TurboKvMode::Bits4Qjl1 => {
            for (&byte, dst) in src.iter().zip(out.chunks_exact_mut(2)) {
                let p = LLOYD_MAX_4BIT_PAIR_LUT[byte as usize];
                dst[0] = k_scale * p[0];
                dst[1] = k_scale * p[1];
            }
        }
    }
}
