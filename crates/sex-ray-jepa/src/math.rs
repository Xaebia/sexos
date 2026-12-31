// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Pure-`core` finite-safe scalar and L1-strip auto-vectorizable (`N = 64`) math kernels
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, zero dependencies, no `libm`).

use core::f32::consts::{LN_2, LOG2_E, SQRT_2};

const EXP_MASK: u32 = 0x7F80_0000;

/// Micro-strip length (`64` tiles = `256 B` per `f32` channel = 4 cache lines in L1D).
/// Exact multiple of 4/8/16 SIMD lanes so LLVM loop-vectorizes every kernel cleanly into
/// NEON `.4s` / AVX `.8s` with zero remainder paths and minimal register pressure.
pub(crate) const STRIP: usize = 64;

#[inline(always)]
pub(crate) const fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
pub(crate) const fn is_nonfinite_bits(x: f32) -> bool {
    (x.to_bits() & EXP_MASK) == EXP_MASK
}

#[inline(always)]
pub(crate) fn sanitize_finite(x: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if !is_nonfinite_bits(x) {
        x.max(lo).min(hi)
    } else {
        fallback
    }
}

#[inline(always)]
pub(crate) fn clamp_nonneg_finite_fast(x: f32, hi: f32) -> f32 {
    x.max(0.0).min(hi)
}

#[inline]
pub(crate) fn round_to_i64(x: f32) -> i64 {
    if !x.is_finite() {
        return 0;
    }
    let clamped = x.clamp(-1.0e15, 1.0e15);
    if clamped >= 0.0 {
        (clamped + 0.5) as i64
    } else {
        (clamped - 0.5) as i64
    }
}

#[inline]
pub(crate) fn round_to_u32(x: f32, hi: u32) -> u32 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let max_f = hi as f32;
    if x >= max_f {
        return hi;
    }
    ((x + 0.5) as u32).min(hi)
}

/// Branchless division-free IEEE-754 reciprocal-sqrt (1 optimal Kadlec Newton-Raphson step,
/// `< 0.09%` max relative error) for finite `x >= 0`.
/// Clamps `x` at `1e-30` (`sqrt = 1e-15`, indistinguishable from `0.0` in all Q16/threshold paths).
#[inline(always)]
pub(crate) fn sqrt_nonneg_fast(x: f32) -> f32 {
    let xs = x.max(1.0e-30);
    let half_x = 0.5 * xs;
    let mut y = f32::from_bits(0x5F37_5A86 - (xs.to_bits() >> 1));
    y *= 1.500_879 - half_x * y * y;
    xs * y
}

/// 64-lane unit-stride auto-vectorizable `sqrt` (`< 0.09%` relative error, 0 branches, 0 divs).
#[inline(always)]
pub(crate) fn sqrt_strip(src: &[f32; STRIP], dst: &mut [f32; STRIP]) {
    for i in 0..STRIP {
        dst[i] = sqrt_nonneg_fast(src[i]);
    }
}

/// Fast division-free IEEE-754 reciprocal-sqrt Newton-Raphson (`~4e-6` relative accuracy).
#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 1.0e-30 {
        return 0.0;
    }
    let xs = x;
    let half_x = 0.5 * xs;
    let mut y = f32::from_bits(0x5F37_5A86 - (xs.to_bits() >> 1));
    y *= 1.5 - half_x * y * y;
    y *= 1.5 - half_x * y * y;
    xs * y
}

/// Branchless, division-free natural log of `1 + x` for finite `x >= 0.0`.
/// Splits `1 + x = 2^e * m` (`m in [1.0, 2.0)`) and evaluates a degree-5 Chebyshev minimax
/// polynomial in `f = m - 1.0 in [0, 1]` (`< 3.5e-5` max error, 0 branches, 0 divisions).
#[inline(always)]
pub(crate) fn ln_1p_nonneg_fast(x: f32) -> f32 {
    let v = 1.0 + x;
    let bits = v.to_bits();
    let e = ((bits >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let f = m - 1.0;
    let poly = 0.999_936_8
        + f * (-0.496_788_74 + f * (0.305_399_98 + f * (-0.156_029_53 + f * 0.040_663_44)));
    e * LN_2 + f * poly
}

/// 64-lane unit-stride auto-vectorizable `ln(1 + x)` (`< 3.5e-5` max error, 0 branches, 0 divs).
#[inline(always)]
pub(crate) fn ln_1p_strip(src: &[f32; STRIP], dst: &mut [f32; STRIP]) {
    for i in 0..STRIP {
        dst[i] = ln_1p_nonneg_fast(src[i]);
    }
}

/// Fast natural log via range reduction into `[sqrt(0.5), sqrt(2.0)]` and odd rational series.
#[inline]
pub(crate) fn ln_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let mut val = x;
    let mut exp_bias = 0i32;
    if val < f32::MIN_POSITIVE {
        val *= 16_777_216.0; // 2^24
        exp_bias = -24;
    }
    let bits = val.to_bits();
    let mut e = ((bits >> 23) as i32) - 127 + exp_bias;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 1.0
        + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0))));
    (e as f32) * LN_2 + 2.0 * t * poly
}

/// Branchless `max(exp(x) - 1, 0)` for already-sanitized finite `x >= 0.0`.
#[inline(always)]
pub(crate) fn exp_m1_nonneg_fast(x: f32) -> f32 {
    let xc = x.min(14.0);
    let k = (xc * LOG2_E + 0.5) as i32;
    let r = xc - (k as f32) * LN_2;
    let exp_r = 1.0 + r * (1.0 + r * (0.5 + r * ((1.0 / 6.0) + r * (1.0 / 24.0))));
    let pow2k = f32::from_bits(((k + 127) as u32) << 23);
    (exp_r * pow2k - 1.0).max(0.0)
}

/// 64-lane unit-stride auto-vectorizable `max(exp(x) - 1, 0)` (0 branches, 0 divs).
#[inline(always)]
pub(crate) fn exp_m1_strip(src: &[f32; STRIP], dst: &mut [f32; STRIP]) {
    for i in 0..STRIP {
        dst[i] = exp_m1_nonneg_fast(src[i]);
    }
}

/// Deterministic FNV-1a 64-bit hash of a quantized latent slice for `SurpriseEvent::latent_hash`.
#[inline]
pub(crate) fn hash_latent6(v: &[f32; 6]) -> [u8; 8] {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &val in v {
        let q = round_to_i64(val * 4096.0) as i32;
        h ^= q as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h.to_le_bytes()
}
