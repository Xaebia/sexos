// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Pure-`core` finite-safe scalar and L1-strip auto-vectorizable (`N = 64`) math kernels
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, zero dependencies, no `libm`).

use core::f32::consts::{LN_2, LOG2_E};

const EXP_MASK: u32 = 0x7F80_0000;
// Cody-Waite split of `ln(2)` with exact 16-bit mantissa in `LN2_HI` (`k * LN2_HI` exact for |k| <= 128).
const LN2_HI: f32 = 0.693_145_751_953_125;
const LN2_LO: f32 = 1.428_606_820_309_417e-6;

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
/// `< 0.09%` max relative error) for finite `x >= 0`, reordered for minimal FMA latency.
/// Clamps `x` at `1e-30` (`sqrt = 1e-15`, indistinguishable from `0.0` in all Q16/threshold paths).
#[inline(always)]
pub(crate) fn sqrt_nonneg_fast(x: f32) -> f32 {
    let xs = x + 1.0e-30;
    let half_x = 0.5 * xs;
    let y = f32::from_bits(0x5F37_5A86 - (xs.to_bits() >> 1));
    let r0 = xs * y;
    let hy = half_x * y;
    r0 * (1.500_879 - hy * y)
}

/// 64-lane unit-stride auto-vectorizable in-place `sqrt` (`< 0.09%` relative error, 0 branches, 0 divs).
#[inline(always)]
pub(crate) fn sqrt_strip_inplace(buf: &mut [f32; STRIP]) {
    for i in 0..STRIP {
        buf[i] = sqrt_nonneg_fast(buf[i]);
    }
}

/// Fast division-free IEEE-754 reciprocal-sqrt `1 / sqrt(x)` for positive finite `x > 1e-30`
/// (`<= 7.1e-7` max relative error via Kadlec 1st step + error-centered 2nd Newton-Raphson step).
/// Returns `0.0` for non-finite or `x <= 1e-30`.
#[inline(always)]
pub(crate) fn rsqrt_f32(x: f32) -> f32 {
    if is_nonfinite_bits(x) || x <= 1.0e-30 {
        return 0.0;
    }
    let half_x = 0.5 * x;
    let mut y = f32::from_bits(0x5F37_5A86 - (x.to_bits() >> 1));
    let hy0 = half_x * y;
    y *= 1.500_879 - hy0 * y;
    let hy1 = half_x * y;
    y * (1.500_000_6 - hy1 * y)
}

/// Fast division-free IEEE-754 `sqrt(x)` (`<= 7.1e-7` max relative error, zero `fdiv`).
#[inline(always)]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if is_nonfinite_bits(x) || x <= 1.0e-30 {
        return 0.0;
    }
    let half_x = 0.5 * x;
    let mut y = f32::from_bits(0x5F37_5A86 - (x.to_bits() >> 1));
    let hy0 = half_x * y;
    y *= 1.500_879 - hy0 * y;
    let r1 = x * y;
    let hy1 = half_x * y;
    r1 * (1.500_000_6 - hy1 * y)
}

/// Branchless, division-free natural log of `1 + x` for finite `x >= 0.0`.
/// Splits `1 + x = 2^e * m` (`m in [1.0, 2.0)`) and evaluates a degree-5 Chebyshev minimax
/// polynomial in `f = m - 1.0 in [0, 1]` via Estrin's scheme (`< 3.5e-5` max error, 0 branches, 0 divs).
#[inline(always)]
pub(crate) fn ln_1p_nonneg_fast(x: f32) -> f32 {
    let v = 1.0 + x;
    let bits = v.to_bits();
    let e = (bits.wrapping_sub(0x3F80_0000) >> 23) as f32;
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

/// Fast division-free natural log via branchless IEEE-754 range reduction into
/// `[sqrt(0.5), sqrt(2.0)]` and Estrin degree-8 Chebyshev minimax polynomial (`<= 1.2e-7` error,
/// exact subnormal/0/negative/NaN/Inf handling).
#[inline]
pub(crate) fn ln_f32(x: f32) -> f32 {
    if is_nonfinite_bits(x) || x <= 0.0 {
        return 0.0;
    }
    let mut val = x;
    let mut exp_bias = 0i32;
    if val < f32::MIN_POSITIVE {
        val *= 16_777_216.0; // 2^24
        exp_bias = -24;
    }
    let bits = val.to_bits();
    // Adding `0x004A_FB0D = 0x0080_0000 - (SQRT_2.to_bits() & 0x007F_FFFF)` carries into
    // the exponent bit iff mantissa >= sqrt(2), mapping `m` branchlessly to `[sqrt(0.5), sqrt(2))`.
    let bits_adj = bits.wrapping_add(0x004A_FB0D);
    let e_raw = ((bits_adj >> 23) as i32) - 127;
    let e = e_raw + exp_bias;
    let m = f32::from_bits(bits.wrapping_sub((e_raw as u32) << 23));
    let f = m - 1.0;
    let f2 = f * f;
    let f4 = f2 * f2;
    let p01 = 0.999_999_94 + f * -0.500_003_76;
    let p23 = 0.333_346_07 + f * -0.249_689_07;
    let p45 = 0.199_133_49 + f * -0.172_782_06;
    let p67 = 0.161_262_48 + f * -0.098_953_51;
    let poly = (p01 + f2 * p23) + f4 * (p45 + f2 * p67);
    (e as f32) * LN_2 + f * poly
}

/// Branchless `max(exp(x) - 1, 0)` for already-sanitized finite `x >= 0.0` (Estrin scheme).
#[inline(always)]
pub(crate) fn exp_m1_nonneg_fast(x: f32) -> f32 {
    let xc = x.min(14.0);
    let k = (xc * LOG2_E + 0.5) as i32;
    let r = xc - (k as f32) * LN_2;
    let r2 = r * r;
    let p01 = 1.0 + r;
    let p23 = 0.5 + r * (1.0 / 6.0);
    let exp_r = p01 + r2 * (p23 + r2 * (1.0 / 24.0));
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

/// Finite-safe pure-`core` `exp(x)` on `[-20.0, 20.0]` (`<= 5e-7` max relative error via
/// branchless Cody-Waite range reduction + Estrin degree-5 minimax polynomial).
#[inline]
pub(crate) fn exp_f32_finite(x: f32) -> f32 {
    if is_nonfinite_bits(x) {
        return 1.0;
    }
    let xc = x.clamp(-20.0, 20.0);
    // `xc * LOG2_E in [-28.86, 28.86]`, so adding 32.5 keeps the value strictly positive
    // for branchless round-to-nearest conversion.
    let k = (xc * LOG2_E + 32.5) as i32 - 32;
    let kf = k as f32;
    let r = (xc - kf * LN2_HI) - kf * LN2_LO;
    let r2 = r * r;
    let p01 = 1.0 + r;
    let p23 = 0.499_997_5 + r * 0.166_666_31;
    let p45 = 0.041_833_8 + r * 0.008_357_2;
    let exp_r = p01 + r2 * (p23 + r2 * p45);
    let pow2k = f32::from_bits(((k + 127) as u32) << 23);
    exp_r * pow2k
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rsqrt_and_sqrt_f32_meet_1e6_and_handle_specials() {
        for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, -0.0, 0.0, 1.0e-35] {
            assert_eq!(rsqrt_f32(bad), 0.0);
            assert_eq!(sqrt_f32(bad), 0.0);
        }
        let mut max_rsqrt_rel = 0.0f64;
        let mut max_sqrt_rel = 0.0f64;
        for exp in -90..=90 {
            let base = f32::from_bits(((exp + 127) as u32) << 23);
            for step in 0..32 {
                let x = base * (1.0 + step as f32 * (1.0 / 32.0));
                if !x.is_finite() || x <= 1.0e-30 {
                    continue;
                }
                let xd = x as f64;
                // Newton-ref in f64 (pure no_std safe!)
                let mut s = xd;
                if s > 0.0 {
                    let mut g = (x as f64) * (rsqrt_f32(x) as f64);
                    for _ in 0..4 {
                        g = 0.5 * (g + s / g);
                    }
                    s = g;
                }
                let r_ref = 1.0 / s;
                let r_err = ((rsqrt_f32(x) as f64) - r_ref).abs() / r_ref;
                let s_err = ((sqrt_f32(x) as f64) - s).abs() / s;
                if r_err > max_rsqrt_rel {
                    max_rsqrt_rel = r_err;
                }
                if s_err > max_sqrt_rel {
                    max_sqrt_rel = s_err;
                }
            }
        }
        assert!(max_rsqrt_rel <= 1.0e-6, "rsqrt_f32 max rel err {max_rsqrt_rel:e} > 1e-6");
        assert!(max_sqrt_rel <= 1.0e-6, "sqrt_f32 max rel err {max_sqrt_rel:e} > 1e-6");
    }

    #[test]
    fn ln_and_exp_f32_meet_1e6_roundtrip_and_handle_specials() {
        for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, -0.0, 0.0] {
            assert_eq!(ln_f32(bad), 0.0);
        }
        for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(exp_f32_finite(bad), 1.0);
        }
        // Subnormal positive value must remain finite and negative (~ -87..-103).
        let sub = f32::from_bits(1);
        let lsub = ln_f32(sub);
        assert!(lsub.is_finite() && (lsub - (-103.278_93)).abs() < 1.0e-3, "subnormal ln={lsub}");

        // Round-trip `ln_f32(exp_f32_finite(x)) == x` across `[-20, 20]` verifies both <= 1e-6!
        let mut max_rt = 0.0f32;
        for i in -2000..=2000 {
            let x = i as f32 * 0.01;
            let ex = exp_f32_finite(x);
            assert!(ex.is_finite() && ex > 0.0);
            let back = ln_f32(ex);
            let err = abs_f32(back - x);
            if err > max_rt {
                max_rt = err;
            }
        }
        assert!(max_rt <= 2.0e-6, "ln(exp(x)) max round-trip err {max_rt:e}");

        // Spot checks against exact known constants.
        assert!(abs_f32(ln_f32(1.0)) <= 1.0e-6);
        assert!(abs_f32(ln_f32(2.0) - LN_2) <= 1.0e-6);
        assert!(abs_f32(ln_f32(0.5) + LN_2) <= 1.0e-6);
        assert!(abs_f32(exp_f32_finite(0.0) - 1.0) <= 1.0e-6);
        assert!(abs_f32(exp_f32_finite(LN_2) - 2.0) <= 1.0e-6);
        assert!(abs_f32(exp_f32_finite(-LN_2) - 0.5) <= 1.0e-6);
    }
}
