// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `#![no_std]` IEEE-754 half/bfloat16 conversions and deterministic elementary
//! math routines for SOMA reference oracles.

/// Convert IEEE-754 binary16 (FP16) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal FP16 -> normalized FP32 (branchless `clz` avoids LLVM
            // `HashRecognize::recognizeCRC` hang when `f16_to_f32` is inlined).
            let shift = mant.leading_zeros() - 21;
            let m = (mant << shift) & 0x03ff;
            let f32_exp = (113 - shift) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 0x1f {
        // Inf or NaN.
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        let f32_exp = (exp + (127 - 15)) << 23;
        sign | f32_exp | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Convert `f32` to IEEE-754 binary16 (FP16) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN.
        if mant == 0 {
            return sign | 0x7c00;
        }
        let qnan = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7c00 | qnan;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to +/- Inf.
        return sign | 0x7c00;
    }

    if unbiased < -14 {
        // Subnormal or underflow to zero.
        if unbiased < -25 {
            return sign;
        }
        let sig = mant | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        if shift >= 32 {
            return sign;
        }
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = sig & mask;
        let mut q = sig >> shift;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }

    // Normal FP16.
    let f16_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1fff;
    let mut f16_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (f16_mant & 1) != 0) {
        f16_mant += 1;
        if f16_mant == 0x0400 {
            let next_exp = f16_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7c00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((f16_exp as u16) << 10) | (f16_mant as u16)
}

/// Convert Brain Floating Point (BF16) bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert `f32` to BF16 using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff && mant != 0 {
        // Quiet NaN.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

#[inline]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline]
pub fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Round to nearest integer (half away from zero), suitable for quantization bins.
#[inline]
pub fn round_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    if x >= 0.0 {
        (x + 0.5) as i64 as f32
    } else {
        (x - 0.5) as i64 as f32
    }
}

/// Deterministic `#![no_std]` square root with full `f32` precision.
pub fn sqrt_f32(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    // Normalize subnormal positive inputs by 2^24 before the bit-hack guess,
    // then scale the converged result back by 2^-12.
    let (v, scale_out) = if x < f32::MIN_POSITIVE {
        (x * 16_777_216.0, 1.0 / 4096.0)
    } else {
        (x, 1.0)
    };
    let mut y = f32::from_bits((v.to_bits() >> 1) + 0x1fc0_0000);
    // 5 Newton-Raphson iterations converge to <= 1 ULP across all finite f32s.
    let mut i = 0;
    while i < 5 {
        y = 0.5 * (y + v / y);
        i += 1;
    }
    y * scale_out
}

/// Deterministic `#![no_std]` reciprocal square root `1 / sqrt(x)`.
#[inline]
pub fn rsqrt_f32(x: f32) -> f32 {
    1.0 / sqrt_f32(x)
}

/// Deterministic `#![no_std]` `(sin(theta), cos(theta))` with `< 1e-6` max error.
pub fn sin_cos_f32(theta: f32) -> (f32, f32) {
    if !theta.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    // Reduce to quadrant k * (pi/2) + r, with r in [-pi/4, pi/4], in f64 for accuracy.
    const FRAC_2_PI: f64 = 0.636_619_772_367_581_4;
    const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
    let x = theta as f64;
    let kf = x * FRAC_2_PI;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i64
    } else {
        (kf - 0.5) as i64
    };
    let r = x - (k as f64) * HALF_PI;
    let r2 = r * r;

    // Degree-9 Taylor for sin(r) and degree-10 for cos(r) on [-pi/4, pi/4].
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5_040.0 + r2 * (1.0 / 362_880.0)))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0 - r2 * (1.0 / 3_628_800.0)))));

    let (sin_v, cos_v) = match k.rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (sin_v as f32, cos_v as f32)
}

/// Deterministic `#![no_std]` `exp(x)` for `f32`.
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x > 88.722_839 {
        return f32::INFINITY;
    }
    if x < -103.972_08 {
        return 0.0;
    }
    const LN2: f64 = core::f64::consts::LN_2;
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    let xd = x as f64;
    let kf = xd * INV_LN2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = xd - (k as f64) * LN2;
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5_040.0)))))));
    // Scale by 2^k via IEEE-754 f64 exponent bits.
    let scale_bits = (((k as i64) + 1023) as u64) << 52;
    let scale = f64::from_bits(scale_bits);
    (poly * scale) as f32
}

/// Deterministic `#![no_std]` natural logarithm `ln(x)` for positive finite `f32`.
pub fn ln_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return if x == 0.0 { f32::NEG_INFINITY } else { f32::NAN };
    }
    if !x.is_finite() {
        return x;
    }
    let bits = (x as f64).to_bits();
    let exp = (((bits >> 52) & 0x7ff) as i64) - 1023;
    let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    // Normalize mantissa to [sqrt(0.5), sqrt(2)] for fast atanh series convergence.
    let (m, e) = if mant > core::f64::consts::SQRT_2 {
        (mant * 0.5, exp + 1)
    } else {
        (mant, exp)
    };
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let series = 2.0
        * t
        * (1.0
            + t2 * (1.0 / 3.0
                + t2 * (1.0 / 5.0
                    + t2 * (1.0 / 7.0
                        + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 * (1.0 / 13.0)))))));
    (series + (e as f64) * core::f64::consts::LN_2) as f32
}

/// Deterministic `#![no_std]` `base.powf(exp)` for `base > 0`.
#[inline]
pub fn pow_f32(base: f32, exp: f32) -> f32 {
    if exp == 0.0 {
        return 1.0;
    }
    if base <= 0.0 {
        return 0.0;
    }
    exp_f32(exp * ln_f32(base))
}
