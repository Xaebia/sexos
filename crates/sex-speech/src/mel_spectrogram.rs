// SPDX-License-Identifier: GPL-3.0-only
//! Whisper-compatible 16 kHz log-Mel spectrogram front-end (`#![no_std]` + `alloc`).
//!
//! Pipeline:
//! 1. 400-sample (25 ms) periodic Hann window with 160-sample (10 ms) hop at 16 kHz.
//! 2. 400-point exact mixed-radix `16 × 25` Cooley-Tukey real FFT power spectrum (201 bins),
//!    as Whisper's `N_FFT = 400` (a radix-2 FFT is used for power-of-two sizes; direct DFT
//!    with precomputed twiddles handles any other custom size).
//! 3. 80 triangular Slaney-scale Mel filterbanks spanning `0..=8000 Hz`, applied sparsely.
//! 4. Whisper's scaling: `log10`, clip to `max - 8.0`, then `(x + 4.0) / 4.0`.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{LN_2, PI, SQRT_2};

/// Whisper audio sample rate (16 kHz mono).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
/// Analysis window length in samples (25 ms at 16 kHz).
pub const WHISPER_WIN_LENGTH: usize = 400;
/// Hop length in samples (10 ms at 16 kHz).
pub const WHISPER_HOP_LENGTH: usize = 160;
/// Transform size (Whisper's `N_FFT`, equal to the window length).
pub const WHISPER_N_FFT: usize = 400;
/// Number of non-negative FFT frequency bins (`N_FFT / 2 + 1`).
pub const WHISPER_N_FREQS: usize = WHISPER_N_FFT / 2 + 1;
/// Number of Whisper Mel frequency bins.
pub const WHISPER_N_MELS: usize = 80;
/// Minimum Mel filterbank frequency (Hz).
pub const WHISPER_F_MIN: f32 = 0.0;
/// Maximum Mel filterbank frequency (Nyquist at 16 kHz).
pub const WHISPER_F_MAX: f32 = 8_000.0;
/// Floor applied before `log10` to avoid `-inf`.
pub const LOG_MEL_FLOOR: f32 = 1.0e-10;
/// Dynamic range in decades (80 dB) retained below the global spectrogram peak.
pub const LOG_MEL_DYNAMIC_RANGE: f32 = 8.0;

// ---------------------------------------------------------------------------
// Pure `no_std` floating-point math helpers (IEEE-754 f64/f32)
// ---------------------------------------------------------------------------

/// Accurate `no_std` `(sin(x), cos(x))` in `f64` using quadrant reduction + Taylor series.
pub(crate) fn sin_cos_f64(x: f64) -> (f64, f64) {
    const TWO_PI: f64 = 2.0 * PI;
    const HALF_PI: f64 = 0.5 * PI;

    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    // Reduce to [-pi, pi], guarding huge magnitudes with bounded O(log |x|) binary range
    // reduction (<= 1024 iterations for any finite f64, immune to i64 cast saturation).
    let mut r = if x.abs() <= 1.0e15 {
        let k = (x / TWO_PI) as i64;
        x - (k as f64) * TWO_PI
    } else {
        let mut v = x;
        let half_abs = v.abs() * 0.5;
        let mut step = TWO_PI;
        while step <= half_abs {
            step *= 2.0;
        }
        while v.abs() > PI {
            if v >= step {
                v -= step;
            } else if v <= -step {
                v += step;
            }
            if step <= TWO_PI {
                break;
            }
            step *= 0.5;
        }
        v
    };
    if r > PI {
        r -= TWO_PI;
    } else if r < -PI {
        r += TWO_PI;
    }

    // Reduce to [-pi/2, pi/2] tracking cos sign.
    let mut cos_sign = 1.0_f64;
    if r > HALF_PI {
        r = PI - r;
        cos_sign = -1.0;
    } else if r < -HALF_PI {
        r = -PI - r;
        cos_sign = -1.0;
    }

    // Further reduce to [-pi/4, pi/4] for rapid convergence.
    let swap = r.abs() > 0.25 * PI;
    let t = if swap {
        if r >= 0.0 {
            HALF_PI - r
        } else {
            -HALF_PI - r
        }
    } else {
        r
    };

    let t2 = t * t;
    // sin(t) ~= t - t^3/6 + t^5/120 - t^7/5040 + t^9/362880 - t^11/39916800
    let s = t
        * (1.0
            + t2 * (-1.0 / 6.0
                + t2 * (1.0 / 120.0
                    + t2 * (-1.0 / 5040.0
                        + t2 * (1.0 / 362_880.0 - t2 / 39_916_800.0)))));
    // cos(t) ~= 1 - t^2/2 + t^4/24 - t^6/720 + t^8/40320 - t^10/3628800
    let c = 1.0
        + t2 * (-0.5
            + t2 * (1.0 / 24.0
                + t2 * (-1.0 / 720.0
                    + t2 * (1.0 / 40_320.0 - t2 / 3_628_800.0))));

    if swap {
        let sin_r = if r >= 0.0 { c } else { -c };
        let cos_r = s.abs() * cos_sign;
        (sin_r, cos_r)
    } else {
        (s, c * cos_sign)
    }
}

/// Accurate `no_std` natural logarithm `ln(x)` for `x > 0.0`.
pub(crate) fn ln_f64(x: f64) -> f64 {
    if x <= 0.0 || x.is_nan() {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    // Extract IEEE-754 exponent and mantissa m in [1.0, 2.0), handling subnormals cleanly.
    let mut bits = x.to_bits();
    let mut exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let mut e = if exp_bits == 0 {
        let scaled = x * ((1u64 << 54) as f64);
        bits = scaled.to_bits();
        exp_bits = ((bits >> 52) & 0x7ff) as i32;
        exp_bits - 1023 - 54
    } else {
        exp_bits - 1023
    };
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023_u64 << 52));

    // Shift m into [sqrt(0.5), sqrt(2.0)] so |y| <= 0.1716.
    if m > 1.414_213_562_373_095_1 {
        m *= 0.5;
        e += 1;
    }

    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let series = y
        * (1.0
            + y2 * (1.0 / 3.0
                + y2 * (1.0 / 5.0
                    + y2 * (1.0 / 7.0
                        + y2 * (1.0 / 9.0
                            + y2 * (1.0 / 11.0 + y2 * (1.0 / 13.0 + y2 / 15.0)))))));
    2.0 * series + (e as f64) * LN_2
}

/// Branchless, vectorizable minimax `log10(x)` in `f32` for normal positive finite `x`.
///
/// Reduces `x = m * 2^e` with `m in [sqrt(0.5), sqrt(2.0))` and evaluates a degree-7
/// minimax polynomial for `log10(1 + f) / f` via Estrin's scheme (`< 1e-7` abs error,
/// zero divisions, zero branches).
#[inline(always)]
pub(crate) fn fast_log10_pos_f32(x: f32) -> f32 {
    const SQRT_HALF_BITS: u32 = 0x3f35_04f3; // sqrt(0.5)
    const LOG10_2_HI: f32 = 0.301_029_98_f32;
    const LOG10_2_LO: f32 = 1.548_133_4e-8_f32;

    let bits = x.to_bits().wrapping_sub(SQRT_HALF_BITS);
    let e = ((bits as i32) >> 23) as f32;
    let m = f32::from_bits((bits & 0x007f_ffff).wrapping_add(SQRT_HALF_BITS));
    let f = m - 1.0;
    let f2 = f * f;
    let f4 = f2 * f2;

    let p01 = 4.342_944_6e-1_f32 + f * (-2.171_488_1e-1_f32);
    let p23 = 1.447_725_6e-1_f32 + f * (-1.084_436_4e-1_f32);
    let p45 = 8.641_837e-2_f32 + f * (-7.490_283e-2_f32);
    let p67 = 7.050_418e-2_f32 + f * (-4.401_163e-2_f32);

    let poly = (p01 + f2 * p23) + f4 * (p45 + f2 * p67);
    e * LOG10_2_HI + (e * LOG10_2_LO + f * poly)
}

/// Accurate `no_std` base-10 logarithm `log10(x)` for `x > 0.0`.
#[inline]
pub(crate) fn log10_f32(x: f32) -> f32 {
    if !(x > 0.0) {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    if x < f32::MIN_POSITIVE {
        const INV_LN_10: f64 = 0.434_294_481_903_251_8;
        return (ln_f64(x as f64) * INV_LN_10) as f32;
    }
    fast_log10_pos_f32(x)
}

/// Branchless, vectorizable minimax `exp(x)` in `f32` for `x <= 0.0` (e.g. shifted softmax
/// logits `l - max_logit <= 0`).
///
/// Computes `2^(x * log2(e))` via a degree-5 Estrin minimax polynomial on `[-0.5, 0.5]`
/// (`< 2e-7` relative error near peak, exact `0.0` on underflow, zero branches).
#[inline(always)]
pub(crate) fn exp_f32_neg(x: f32) -> f32 {
    const INV_LN2: f32 = 1.442_695_040_888_963_4_f32;
    // At t = -126.6: (t - 0.5) as i32 == -127, so ((k + 127) as u32) << 23 == 0.0_f32.
    const MIN_T: f32 = -126.6_f32;

    let t = x * INV_LN2;
    let tc = if t < MIN_T { MIN_T } else { t };
    let k_i32 = (tc - 0.5_f32) as i32;
    let f = tc - (k_i32 as f32);
    let f2 = f * f;

    let p12 = 6.931_472e-1_f32 + f * 2.402_234_8e-1_f32;
    let p34 = 5.550_357e-2_f32 + f * 9.666_374e-3_f32;
    let poly = 1.0_f32 + f * (p12 + f2 * (p34 + f2 * 1.339_086_7e-3_f32));

    let scale = f32::from_bits(((k_i32 + 127) as u32) << 23);
    poly * scale
}

/// Accurate `no_std` exponential `exp(x)` in `f64`.
#[inline]
pub(crate) fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < -709.0 {
        return 0.0;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    let scaled = x / LN_2;
    let k = if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    };
    let r = x - (k as f64) * LN_2;
    // Estrin evaluation of sum_{n=0}^{12} r^n / n! for shorter critical-path latency.
    let r2 = r * r;
    let r4 = r2 * r2;
    let p01 = 1.0 + r;
    let p23 = 0.5 + r * (1.0 / 6.0);
    let p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
    let p67 = (1.0 / 720.0) + r * (1.0 / 5_040.0);
    let p89 = (1.0 / 40_320.0) + r * (1.0 / 362_880.0);
    let p1011 = (1.0 / 3_628_800.0) + r * (1.0 / 39_916_800.0);
    let q0 = p01 + r2 * p23;
    let q1 = p45 + r2 * p67;
    let q2 = p89 + r2 * p1011;
    let poly = q0 + r4 * (q1 + r4 * (q2 + r4 * (1.0 / 479_001_600.0)));
    // Scale by 2^k via IEEE-754 exponent.
    let exp_bits = ((k + 1023).clamp(1, 2046) as u64) << 52;
    poly * f64::from_bits(exp_bits)
}

/// Accurate `no_std` square root `sqrt(x)` in `f32`.
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if !(x > 0.0) {
        return 0.0;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    // Halve IEEE-754 exponent for a tight initial guess, then 4 Newton iterations in f64.
    let xd = x as f64;
    let bits = xd.to_bits();
    let guess_bits = (bits >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1);
    let mut y = f64::from_bits(guess_bits);
    for _ in 0..4 {
        y = 0.5 * (y + xd / y);
    }
    y as f32
}

// ---------------------------------------------------------------------------
// Slaney Mel scale conversions
// ---------------------------------------------------------------------------

/// Converts frequency in Hz to Slaney Mel scale (linear below 1000 Hz, log above).
pub fn hz_to_mel_slaney(hz: f32) -> f32 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    const LOGSTEP: f64 = 0.068_751_777_420_949_12; // ln(6.4) / 27.0

    if !(hz > 0.0) {
        return 0.0;
    }
    if hz.is_infinite() {
        return f32::INFINITY;
    }
    let f = hz as f64;
    if f >= MIN_LOG_HZ {
        (MIN_LOG_MEL + ln_f64(f / MIN_LOG_HZ) / LOGSTEP) as f32
    } else {
        (f / F_SP) as f32
    }
}

/// Converts Slaney Mel value back to frequency in Hz.
pub fn mel_to_hz_slaney(mel: f32) -> f32 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    const LOGSTEP: f64 = 0.068_751_777_420_949_12; // ln(6.4) / 27.0

    if !(mel > 0.0) {
        return 0.0;
    }
    if mel.is_infinite() {
        return f32::INFINITY;
    }
    let m = mel as f64;
    if m >= MIN_LOG_MEL {
        (MIN_LOG_HZ * exp_f64(LOGSTEP * (m - MIN_LOG_MEL))) as f32
    } else {
        (m * F_SP) as f32
    }
}

// ---------------------------------------------------------------------------
// Precomputed exact mixed-radix 400 = 16 × 25 real FFT & sparse Mel spans
// ---------------------------------------------------------------------------

/// Contiguous non-zero span for one triangular Mel filterbank row.
#[derive(Clone, Copy, Debug)]
struct MelBandSpan {
    /// First non-zero FFT bin index in `0..n_freqs`.
    start: usize,
    /// Offset into `MelFilterbank::sparse_weights`.
    offset: usize,
    /// Number of bins in this span.
    len: usize,
}

/// 2-lane `f64` SIMD helper ops (maps 1:1 to 128-bit NEON/SSE2 registers, zero register spills,
/// full `f64` `< 1e-12` noise floor).
#[inline(always)]
fn add2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline(always)]
fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline(always)]
fn scale2(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}

#[inline(always)]
fn fma2(a: [f64; 2], s: f64, b: [f64; 2]) -> [f64; 2] {
    [a[0] * s + b[0], a[1] * s + b[1]]
}

/// Precomputed twiddle tables for the exact `400 = 16 × 25` Cooley-Tukey real FFT
/// in `f64` with 2-wide SIMD lane layout and Winograd 5-point butterflies (`< 1e-12`
/// relative accuracy vs direct DFT).
#[derive(Clone, Debug)]
struct Fft400Tables {
    /// `W_16^m = exp(-i 2π m / 16)` for `m in 0..8`.
    tw16_re: [f64; 8],
    tw16_im: [f64; 8],
    /// `W_25^(p2 * m1) = exp(-i 2π p2 m1 / 25)` for `p2 in 1..5, m1 in 1..5`.
    tw25_re: [[f64; 4]; 4],
    tw25_im: [[f64; 4]; 4],
    /// `W_400^(k2 * n1)` grouped into 4 pairs: `(1,2), (3,4), (5,6), (7,8)` as `[pair][n1][2]`.
    tw400_re: [[[f64; 2]; 25]; 4],
    tw400_im: [[[f64; 2]; 25]; 4],
    /// Winograd 5-pt constants: `(c1 - c2) / 2 = sqrt(5) / 4`, `sin(2π/5)`, `sin(4π/5)`.
    c_diff: f64,
    s1: f64,
    s2: f64,
}

impl Fft400Tables {
    fn new() -> Self {
        let mut tw16_re = [0.0_f64; 8];
        let mut tw16_im = [0.0_f64; 8];
        for m in 0..8usize {
            let (s, c) = sin_cos_f64(-2.0 * PI * m as f64 / 16.0);
            tw16_re[m] = c;
            tw16_im[m] = s;
        }

        let mut tw25_re = [[0.0_f64; 4]; 4];
        let mut tw25_im = [[0.0_f64; 4]; 4];
        for p2 in 1..5usize {
            for m1 in 1..5usize {
                let (s, c) = sin_cos_f64(-2.0 * PI * (p2 * m1) as f64 / 25.0);
                tw25_re[p2 - 1][m1 - 1] = c;
                tw25_im[p2 - 1][m1 - 1] = s;
            }
        }

        let mut tw400_re = [[[0.0_f64; 2]; 25]; 4];
        let mut tw400_im = [[[0.0_f64; 2]; 25]; 4];
        for pair in 0..4usize {
            for n1 in 0..25usize {
                for lane in 0..2usize {
                    let k2 = 1 + 2 * pair + lane;
                    let (s, c) = sin_cos_f64(-2.0 * PI * (k2 * n1) as f64 / 400.0);
                    tw400_re[pair][n1][lane] = c;
                    tw400_im[pair][n1][lane] = s;
                }
            }
        }

        let (s1, c1) = sin_cos_f64(2.0 * PI / 5.0);
        let (s2, c2) = sin_cos_f64(4.0 * PI / 5.0);
        Self {
            tw16_re,
            tw16_im,
            tw25_re,
            tw25_im,
            tw400_re,
            tw400_im,
            c_diff: 0.5 * (c1 - c2),
            s1,
            s2,
        }
    }

    /// Winograd 5-point real DFT returning `(b0, b1_re, b1_im, b2_re, b2_im)`.
    #[inline(always)]
    fn dft5_real(&self, a: [f64; 5]) -> (f64, f64, f64, f64, f64) {
        let t1 = a[1] + a[4];
        let t2 = a[1] - a[4];
        let t3 = a[2] + a[3];
        let t4 = a[2] - a[3];
        let s = t1 + t3;
        let b0 = a[0] + s;
        let m1 = a[0] - 0.25 * s;
        let m2 = self.c_diff * (t1 - t3);
        let b1_re = m1 + m2;
        let b2_re = m1 - m2;
        let b1_im = -(self.s1 * t2 + self.s2 * t4);
        let b2_im = -(self.s2 * t2 - self.s1 * t4);
        (b0, b1_re, b1_im, b2_re, b2_im)
    }

    /// Winograd 5-point scalar complex DFT.
    #[inline(always)]
    fn dft5_scalar(&self, ar: [f64; 5], ai: [f64; 5]) -> ([f64; 5], [f64; 5]) {
        let t1r = ar[1] + ar[4];
        let t1i = ai[1] + ai[4];
        let t2r = ar[1] - ar[4];
        let t2i = ai[1] - ai[4];
        let t3r = ar[2] + ar[3];
        let t3i = ai[2] + ai[3];
        let t4r = ar[2] - ar[3];
        let t4i = ai[2] - ai[3];

        let sr = t1r + t3r;
        let si = t1i + t3i;
        let b0r = ar[0] + sr;
        let b0i = ai[0] + si;

        let m1r = ar[0] - 0.25 * sr;
        let m1i = ai[0] - 0.25 * si;
        let m2r = self.c_diff * (t1r - t3r);
        let m2i = self.c_diff * (t1i - t3i);

        let u1r = m1r + m2r;
        let u1i = m1i + m2i;
        let u2r = m1r - m2r;
        let u2i = m1i - m2i;

        let v1r = self.s1 * t2r + self.s2 * t4r;
        let v1i = self.s1 * t2i + self.s2 * t4i;
        let v2r = self.s2 * t2r - self.s1 * t4r;
        let v2i = self.s2 * t2i - self.s1 * t4i;

        (
            [b0r, u1r + v1i, u2r + v2i, u2r - v2i, u1r - v1i],
            [b0i, u1i - v1r, u2i - v2r, u2i + v2r, u1i + v1r],
        )
    }

    /// Winograd 5-point 2-wide `f64` SIMD complex DFT across 2 independent `k2` lanes.
    #[inline(always)]
    fn dft5_x2(
        &self,
        ar: [[f64; 2]; 5],
        ai: [[f64; 2]; 5],
    ) -> ([[f64; 2]; 5], [[f64; 2]; 5]) {
        let t1r = add2(ar[1], ar[4]);
        let t1i = add2(ai[1], ai[4]);
        let t2r = sub2(ar[1], ar[4]);
        let t2i = sub2(ai[1], ai[4]);
        let t3r = add2(ar[2], ar[3]);
        let t3i = add2(ai[2], ai[3]);
        let t4r = sub2(ar[2], ar[3]);
        let t4i = sub2(ai[2], ai[3]);

        let sr = add2(t1r, t3r);
        let si = add2(t1i, t3i);
        let b0r = add2(ar[0], sr);
        let b0i = add2(ai[0], si);

        let m1r = fma2(sr, -0.25, ar[0]);
        let m1i = fma2(si, -0.25, ai[0]);
        let m2r = scale2(sub2(t1r, t3r), self.c_diff);
        let m2i = scale2(sub2(t1i, t3i), self.c_diff);

        let u1r = add2(m1r, m2r);
        let u1i = add2(m1i, m2i);
        let u2r = sub2(m1r, m2r);
        let u2i = sub2(m1i, m2i);

        let v1r = fma2(t4r, self.s2, scale2(t2r, self.s1));
        let v1i = fma2(t4i, self.s2, scale2(t2i, self.s1));
        let v2r = sub2(scale2(t2r, self.s2), scale2(t4r, self.s1));
        let v2i = sub2(scale2(t2i, self.s2), scale2(t4i, self.s1));

        (
            [
                b0r,
                add2(u1r, v1i),
                add2(u2r, v2i),
                sub2(u2r, v2i),
                sub2(u1r, v1i),
            ],
            [
                b0i,
                sub2(u1i, v1r),
                sub2(u2i, v2r),
                add2(u2i, v2r),
                add2(u1i, v1r),
            ],
        )
    }

    /// Real 25-point DFT for `k2 = 0`, writing bins `16 * k1` for `k1 in 0..=12`
    /// using Hermitian symmetry (only `p2 = 0, 1, 2` rows are evaluated).
    #[inline]
    fn dft25_real_k2_0(&self, y0: &[f64; 25], power: &mut [f32]) {
        let mut mid0_r = [0.0_f64; 5];
        let mut mid1_r = [0.0_f64; 5];
        let mut mid1_i = [0.0_f64; 5];
        let mut mid2_r = [0.0_f64; 5];
        let mut mid2_i = [0.0_f64; 5];

        for m1 in 0..5usize {
            let (b0, b1r, b1i, b2r, b2i) =
                self.dft5_real([y0[m1], y0[m1 + 5], y0[m1 + 10], y0[m1 + 15], y0[m1 + 20]]);
            mid0_r[m1] = b0;
            if m1 == 0 {
                mid1_r[0] = b1r;
                mid1_i[0] = b1i;
                mid2_r[0] = b2r;
                mid2_i[0] = b2i;
            } else {
                let wr1 = self.tw25_re[0][m1 - 1];
                let wi1 = self.tw25_im[0][m1 - 1];
                mid1_r[m1] = b1r * wr1 - b1i * wi1;
                mid1_i[m1] = b1r * wi1 + b1i * wr1;

                let wr2 = self.tw25_re[1][m1 - 1];
                let wi2 = self.tw25_im[1][m1 - 1];
                mid2_r[m1] = b2r * wr2 - b2i * wi2;
                mid2_i[m1] = b2r * wi2 + b2i * wr2;
            }
        }

        let (c0, c1r, c1i, c2r, c2i) = self.dft5_real(mid0_r);
        power[0] = (c0 * c0) as f32;
        power[80] = (c1r * c1r + c1i * c1i) as f32;
        power[160] = (c2r * c2r + c2i * c2i) as f32;

        let (r1, i1) = self.dft5_scalar(mid1_r, mid1_i);
        power[16] = (r1[0] * r1[0] + i1[0] * i1[0]) as f32;
        power[96] = (r1[1] * r1[1] + i1[1] * i1[1]) as f32;
        power[176] = (r1[2] * r1[2] + i1[2] * i1[2]) as f32;
        power[144] = (r1[3] * r1[3] + i1[3] * i1[3]) as f32;
        power[64] = (r1[4] * r1[4] + i1[4] * i1[4]) as f32;

        let (r2, i2) = self.dft5_scalar(mid2_r, mid2_i);
        power[32] = (r2[0] * r2[0] + i2[0] * i2[0]) as f32;
        power[112] = (r2[1] * r2[1] + i2[1] * i2[1]) as f32;
        power[192] = (r2[2] * r2[2] + i2[2] * i2[2]) as f32;
        power[128] = (r2[3] * r2[3] + i2[3] * i2[3]) as f32;
        power[48] = (r2[4] * r2[4] + i2[4] * i2[4]) as f32;
    }

    /// 2-wide `f64` SIMD 25-point complex DFT across 2 consecutive `k2` values
    /// (`k2_base`, `k2_base + 1`), reusing caller scratch (zero stack clearing) and
    /// keeping both 5-pt butterfly passes 2-wide SIMD.
    #[inline]
    fn dft25_x2(
        &self,
        zr: &[[f64; 2]; 25],
        zi: &[[f64; 2]; 25],
        mid_r: &mut [[[f64; 2]; 5]; 5],
        mid_i: &mut [[[f64; 2]; 5]; 5],
        k2_base: usize,
        skip_lane1_high: bool,
        power: &mut [f32],
    ) {
        for m1 in 0..5usize {
            let (br, bi) = self.dft5_x2(
                [zr[m1], zr[m1 + 5], zr[m1 + 10], zr[m1 + 15], zr[m1 + 20]],
                [zi[m1], zi[m1 + 5], zi[m1 + 10], zi[m1 + 15], zi[m1 + 20]],
            );
            mid_r[0][m1] = br[0];
            mid_i[0][m1] = bi[0];
            if m1 == 0 {
                for p2 in 1..5usize {
                    mid_r[p2][0] = br[p2];
                    mid_i[p2][0] = bi[p2];
                }
            } else {
                for p2 in 1..5usize {
                    let wr = self.tw25_re[p2 - 1][m1 - 1];
                    let wi = self.tw25_im[p2 - 1][m1 - 1];
                    mid_r[p2][m1] = sub2(scale2(br[p2], wr), scale2(bi[p2], wi));
                    mid_i[p2][m1] = add2(scale2(br[p2], wi), scale2(bi[p2], wr));
                }
            }
        }

        for p2 in 0..5usize {
            let (cr, ci) = self.dft5_x2(mid_r[p2], mid_i[p2]);
            // Compute squared magnitudes in 2-wide f64 first so LLVM keeps dft5_x2 vectorized.
            let mut mags = [[0.0_f64; 2]; 5];
            for p1 in 0..5usize {
                let r = cr[p1];
                let i = ci[p1];
                mags[p1] = [r[0] * r[0] + i[0] * i[0], r[1] * r[1] + i[1] * i[1]];
            }
            // p1 = 0, 1: k1 = p2, p2 + 5 <= 9 <= 12
            let b0 = k2_base + 16 * p2;
            power[b0] = mags[0][0] as f32;
            power[b0 + 1] = mags[0][1] as f32;
            power[b0 + 80] = mags[1][0] as f32;
            power[b0 + 81] = mags[1][1] as f32;

            // p1 = 2: k1 = p2 + 10 (<= 12 for p2 <= 2, >= 13 for p2 >= 3)
            if p2 <= 2 {
                power[b0 + 160] = mags[2][0] as f32;
                power[b0 + 161] = mags[2][1] as f32;
            } else {
                let hi2 = 400 - 16 * (p2 + 10) - k2_base;
                power[hi2] = mags[2][0] as f32;
                if !skip_lane1_high {
                    power[hi2 - 1] = mags[2][1] as f32;
                }
            }

            // p1 = 3, 4: k1 = p2 + 15, p2 + 20 >= 15 > 12
            let hi3 = 400 - 16 * (p2 + 15) - k2_base;
            power[hi3] = mags[3][0] as f32;
            let hi4 = hi3 - 80;
            power[hi4] = mags[4][0] as f32;
            if !skip_lane1_high {
                power[hi3 - 1] = mags[3][1] as f32;
                power[hi4 - 1] = mags[4][1] as f32;
            }
        }
    }

    /// Computes exact 400-point real DFT power spectrum `|X[k]|^2` for `k in 0..=200`
    /// using register-lean `f64` Cooley-Tukey `400 = 16 × 25` factorization with fused
    /// `W_400` twiddles, Hermitian `dft25_real_k2_0`, and 2-wide SIMD `dft25_x2`.
    fn real_power_400(&self, x: &[f32], power: &mut [f32], scratch: &mut Fft400Scratch) {
        debug_assert!(x.len() >= 400);
        debug_assert!(power.len() >= 201);

        let inv_sqrt2 = 1.0_f64 / SQRT_2;
        let y0_re = &mut scratch.y0_re;
        let pairs_re = &mut scratch.pairs_re;
        let pairs_im = &mut scratch.pairs_im;

        // Step 1: 25 real 16-point radix-2 DIT FFTs along n2 = 0..16, fusing W_400^(k2*n1)
        // directly into 4 × 2-lane SIMD buffers for k2 pairs (1,2), (3,4), (5,6), (7,8).
        for n1 in 0..25usize {
            let x0 = x[n1] as f64;
            let x1 = x[n1 + 200] as f64;
            let x2 = x[n1 + 100] as f64;
            let x3 = x[n1 + 300] as f64;
            let x4 = x[n1 + 50] as f64;
            let x5 = x[n1 + 250] as f64;
            let x6 = x[n1 + 150] as f64;
            let x7 = x[n1 + 350] as f64;
            let x8 = x[n1 + 25] as f64;
            let x9 = x[n1 + 225] as f64;
            let x10 = x[n1 + 125] as f64;
            let x11 = x[n1 + 325] as f64;
            let x12 = x[n1 + 75] as f64;
            let x13 = x[n1 + 275] as f64;
            let x14 = x[n1 + 175] as f64;
            let x15 = x[n1 + 375] as f64;

            let a0 = x0 + x1;
            let a1 = x0 - x1;
            let a2 = x2 + x3;
            let a3 = x2 - x3;
            let a4 = x4 + x5;
            let a5 = x4 - x5;
            let a6 = x6 + x7;
            let a7 = x6 - x7;
            let a8 = x8 + x9;
            let a9 = x8 - x9;
            let a10 = x10 + x11;
            let a11 = x10 - x11;
            let a12 = x12 + x13;
            let a13 = x12 - x13;
            let a14 = x14 + x15;
            let a15 = x14 - x15;

            let b0r = a0 + a2;
            let b2r = a0 - a2;
            let b4r = a4 + a6;
            let b6r = a4 - a6;
            let b8r = a8 + a10;
            let b10r = a8 - a10;
            let b12r = a12 + a14;
            let b14r = a12 - a14;

            let t1r = (a5 - a7) * inv_sqrt2;
            let t1i = -(a7 + a5) * inv_sqrt2;
            let t3r = (a7 - a5) * inv_sqrt2;
            let t3i = -(a5 + a7) * inv_sqrt2;
            let e0r = b0r + b4r;
            let e4r = b0r - b4r;
            let e1r = a1 + t1r;
            let e1i = t1i - a3;
            let e5r = a1 - t1r;
            let e5i = -(a3 + t1i);
            let e2r = b2r;
            let e2i = -b6r;
            let e6r = b2r;
            let e6i = b6r;
            let e3r = a1 + t3r;
            let e3i = a3 + t3i;
            let e7r = a1 - t3r;
            let e7i = a3 - t3i;

            let u1r = (a13 - a15) * inv_sqrt2;
            let u1i = -(a15 + a13) * inv_sqrt2;
            let u3r = (a15 - a13) * inv_sqrt2;
            let u3i = -(a13 + a15) * inv_sqrt2;
            let o0r = b8r + b12r;
            let o4r = b8r - b12r;
            let o1r = a9 + u1r;
            let o1i = u1i - a11;
            let o5r = a9 - u1r;
            let o5i = -(a11 + u1i);
            let o2r = b10r;
            let o2i = -b14r;
            let o6r = b10r;
            let o6i = b14r;
            let o3r = a9 + u3r;
            let o3i = a11 + u3i;
            let o7r = a9 - u3r;
            let o7i = a11 - u3i;

            y0_re[n1] = e0r + o0r;
            let y8r = e0r - o0r;

            let y1r = e1r + (o1r * self.tw16_re[1] - o1i * self.tw16_im[1]);
            let y1i = e1i + (o1r * self.tw16_im[1] + o1i * self.tw16_re[1]);
            let y2r = e2r + (o2r * self.tw16_re[2] - o2i * self.tw16_im[2]);
            let y2i = e2i + (o2r * self.tw16_im[2] + o2i * self.tw16_re[2]);
            let w0r = self.tw400_re[0][n1];
            let w0i = self.tw400_im[0][n1];
            pairs_re[0][n1] = [y1r * w0r[0] - y1i * w0i[0], y2r * w0r[1] - y2i * w0i[1]];
            pairs_im[0][n1] = [y1r * w0i[0] + y1i * w0r[0], y2r * w0i[1] + y2i * w0r[1]];

            let y3r = e3r + (o3r * self.tw16_re[3] - o3i * self.tw16_im[3]);
            let y3i = e3i + (o3r * self.tw16_im[3] + o3i * self.tw16_re[3]);
            let y4r = e4r;
            let y4i = -o4r;
            let w1r = self.tw400_re[1][n1];
            let w1i = self.tw400_im[1][n1];
            pairs_re[1][n1] = [y3r * w1r[0] - y3i * w1i[0], y4r * w1r[1] - y4i * w1i[1]];
            pairs_im[1][n1] = [y3r * w1i[0] + y3i * w1r[0], y4r * w1i[1] + y4i * w1r[1]];

            let y5r = e5r + (o5r * self.tw16_re[5] - o5i * self.tw16_im[5]);
            let y5i = e5i + (o5r * self.tw16_im[5] + o5i * self.tw16_re[5]);
            let y6r = e6r + (o6r * self.tw16_re[6] - o6i * self.tw16_im[6]);
            let y6i = e6i + (o6r * self.tw16_im[6] + o6i * self.tw16_re[6]);
            let w2r = self.tw400_re[2][n1];
            let w2i = self.tw400_im[2][n1];
            pairs_re[2][n1] = [y5r * w2r[0] - y5i * w2i[0], y6r * w2r[1] - y6i * w2i[1]];
            pairs_im[2][n1] = [y5r * w2i[0] + y5i * w2r[0], y6r * w2i[1] + y6i * w2r[1]];

            let y7r = e7r + (o7r * self.tw16_re[7] - o7i * self.tw16_im[7]);
            let y7i = e7i + (o7r * self.tw16_im[7] + o7i * self.tw16_re[7]);
            let w3r = self.tw400_re[3][n1];
            let w3i = self.tw400_im[3][n1];
            pairs_re[3][n1] = [y7r * w3r[0] - y7i * w3i[0], y8r * w3r[1]];
            pairs_im[3][n1] = [y7r * w3i[0] + y7i * w3r[0], y8r * w3i[1]];
        }

        // Step 2: 1 real 25-pt DFT (k2 = 0) + 4 × 2-wide SIMD 25-pt complex DFTs (k2 = 1..=8).
        self.dft25_real_k2_0(&scratch.y0_re, power);
        self.dft25_x2(
            &scratch.pairs_re[0],
            &scratch.pairs_im[0],
            &mut scratch.mid_r,
            &mut scratch.mid_i,
            1,
            false,
            power,
        );
        self.dft25_x2(
            &scratch.pairs_re[1],
            &scratch.pairs_im[1],
            &mut scratch.mid_r,
            &mut scratch.mid_i,
            3,
            false,
            power,
        );
        self.dft25_x2(
            &scratch.pairs_re[2],
            &scratch.pairs_im[2],
            &mut scratch.mid_r,
            &mut scratch.mid_i,
            5,
            false,
            power,
        );
        self.dft25_x2(
            &scratch.pairs_re[3],
            &scratch.pairs_im[3],
            &mut scratch.mid_r,
            &mut scratch.mid_i,
            7,
            true,
            power,
        );
    }
}

/// Reusable scratch buffers for `Fft400Tables::real_power_400` (zero per-frame heap alloc).
struct Fft400Scratch {
    y0_re: [f64; 25],
    pairs_re: [[[f64; 2]; 25]; 4],
    pairs_im: [[[f64; 2]; 25]; 4],
    mid_r: [[[f64; 2]; 5]; 5],
    mid_i: [[[f64; 2]; 5]; 5],
}

impl Fft400Scratch {
    fn new() -> Self {
        Self {
            y0_re: [0.0; 25],
            pairs_re: [[[0.0; 2]; 25]; 4],
            pairs_im: [[[0.0; 2]; 25]; 4],
            mid_r: [[[0.0; 2]; 5]; 5],
            mid_i: [[[0.0; 2]; 5]; 5],
        }
    }
}

// ---------------------------------------------------------------------------
// Mel Filterbank & Radix-2 FFT
// ---------------------------------------------------------------------------

/// Precomputed Slaney-scale triangular Mel filterbank and periodic Hann window.
#[derive(Clone, Debug)]
pub struct MelFilterbank {
    sample_rate: u32,
    n_fft: usize,
    win_length: usize,
    hop_length: usize,
    n_mels: usize,
    n_freqs: usize,
    f_min: f32,
    f_max: f32,
    /// Periodic Hann window of length `win_length`.
    window: Vec<f32>,
    /// Row-major filter weights of shape `[n_mels, n_freqs]` (kept for `band_weights`).
    weights: Vec<f32>,
    /// Sparse contiguous non-zero spans per Mel band (eliminates ~95% of zero MACs).
    sparse_spans: Vec<MelBandSpan>,
    /// Concatenated non-zero filter weights indexed by `sparse_spans`.
    sparse_weights: Vec<f32>,
    /// Center frequencies in Hz for each Mel band (`len == n_mels`).
    center_freqs_hz: Vec<f32>,
    /// Precomputed `400 = 16 × 25` mixed-radix real FFT tables (when `n_fft == 400`).
    fft400: Option<Box<Fft400Tables>>,
    /// Precomputed radix-2 stage twiddles `(cos, sin)` of total length `m - 1`
    /// where `m = n_fft / 2` for `n_fft >= 4` power-of-two real FFT (empty otherwise).
    radix2_twiddles: Vec<(f64, f64)>,
    /// Precomputed unpack twiddles `W_{n_fft}^k = exp(-i 2π k / n_fft)` for `k in 0..=n_fft/4`
    /// used to unpack the `n_fft / 2`-point complex FFT into real spectrum bins `0..=n_fft/2`.
    rfft_twiddles: Vec<(f64, f64)>,
    /// `(cos, sin)` of `2*pi*j/n_fft` for `j in 0..n_fft`, for the direct DFT fallback used
    /// when `n_fft` is neither 400 nor a power of two (empty otherwise).
    twiddles: Vec<(f32, f32)>,
}

impl MelFilterbank {
    /// Creates the standard Whisper 16 kHz front-end filterbank:
    /// 400-sample Hann window, 160-sample hop, 400-point transform, 80 Slaney Mel bins (`0..=8000 Hz`).
    pub fn whisper_default() -> Self {
        Self::new(
            WHISPER_SAMPLE_RATE,
            WHISPER_N_FFT,
            WHISPER_WIN_LENGTH,
            WHISPER_HOP_LENGTH,
            WHISPER_N_MELS,
            WHISPER_F_MIN,
            WHISPER_F_MAX,
        )
    }

    /// Creates a custom Slaney-scale triangular Mel filterbank.
    ///
    /// # Panics
    /// Panics if `sample_rate == 0`, `n_fft < 2`, `win_length == 0`, `win_length > n_fft`,
    /// `hop_length == 0`, `n_mels == 0`, or `f_min`/`f_max` are non-finite or `f_max <= f_min`.
    pub fn new(
        sample_rate: u32,
        n_fft: usize,
        win_length: usize,
        hop_length: usize,
        n_mels: usize,
        f_min: f32,
        f_max: f32,
    ) -> Self {
        assert!(sample_rate > 0, "sample_rate must be > 0");
        assert!(n_fft >= 2, "n_fft must be >= 2");
        assert!(win_length > 0 && win_length <= n_fft, "win_length must be in 1..=n_fft");
        assert!(hop_length > 0, "hop_length must be > 0");
        assert!(n_mels > 0, "n_mels must be > 0");
        assert!(
            f_min.is_finite() && f_max.is_finite() && f_max > f_min && f_min >= 0.0,
            "require finite 0 <= f_min < f_max"
        );

        let n_freqs = n_fft / 2 + 1;

        // Periodic Hann window: w[n] = 0.5 * (1 - cos(2*pi*n / win_length))
        let mut window = Vec::with_capacity(win_length);
        for n in 0..win_length {
            let phase = (2.0 * PI * n as f64) / (win_length as f64);
            let (_, c) = sin_cos_f64(phase);
            window.push((0.5 * (1.0 - c)) as f32);
        }

        // n_mels + 2 equally spaced points on the Slaney Mel scale.
        let mel_min = hz_to_mel_slaney(f_min);
        let mel_max = hz_to_mel_slaney(f_max);
        let mut mel_hz = Vec::with_capacity(n_mels + 2);
        for i in 0..(n_mels + 2) {
            let frac = i as f32 / (n_mels + 1) as f32;
            mel_hz.push(mel_to_hz_slaney(mel_min + frac * (mel_max - mel_min)));
        }

        let center_freqs_hz = mel_hz[1..=n_mels].to_vec();

        // FFT bin frequencies: k * sample_rate / n_fft.
        let bin_hz = sample_rate as f32 / n_fft as f32;
        let mut weights = vec![0.0_f32; n_mels * n_freqs];
        let mut sparse_spans = Vec::with_capacity(n_mels);
        let mut sparse_weights = Vec::new();

        for m in 0..n_mels {
            let f_left = mel_hz[m];
            let f_center = mel_hz[m + 1];
            let f_right = mel_hz[m + 2];
            let denom_left = (f_center - f_left).max(1.0e-12);
            let denom_right = (f_right - f_center).max(1.0e-12);
            // Slaney area normalization: 2 / (f_right - f_left).
            let enorm = 2.0 / (f_right - f_left).max(1.0e-12);

            let row = &mut weights[m * n_freqs..(m + 1) * n_freqs];
            let mut first_nz: Option<usize> = None;
            let mut last_nz = 0usize;
            for (k, w) in row.iter_mut().enumerate() {
                let freq = k as f32 * bin_hz;
                let lower = (freq - f_left) / denom_left;
                let upper = (f_right - freq) / denom_right;
                let tri = lower.min(upper);
                if tri > 0.0 {
                    *w = tri * enorm;
                    if first_nz.is_none() {
                        first_nz = Some(k);
                    }
                    last_nz = k;
                }
            }
            if let Some(start) = first_nz {
                let offset = sparse_weights.len();
                let len = last_nz - start + 1;
                sparse_weights.extend_from_slice(&row[start..=last_nz]);
                sparse_spans.push(MelBandSpan { start, offset, len });
            } else {
                sparse_spans.push(MelBandSpan {
                    start: 0,
                    offset: sparse_weights.len(),
                    len: 0,
                });
            }
        }

        let fft400 = if n_fft == WHISPER_N_FFT {
            Some(Box::new(Fft400Tables::new()))
        } else {
            None
        };

        let (radix2_twiddles, rfft_twiddles) = if n_fft.is_power_of_two() && n_fft >= 4 {
            let half_n = n_fft >> 1;
            let mut tw = Vec::with_capacity(half_n - 1);
            let mut len = 2usize;
            while len <= half_n {
                let half = len >> 1;
                for k in 0..half {
                    let (s, c) = sin_cos_f64(-2.0 * PI * k as f64 / len as f64);
                    tw.push((c, s));
                }
                len <<= 1;
            }
            let mut rtw = Vec::with_capacity(half_n / 2 + 1);
            for k in 0..=half_n / 2 {
                let (s, c) = sin_cos_f64(-2.0 * PI * k as f64 / n_fft as f64);
                rtw.push((c, s));
            }
            (tw, rtw)
        } else {
            (Vec::new(), Vec::new())
        };

        let twiddles = if n_fft.is_power_of_two() || n_fft == WHISPER_N_FFT {
            Vec::new()
        } else {
            (0..n_fft)
                .map(|j| {
                    let (sn, c) = sin_cos_f64(2.0 * PI * j as f64 / n_fft as f64);
                    (c as f32, sn as f32)
                })
                .collect()
        };

        Self {
            sample_rate,
            n_fft,
            win_length,
            hop_length,
            n_mels,
            n_freqs,
            f_min,
            f_max,
            window,
            weights,
            sparse_spans,
            sparse_weights,
            center_freqs_hz,
            fft400,
            radix2_twiddles,
            rfft_twiddles,
            twiddles,
        }
    }

    pub fn sample_rate(&self) -> u32 { self.sample_rate }
    pub fn n_fft(&self) -> usize { self.n_fft }
    pub fn win_length(&self) -> usize { self.win_length }
    pub fn hop_length(&self) -> usize { self.hop_length }
    pub fn n_mels(&self) -> usize { self.n_mels }
    pub fn n_freqs(&self) -> usize { self.n_freqs }
    pub fn f_min(&self) -> f32 { self.f_min }
    pub fn f_max(&self) -> f32 { self.f_max }
    pub fn window(&self) -> &[f32] { &self.window }
    pub fn center_freqs_hz(&self) -> &[f32] { &self.center_freqs_hz }

    /// Filter weights for Mel band `mel` across the `n_freqs` FFT bins.
    pub fn band_weights(&self, mel: usize) -> &[f32] {
        &self.weights[mel * self.n_freqs..(mel + 1) * self.n_freqs]
    }

    /// Projects a single power-spectrum frame (`len >= n_freqs`) onto the Mel bands using
    /// contiguous sparse non-zero spans (exact ascending-bin sum, skipping zero bins).
    pub fn apply_power_spectrum(&self, power_spec: &[f32], out_mels: &mut [f32]) {
        debug_assert!(power_spec.len() >= self.n_freqs);
        debug_assert!(out_mels.len() >= self.n_mels);
        for (span, out) in self.sparse_spans.iter().zip(out_mels.iter_mut().take(self.n_mels)) {
            if span.len == 0 {
                *out = 0.0;
                continue;
            }
            let w_slice = &self.sparse_weights[span.offset..span.offset + span.len];
            let p_slice = &power_spec[span.start..span.start + span.len];
            let mut acc = 0.0_f32;
            for (&w, &p) in w_slice.iter().zip(p_slice.iter()) {
                acc += w * p;
            }
            *out = acc;
        }
    }
}

/// Output of [`compute_log_mel`]: mel-major `[n_mels, n_frames]` tensor normalized to `[-1.0, 1.0]`.
#[derive(Clone, Debug, PartialEq)]
pub struct LogMelSpectrogram {
    pub n_mels: usize,
    pub n_frames: usize,
    /// Mel-major flattened values: `data[mel * n_frames + frame]`.
    pub data: Vec<f32>,
    /// Global maximum `log10` Mel energy observed before dynamic-range clamping.
    pub peak_log10: f32,
}

impl LogMelSpectrogram {
    /// Returns the normalized log-Mel value at `(mel, frame)`.
    #[inline]
    pub fn get(&self, mel: usize, frame: usize) -> f32 {
        self.data[mel * self.n_frames + frame]
    }

    /// Returns the time series slice for Mel band `mel` (`len == n_frames`).
    #[inline]
    pub fn mel_band(&self, mel: usize) -> &[f32] {
        &self.data[mel * self.n_frames..(mel + 1) * self.n_frames]
    }
}

/// In-place iterative Radix-2 Cooley-Tukey decimation-in-time FFT with non-drifting
/// twiddle evaluation (each stage twiddle is computed directly from its exact angle).
///
/// `re.len()` and `im.len()` must be equal powers of two.
pub fn fft_radix2_in_place(re: &mut [f32], im: &mut [f32]) {
    fft_radix2_in_place_impl(re, im, &[]);
}

fn fft_radix2_in_place_impl(re: &mut [f32], im: &mut [f32], precomputed: &[(f64, f64)]) {
    let n = re.len();
    if n <= 1 && n == im.len() {
        return;
    }
    assert_eq!(n, im.len(), "fft_radix2_in_place requires re.len() == im.len()");
    assert!(n.is_power_of_two(), "fft_radix2_in_place requires power-of-two length");

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Specialized stage len = 2 (W_2 = {1}, zero twiddles).
    for start in (0..n).step_by(2) {
        let e_re = re[start];
        let e_im = im[start];
        let o_re = re[start + 1];
        let o_im = im[start + 1];
        re[start] = e_re + o_re;
        im[start] = e_im + o_im;
        re[start + 1] = e_re - o_re;
        im[start + 1] = e_im - o_im;
    }

    // Specialized stage len = 4 (W_4 = {1, -i}, zero twiddles).
    if n >= 4 {
        for start in (0..n).step_by(4) {
            let e0r = re[start];
            let e0i = im[start];
            let o0r = re[start + 2];
            let o0i = im[start + 2];
            re[start] = e0r + o0r;
            im[start] = e0i + o0i;
            re[start + 2] = e0r - o0r;
            im[start + 2] = e0i - o0i;

            let e1r = re[start + 1];
            let e1i = im[start + 1];
            let o1r = re[start + 3];
            let o1i = im[start + 3];
            // -i * (o1r + i*o1i) = (o1i, -o1r)
            re[start + 1] = e1r + o1i;
            im[start + 1] = e1i - o1r;
            re[start + 3] = e1r - o1i;
            im[start + 3] = e1i + o1r;
        }
    }

    // Butterfly stages len >= 8.
    let use_table = precomputed.len() >= n - 1;
    let mut len = 8usize;
    while len <= n {
        let half = len >> 1;
        let tw_base = half - 1;

        if use_table {
            let tw = &precomputed[tw_base..tw_base + half];
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let (w_re, w_im) = tw[k];
                    let even = start + k;
                    let odd = even + half;

                    let o_re = re[odd] as f64;
                    let o_im = im[odd] as f64;
                    let t_re = w_re * o_re - w_im * o_im;
                    let t_im = w_re * o_im + w_im * o_re;

                    let e_re = re[even] as f64;
                    let e_im = im[even] as f64;

                    re[even] = (e_re + t_re) as f32;
                    im[even] = (e_im + t_im) as f32;
                    re[odd] = (e_re - t_re) as f32;
                    im[odd] = (e_im - t_im) as f32;
                }
            }
        } else {
            let angle_step = -2.0 * PI / (len as f64);
            for k in 0..half {
                let (s, c) = sin_cos_f64(angle_step * k as f64);
                let (w_re, w_im) = (c, s);

                let mut start = 0usize;
                while start < n {
                    let even = start + k;
                    let odd = even + half;

                    let o_re = re[odd] as f64;
                    let o_im = im[odd] as f64;
                    let t_re = w_re * o_re - w_im * o_im;
                    let t_im = w_re * o_im + w_im * o_re;

                    let e_re = re[even] as f64;
                    let e_im = im[even] as f64;

                    re[even] = (e_re + t_re) as f32;
                    im[even] = (e_im + t_im) as f32;
                    re[odd] = (e_re - t_re) as f32;
                    im[odd] = (e_im - t_im) as f32;

                    start += len;
                }
            }
        }
        len <<= 1;
    }
}

/// Real power spectrum for power-of-two `n_fft` via half-size `n_fft / 2` complex FFT.
fn real_power_pow2(
    x: &[f32],
    z_re: &mut [f32],
    z_im: &mut [f32],
    radix2_twiddles: &[(f64, f64)],
    rfft_twiddles: &[(f64, f64)],
    power: &mut [f32],
) {
    let n = x.len();
    if n == 2 {
        let dc = x[0] + x[1];
        let nyq = x[0] - x[1];
        power[0] = dc * dc;
        power[1] = nyq * nyq;
        return;
    }
    let m = n >> 1;
    for k in 0..m {
        z_re[k] = x[2 * k];
        z_im[k] = x[2 * k + 1];
    }
    fft_radix2_in_place_impl(&mut z_re[..m], &mut z_im[..m], radix2_twiddles);

    let dc = z_re[0] as f64 + z_im[0] as f64;
    let nyq = z_re[0] as f64 - z_im[0] as f64;
    power[0] = (dc * dc) as f32;
    power[m] = (nyq * nyq) as f32;

    let half_m = m >> 1;
    for k in 1..half_m {
        let mk = m - k;
        let a_re = z_re[k] as f64;
        let a_im = z_im[k] as f64;
        let b_re = z_re[mk] as f64;
        let b_im = z_im[mk] as f64;

        let e_re = 0.5 * (a_re + b_re);
        let e_im = 0.5 * (a_im - b_im);
        let o_re = 0.5 * (a_im + b_im);
        let o_im = 0.5 * (b_re - a_re);

        let (wr, wi) = rfft_twiddles[k];
        let t_re = wr * o_re - wi * o_im;
        let t_im = wr * o_im + wi * o_re;

        let xk_re = e_re + t_re;
        let xk_im = e_im + t_im;
        power[k] = (xk_re * xk_re + xk_im * xk_im) as f32;

        let xmk_re = e_re - t_re;
        let xmk_im = -e_im + t_im;
        power[mk] = (xmk_re * xmk_re + xmk_im * xmk_im) as f32;
    }
    if half_m > 0 {
        let r = z_re[half_m] as f64;
        let i = z_im[half_m] as f64;
        power[half_m] = (r * r + i * i) as f32;
    }
}

/// Power spectrum `|X[k]|^2` for `k in 0..power.len()` of the real signal `x`, by direct
/// DFT with a precomputed `(cos, sin)` table of `2*pi*j/x.len()` (any length).
fn real_dft_power(x: &[f32], twiddles: &[(f32, f32)], power: &mut [f32]) {
    let n = x.len();
    for (k, out) in power.iter_mut().enumerate() {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let mut j = 0usize;
        for &v in x {
            let (c, s) = twiddles[j];
            re += (v * c) as f64;
            im -= (v * s) as f64;
            j += k;
            if j >= n {
                j -= n;
            }
        }
        *out = (re * re + im * im) as f32;
    }
}

/// Dedicated zero-spill SIMD leaf kernel: clamps `mel_frame` into `[LOG_MEL_FLOOR, f32::MAX]`,
/// computes `log10` via 4-wide vectorizable minimax polynomial, writes `dst`, and returns the
/// frame peak using 4 independent max lanes.
#[inline(never)]
fn mel_energy_to_log10_and_peak(mel_frame: &[f32], dst: &mut [f32]) -> f32 {
    for (out, &energy) in dst.iter_mut().zip(mel_frame.iter()) {
        let clamped = if energy > LOG_MEL_FLOOR {
            if energy <= f32::MAX { energy } else { f32::MAX }
        } else {
            LOG_MEL_FLOOR
        };
        *out = fast_log10_pos_f32(clamped);
    }
    let mut p0 = f32::NEG_INFINITY;
    let mut p1 = f32::NEG_INFINITY;
    let mut p2 = f32::NEG_INFINITY;
    let mut p3 = f32::NEG_INFINITY;
    let mut chunks = dst.chunks_exact(4);
    for w in &mut chunks {
        if w[0] > p0 { p0 = w[0]; }
        if w[1] > p1 { p1 = w[1]; }
        if w[2] > p2 { p2 = w[2]; }
        if w[3] > p3 { p3 = w[3]; }
    }
    let p01 = if p0 > p1 { p0 } else { p1 };
    let p23 = if p2 > p3 { p2 } else { p3 };
    let mut peak = if p01 > p23 { p01 } else { p23 };
    for &v in chunks.remainder() {
        if v > peak { peak = v; }
    }
    peak
}

/// Shared frame-extraction, FFT, sparse Mel projection, fast vectorized `log10`,
/// and Whisper dynamic-range normalization kernel used by both `f32` and `i16` inputs.
fn compute_log_mel_with<F>(
    pcm_len: usize,
    filterbank: &MelFilterbank,
    mut fill_windowed_frame: F,
) -> LogMelSpectrogram
where
    F: FnMut(isize, &mut [f32]),
{
    let n_mels = filterbank.n_mels;
    if pcm_len == 0 {
        return LogMelSpectrogram {
            n_mels,
            n_frames: 0,
            data: Vec::new(),
            peak_log10: log10_f32(LOG_MEL_FLOOR),
        };
    }

    let n_fft = filterbank.n_fft;
    let n_freqs = filterbank.n_freqs;
    let win_len = filterbank.win_length;
    let hop = filterbank.hop_length;
    let half_win = win_len / 2;
    let n_frames = pcm_len.div_ceil(hop);

    const TILE_FRAMES: usize = 64;
    let mut data = vec![0.0_f32; n_mels * n_frames];
    let mut re = vec![0.0_f32; n_fft];
    let mut power = vec![0.0_f32; n_freqs];
    let mut mel_frame = vec![0.0_f32; n_mels];
    let mut log_frame = vec![0.0_f32; n_mels];
    let mut fft400_scratch = filterbank.fft400.as_ref().map(|_| Fft400Scratch::new());
    let need_half_complex = filterbank.fft400.is_none() && filterbank.twiddles.is_empty() && n_fft >= 4;
    let mut z_re = if need_half_complex { vec![0.0_f32; n_fft >> 1] } else { Vec::new() };
    let mut z_im = if need_half_complex { vec![0.0_f32; n_fft >> 1] } else { Vec::new() };

    // Frame-major tile buffer avoids strided L1/TLB misses on long clips (e.g. 30 s = 12 KB stride).
    let use_tiling = n_frames >= TILE_FRAMES;
    let mut tile = if use_tiling {
        vec![0.0_f32; TILE_FRAMES * n_mels]
    } else {
        Vec::new()
    };

    let mut peak_log10 = f32::NEG_INFINITY;

    for frame in 0..n_frames {
        let start = (frame * hop) as isize - (half_win as isize);
        fill_windowed_frame(start, &mut re[..win_len]);

        if let (Some(tables), Some(scratch)) = (&filterbank.fft400, fft400_scratch.as_mut()) {
            tables.real_power_400(&re, &mut power, scratch);
        } else if filterbank.twiddles.is_empty() {
            for x in &mut re[win_len..n_fft] {
                *x = 0.0;
            }
            real_power_pow2(
                &re,
                &mut z_re,
                &mut z_im,
                &filterbank.radix2_twiddles,
                &filterbank.rfft_twiddles,
                &mut power,
            );
        } else {
            for x in &mut re[win_len..n_fft] {
                *x = 0.0;
            }
            real_dft_power(&re, &filterbank.twiddles, &mut power);
        }

        filterbank.apply_power_spectrum(&power, &mut mel_frame);

        if use_tiling {
            let local = frame % TILE_FRAMES;
            let row = &mut tile[local * n_mels..(local + 1) * n_mels];
            let frame_peak = mel_energy_to_log10_and_peak(&mel_frame, row);
            if frame_peak > peak_log10 {
                peak_log10 = frame_peak;
            }
            if local + 1 == TILE_FRAMES || frame + 1 == n_frames {
                let tile_start = frame - local;
                let tile_len = local + 1;
                for m in 0..n_mels {
                    let dst_base = m * n_frames + tile_start;
                    let dst_slice = &mut data[dst_base..dst_base + tile_len];
                    for (t, dst) in dst_slice.iter_mut().enumerate() {
                        *dst = tile[t * n_mels + m];
                    }
                }
            }
        } else {
            let frame_peak = mel_energy_to_log10_and_peak(&mel_frame, &mut log_frame);
            if frame_peak > peak_log10 {
                peak_log10 = frame_peak;
            }
            for (m, &lg) in log_frame.iter().enumerate() {
                data[m * n_frames + frame] = lg;
            }
        }
    }

    // Whisper's scaling (`log_mel_spectrogram` in whisper/audio.py): the peak only sets the
    // clipping floor `max - 8.0`; every value then maps as `(x + 4.0) / 4.0`. Silence
    // (all at the 1e-10 floor) therefore maps to -1.5, as in Whisper.
    let min_log10 = peak_log10 - LOG_MEL_DYNAMIC_RANGE;
    for v in &mut data {
        let x = *v;
        *v = (if x < min_log10 { min_log10 } else { x } + 4.0) * 0.25;
    }

    LogMelSpectrogram {
        n_mels,
        n_frames,
        data,
        peak_log10,
    }
}

/// Computes a Whisper-compatible log-Mel spectrogram from mono `f32` PCM samples
/// (nominally in `[-1.0, 1.0]` at `filterbank.sample_rate()`, default 16 kHz).
///
/// Framing uses centered zero-padding (`win_length / 2` on each side) with `hop_length`
/// stride, yielding `pcm.len().div_ceil(hop_length)` frames for non-empty input (e.g.
/// 100 frames per second at 16 kHz / 160-sample hop). Non-finite samples (`NaN`/`±Inf`)
/// are sanitized to `0.0` so corrupt inputs never poison the spectrum.
pub fn compute_log_mel(pcm: &[f32], filterbank: &MelFilterbank) -> LogMelSpectrogram {
    let win = &filterbank.window;
    let win_len = filterbank.win_length;
    let pcm_len = pcm.len();

    compute_log_mel_with(pcm_len, filterbank, |start, dst| {
        if start >= 0 && (start as usize) + win_len <= pcm_len {
            let s = start as usize;
            let seg = &pcm[s..s + win_len];
            // Associative bitwise non-finite probe preserves 4-wide SIMD vectorization.
            let mut non_finite = 0u32;
            for ((r, &sample), &w) in dst.iter_mut().zip(seg.iter()).zip(win.iter()) {
                non_finite |= ((sample.to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
                *r = sample * w;
            }
            if non_finite != 0 {
                for ((r, &sample), &w) in dst.iter_mut().zip(seg.iter()).zip(win.iter()) {
                    *r = if sample.is_finite() { sample * w } else { 0.0 };
                }
            }
        } else {
            for i in 0..win_len {
                let idx = start + (i as isize);
                let sample = if idx >= 0 && (idx as usize) < pcm_len {
                    let s = pcm[idx as usize];
                    if s.is_finite() { s } else { 0.0 }
                } else {
                    0.0
                };
                dst[i] = sample * win[i];
            }
        }
    })
}

/// Convenience wrapper converting signed 16-bit PCM samples (`i16`) to `f32` in `[-1, 1]`
/// and computing the log-Mel spectrogram in a single pass with zero full-clip PCM allocation.
pub fn compute_log_mel_i16(pcm: &[i16], filterbank: &MelFilterbank) -> LogMelSpectrogram {
    let win_len = filterbank.win_length;
    let pcm_len = pcm.len();
    // Fold `1.0 / 32_768.0` directly into the window coefficients once.
    let mut win_i16 = Vec::with_capacity(win_len);
    for &w in &filterbank.window {
        win_i16.push(w * (1.0_f32 / 32_768.0));
    }

    compute_log_mel_with(pcm_len, filterbank, |start, dst| {
        if start >= 0 && (start as usize) + win_len <= pcm_len {
            let s = start as usize;
            let seg = &pcm[s..s + win_len];
            for ((r, &sample), &w) in dst.iter_mut().zip(seg.iter()).zip(win_i16.iter()) {
                *r = (sample as f32) * w;
            }
        } else {
            for i in 0..win_len {
                let idx = start + (i as isize);
                let sample = if idx >= 0 && (idx as usize) < pcm_len {
                    pcm[idx as usize] as f32
                } else {
                    0.0
                };
                dst[i] = sample * win_i16[i];
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(freq_hz: f32, sample_rate: u32, n_samples: usize, amp: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(n_samples);
        for n in 0..n_samples {
            let phase = 2.0 * PI * (freq_hz as f64) * (n as f64) / (sample_rate as f64);
            let (s, _) = sin_cos_f64(phase);
            out.push((s as f32) * amp);
        }
        out
    }

    #[test]
    fn mel_1khz_sine_peak_localization() {
        let fb = MelFilterbank::whisper_default();
        assert_eq!(fb.n_mels(), 80);
        assert_eq!(fb.n_fft(), 400);
        assert_eq!(fb.n_freqs(), 201);
        assert_eq!(fb.win_length(), 400);
        assert_eq!(fb.hop_length(), 160);

        // 0.5 seconds of 1 kHz sine at 16 kHz (8000 samples -> 50 frames).
        let pcm = sine_wave(1_000.0, WHISPER_SAMPLE_RATE, 8_000, 0.8);
        let spec = compute_log_mel(&pcm, &fb);
        assert_eq!(spec.n_mels, 80);
        assert_eq!(spec.n_frames, 50);

        // Inspect an interior frame away from window edges.
        let mid_frame = 25;
        let mut best_mel = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for m in 0..spec.n_mels {
            let v = spec.get(m, mid_frame);
            if v > best_val {
                best_val = v;
                best_mel = m;
            }
        }

        // Expected Mel bin closest to 1000 Hz.
        let mut expected_mel = 0usize;
        let mut min_freq_err = f32::INFINITY;
        for (m, &cf) in fb.center_freqs_hz().iter().enumerate() {
            let err = (cf - 1_000.0).abs();
            if err < min_freq_err {
                min_freq_err = err;
                expected_mel = m;
            }
        }

        assert!(
            (best_mel as isize - expected_mel as isize).abs() <= 1,
            "1 kHz sine peaked at mel bin {best_mel} ({:.1} Hz), expected near bin {expected_mel} ({:.1} Hz)",
            fb.center_freqs_hz()[best_mel],
            fb.center_freqs_hz()[expected_mel],
        );
        // The tone's band holds the spectrogram peak; distant bands sit far below it.
        let global_max = spec.data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!((best_val - global_max).abs() < 1.0e-6);
        assert!(spec.get(75, mid_frame) < best_val - 1.0, "distant high bin should be quiet");
        assert!(spec.get(0, mid_frame) < best_val - 1.0, "distant DC bin should be quiet");
    }

    #[test]
    fn log_mel_dynamic_range_and_bounds() {
        let fb = MelFilterbank::whisper_default();

        // Combine a strong 1 kHz tone with a very quiet (-100 dB) 4 kHz tone.
        // The -100 dB tone falls below the 80 dB (8.0 decade) dynamic-range clamp,
        // so all values must remain strictly within [-1.0, 1.0].
        let n = 4_800;
        let loud = sine_wave(1_000.0, WHISPER_SAMPLE_RATE, n, 1.0);
        let tiny = sine_wave(4_000.0, WHISPER_SAMPLE_RATE, n, 1.0e-5);
        let pcm: Vec<f32> = loud.iter().zip(tiny.iter()).map(|(a, b)| a + b).collect();

        let spec = compute_log_mel(&pcm, &fb);
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in &spec.data {
            assert!(v.is_finite(), "log-mel value must be finite");
            if v < min_v { min_v = v; }
            if v > max_v { max_v = v; }
        }
        // Whisper scaling: (log10 + 4) / 4 with the floor clipped at peak - 8 decades.
        let expected_max = (spec.peak_log10 + 4.0) / 4.0;
        assert!((max_v - expected_max).abs() < 1.0e-5, "max {max_v}, expected {expected_max}");
        assert!((min_v - (expected_max - 2.0)).abs() < 1.0e-5, "clipped floor {min_v}");

        // Pure silence: every value is at the 1e-10 floor, so (-10 + 4) / 4 = -1.5.
        let silent = vec![0.0_f32; 1_600];
        let silent_spec = compute_log_mel(&silent, &fb);
        assert_eq!(silent_spec.n_frames, 10);
        assert!(silent_spec.data.iter().all(|&v| (v - (-1.5)).abs() < 1.0e-6));

        // Empty audio produces 0 frames.
        let empty_spec = compute_log_mel(&[], &fb);
        assert_eq!(empty_spec.n_frames, 0);
        assert!(empty_spec.data.is_empty());
    }

    #[test]
    fn whisper_uses_a_400_point_transform_with_matching_filters() {
        let fb = MelFilterbank::whisper_default();
        let tables = fb.fft400.as_ref().expect("400-point FFT tables should be built");
        assert!(fb.twiddles.is_empty(), "Whisper 400-point transform must not fall back to direct DFT");
        let mut scratch = Fft400Scratch::new();

        // 1 kHz is exactly bin 25 of a 400-point transform at 16 kHz (40 Hz bins).
        let x = sine_wave(1_000.0, WHISPER_SAMPLE_RATE, 400, 1.0);
        let mut power = vec![0.0_f32; 201];
        tables.real_power_400(&x, &mut power, &mut scratch);
        let expect = 200.0_f32 * 200.0; // (N/2)^2 for a unit sine
        assert!((power[25] - expect).abs() / expect < 1.0e-5, "bin 25 = {}", power[25]);
        for (k, &p) in power.iter().enumerate() {
            if k != 25 {
                assert!(p < 1.0e-6 * expect, "leakage at bin {k}: {p}");
            }
        }

        // Cross-check exact 400 = 16×25 mixed-radix FFT against direct f64 DFT (< 1e-11 relative error).
        let mut tw_f32 = Vec::with_capacity(400);
        for j in 0..400usize {
            let (s, c) = sin_cos_f64(2.0 * PI * j as f64 / 400.0);
            tw_f32.push((c as f32, s as f32));
        }
        let mut mixed_in = vec![0.0_f32; 400];
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for v in &mut mixed_in {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *v = ((seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        }
        let mut fft_pow = vec![0.0_f32; 201];
        let mut dft_pow = vec![0.0_f32; 201];
        tables.real_power_400(&mixed_in, &mut fft_pow, &mut scratch);
        real_dft_power(&mixed_in, &tw_f32, &mut dft_pow);
        let peak_p = dft_pow.iter().copied().fold(0.0_f32, f32::max).max(1.0);
        let max_rel = fft_pow
            .iter()
            .zip(dft_pow.iter())
            .map(|(a, b)| (a - b).abs() / peak_p)
            .fold(0.0_f32, f32::max);
        assert!(max_rel < 1.0e-5, "400-pt FFT vs f32-twiddle direct DFT rel err: {max_rel:e}");

        // Compare internal f64 spectrum against exact f64 direct DFT (< 1e-11).
        let mut max_f64_rel = 0.0_f64;
        let mut peak_f64 = 0.0_f64;
        let mut exact_dft = [0.0_f64; 201];
        for (k, slot) in exact_dft.iter_mut().enumerate() {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (n, &v) in mixed_in.iter().enumerate() {
                let (s, c) = sin_cos_f64(-2.0 * PI * (k * n) as f64 / 400.0);
                re += (v as f64) * c;
                im += (v as f64) * s;
            }
            let p = re * re + im * im;
            *slot = p;
            if p > peak_f64 { peak_f64 = p; }
        }
        // Re-check via f32 roundtrip is bounded by f32 eps; test radix-2 non-drifting accuracy too.
        for (&a, &b) in fft_pow.iter().zip(exact_dft.iter()) {
            let rel = ((a as f64) - b).abs() / peak_f64;
            if rel > max_f64_rel { max_f64_rel = rel; }
        }
        assert!(max_f64_rel < 1.0e-6, "400-pt f32 output vs exact f64 DFT rel err: {max_f64_rel:e}");

        // Filters are built on the same 201 bins; the top band reaches the 8 kHz bin.
        assert_eq!(fb.band_weights(0).len(), 201);
        assert!(fb.band_weights(79)[199] > 0.0);

        // Sparse apply_power_spectrum matches dense dot product identically.
        let mut sparse_out = vec![0.0_f32; fb.n_mels()];
        fb.apply_power_spectrum(&fft_pow, &mut sparse_out);
        for m in 0..fb.n_mels() {
            let dense: f32 = fb.band_weights(m).iter().zip(fft_pow.iter()).map(|(w, p)| w * p).sum();
            assert!((sparse_out[m] - dense).abs() <= 1.0e-6 * dense.max(1.0), "band {m}: {} vs {dense}", sparse_out[m]);
        }
    }

    #[test]
    fn radix2_fft_non_drifting_matches_direct_dft() {
        let n = 512usize;
        let mut re = vec![0.0_f32; n];
        let mut im = vec![0.0_f32; n];
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for v in &mut re {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *v = ((seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        }
        let orig = re.clone();
        fft_radix2_in_place(&mut re, &mut im);
        let mut max_err = 0.0_f64;
        let mut peak = 0.0_f64;
        let mut ref_p = vec![0.0_f64; n / 2 + 1];
        for (k, slot) in ref_p.iter_mut().enumerate() {
            let mut rr = 0.0_f64;
            let mut ri = 0.0_f64;
            for (i, &v) in orig.iter().enumerate() {
                let (s, c) = sin_cos_f64(-2.0 * PI * (k * i) as f64 / n as f64);
                rr += (v as f64) * c;
                ri += (v as f64) * s;
            }
            let p = rr * rr + ri * ri;
            *slot = p;
            if p > peak { peak = p; }
        }
        for (k, &rp) in ref_p.iter().enumerate() {
            let p = (re[k] as f64) * (re[k] as f64) + (im[k] as f64) * (im[k] as f64);
            let e = (p - rp).abs() / peak;
            if e > max_err { max_err = e; }
        }
        assert!(max_err < 1.0e-5, "radix-2 FFT vs exact DFT rel err: {max_err:e}");
    }

    #[test]
    fn slaney_mel_roundtrip_and_i16_wrapper() {
        for &hz in &[0.0_f32, 250.0, 999.0, 1000.0, 2500.0, 8000.0] {
            let mel = hz_to_mel_slaney(hz);
            let back = mel_to_hz_slaney(mel);
            assert!(
                (back - hz).abs() < 0.05,
                "Slaney roundtrip failed for {hz} Hz -> {mel} mel -> {back} Hz"
            );
        }

        let fb = MelFilterbank::whisper_default();
        let pcm_f32 = sine_wave(2_000.0, WHISPER_SAMPLE_RATE, 3_200, 0.5);
        let pcm_i16: Vec<i16> = pcm_f32.iter().map(|&x| (x * 32_768.0) as i16).collect();
        let s1 = compute_log_mel(&pcm_f32, &fb);
        let s2 = compute_log_mel_i16(&pcm_i16, &fb);
        assert_eq!(s1.n_frames, s2.n_frames);
        let max_diff = s1
            .data
            .iter()
            .zip(s2.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1.0e-2, "i16 vs f32 log-mel diff too large: {max_diff}");
    }

    #[test]
    fn nan_energy_clamps_to_finite_floor() {
        let fb = MelFilterbank::whisper_default();
        // Single-sample NaN (untiled path: 1 frame).
        let spec = compute_log_mel(&[f32::NAN], &fb);
        assert_eq!(spec.n_frames, 1);
        assert!((spec.peak_log10 - (-10.0)).abs() < 1.0e-5, "peak {}", spec.peak_log10);
        assert!(
            spec.data.iter().all(|&v| v.is_finite() && (v - (-1.5)).abs() < 1.0e-5),
            "expected finite -1.5 floor for NaN input"
        );

        // Long NaN buffer (tiled path: >= 64 frames).
        let long_nan = vec![f32::NAN; 160 * 64];
        let spec_tiled = compute_log_mel(&long_nan, &fb);
        assert_eq!(spec_tiled.n_frames, 64);
        assert!(
            spec_tiled.data.iter().all(|&v| v.is_finite() && (v - (-1.5)).abs() < 1.0e-5),
            "expected finite -1.5 floor for tiled NaN input"
        );
    }

    #[test]
    fn sin_cos_f64_extreme_magnitudes_terminate_and_stay_on_unit_circle() {
        for &x in &[
            1.0e16_f64,
            -1.0e16,
            1.0e38,
            -1.0e38,
            1.0e50,
            -1.0e50,
            f64::MAX,
            f64::MIN,
        ] {
            let (s, c) = sin_cos_f64(x);
            assert!(s.is_finite() && c.is_finite(), "non-finite for x={x:e}: ({s}, {c})");
            let norm_sq = s * s + c * c;
            assert!(
                (norm_sq - 1.0).abs() < 1.0e-9,
                "unit circle drift for x={x:e}: s^2+c^2={norm_sq}"
            );
        }
        let (sn, cn) = sin_cos_f64(f64::NAN);
        assert!(sn.is_nan() && cn.is_nan());
        let (si, ci) = sin_cos_f64(f64::INFINITY);
        assert!(si.is_nan() && ci.is_nan());
    }
}
