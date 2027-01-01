// SPDX-License-Identifier: GPL-3.0-only
//! On-device `#![no_std]` + `alloc` prosody predictor and Klatt-style parallel
//! 3-formant (`F1`/`F2`/`F3`) real-time 24 kHz PCM speech synthesizer.
//!
//! Designed for SexOS screen-reader accessibility and Splicy AI dubbing previews
//! with zero external runtime dependencies.

use alloc::vec::Vec;
use core::f32::consts::{FRAC_PI_2, LN_2, PI, TAU};

use crate::phoneme_g2p::{
    text_to_phonemes, PauseKind, Phoneme, PhonemeToken, STRESS_PRIMARY, STRESS_SECONDARY,
};

/// Output PCM sample rate in Hz (24 kHz).
pub const SAMPLE_RATE: u32 = 24_000;
/// Minimum supported speaking rate multiplier (`0.5×`).
pub const MIN_SPEAKING_RATE: f32 = 0.5;
/// Maximum supported speaking rate multiplier (`2.5×`).
pub const MAX_SPEAKING_RATE: f32 = 2.5;

/// Control-rate update period in samples during coarticulation transitions (~0.67 ms at 24 kHz).
const CONTROL_BLOCK: usize = 16;
/// Extended super-block size used once formant coefficients and excitation gains have converged.
const STEADY_BLOCK: usize = 256;
/// Coarticulation filter time constant in seconds (~6 ms).
const SMOOTH_TIME_S: f32 = 0.006;
/// Minimum formant/bandwidth delta (Hz) before recomputing resonator coefficients.
const COEFF_EPS_HZ: f32 = 0.05;
/// Convergence threshold (Hz) for entering the steady-state 4-step look-ahead fast path.
const STEADY_FREQ_EPS_HZ: f32 = 0.5;
/// Convergence threshold for excitation/weighting parameters to enter steady-state fast path.
const PARAM_EPS: f32 = 2e-4;
/// Subnormal flush threshold for recursive filter state.
const DENORMAL_FLOOR: f32 = 1e-20;
/// Maximum sanitized single-phoneme duration in milliseconds (prevents OOM on bogus input).
const MAX_FRAME_DURATION_MS: f32 = 60_000.0;
/// Precomputed constants for the fixed 24 kHz synthesis sample rate.
const FS_F32: f32 = SAMPLE_RATE as f32;
const FS_F64: f64 = SAMPLE_RATE as f64;
const INV_FS_F64: f64 = 1.0 / FS_F64;
const TAU_OVER_FS: f32 = TAU / FS_F32;
const NEG_PI_OVER_FS: f32 = -PI / FS_F32;

// ---------------------------------------------------------------------------
// Pure-core math helpers (no libm / std dependency)
// ---------------------------------------------------------------------------

/// `cos(x)` on `[-PI/2, PI/2]` via degree-10 Maclaurin polynomial (max error < 4.7e-7).
#[inline]
fn cos_half_pi(x: f32) -> f32 {
    let x2 = x * x;
    1.0 - x2
        * (0.5
            - x2 * (1.0 / 24.0
                - x2 * (1.0 / 720.0 - x2 * (1.0 / 40_320.0 - x2 * (1.0 / 3_628_800.0)))))
}

/// `sin(x)` on `[-PI/2, PI/2]` via degree-11 Maclaurin polynomial (max error < 5.7e-8).
#[inline]
fn sin_half_pi(x: f32) -> f32 {
    let x2 = x * x;
    x * (1.0
        - x2 * (1.0 / 6.0
            - x2 * (1.0 / 120.0
                - x2 * (1.0 / 5040.0
                    - x2 * (1.0 / 362_880.0 - x2 * (1.0 / 39_916_800.0))))))
}

/// Simultaneous `(sin(w), cos(w))` for `w` in `[0, PI]` with zero branches or range reduction.
#[inline]
fn sincos_0_to_pi(w: f32) -> (f32, f32) {
    let x = w - FRAC_PI_2;
    (cos_half_pi(x), -sin_half_pi(x))
}

#[inline]
fn exp_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { 1.0 };
    }
    let x = x.clamp(-80.0, 80.0);
    let kf = x / LN_2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = x - (k as f32) * LN_2;
    let poly = 1.0
        + r * (1.0
            + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0)))));
    let exp2_k = f32::from_bits(((k + 127) as u32) << 23);
    exp2_k * poly
}

/// Branchless Padé `[7/6]` approximation of `tanh(x)` clamped to `[-4.85, 4.85]`.
/// Max error is `< 3.4e-10` for `|x| <= 1.5` and `< 7.9e-5` over all reals, with output
/// strictly bounded to `[-1.0, 1.0]` and `0.0` on non-finite input.
#[inline(always)]
fn tanh_fast(x: f32) -> f32 {
    let safe = if x.is_finite() { x } else { 0.0 };
    let xc = safe.clamp(-4.85, 4.85);
    let x2 = xc * xc;
    let num = xc * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)));
    let den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + x2 * 28.0));
    num / den
}

#[inline]
fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn flush_denormal(v: &mut f32) {
    if !v.is_finite() || v.abs() < DENORMAL_FLOOR {
        *v = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Public voice, prosody, and engine types
// ---------------------------------------------------------------------------

/// Speaker timbre and pacing profile for [`TtsEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceProfile {
    /// Baseline fundamental frequency (F0) in Hz (clamped to `65.0..=400.0`).
    pub base_pitch_hz: f32,
    /// Speaking rate multiplier (clamped to `0.5..=2.5`, where `1.0` is normal).
    pub speaking_rate: f32,
    /// Vocal-tract formant frequency scale factor (clamped to `0.75..=1.35`).
    pub formant_scale: f32,
    /// Aspiration / breathiness noise blend (clamped to `0.0..=0.5`).
    pub breathiness: f32,
    /// Output level scale (clamped to `0.0..=1.0`).
    pub gain: f32,
}

impl Default for VoiceProfile {
    fn default() -> Self {
        Self {
            base_pitch_hz: 155.0,
            speaking_rate: 1.0,
            formant_scale: 1.0,
            breathiness: 0.04,
            gain: 0.85,
        }
    }
}

impl VoiceProfile {
    /// Deeper masculine-leaning voice preset.
    pub const fn warm_baritone() -> Self {
        Self {
            base_pitch_hz: 112.0,
            speaking_rate: 1.0,
            formant_scale: 0.92,
            breathiness: 0.03,
            gain: 0.85,
        }
    }

    /// Brighter feminine-leaning voice preset.
    pub const fn bright_soprano() -> Self {
        Self {
            base_pitch_hz: 215.0,
            speaking_rate: 1.0,
            formant_scale: 1.12,
            breathiness: 0.05,
            gain: 0.85,
        }
    }

    /// Returns a copy with all fields clamped to safe, finite synthesis ranges.
    pub fn sanitized(&self) -> Self {
        Self {
            base_pitch_hz: clamp_finite(self.base_pitch_hz, 65.0, 400.0, 155.0),
            speaking_rate: clamp_finite(
                self.speaking_rate,
                MIN_SPEAKING_RATE,
                MAX_SPEAKING_RATE,
                1.0,
            ),
            formant_scale: clamp_finite(self.formant_scale, 0.75, 1.35, 1.0),
            breathiness: clamp_finite(self.breathiness, 0.0, 0.5, 0.04),
            gain: clamp_finite(self.gain, 0.0, 1.0, 0.85),
        }
    }
}

/// Predicted duration, F0 contour, and energy for a single phoneme segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProsodyFrame {
    pub phoneme: Phoneme,
    /// Lexical stress (`0`, `1`, or `2`).
    pub stress: u8,
    /// Segment duration in milliseconds.
    pub duration_ms: f32,
    /// Fundamental frequency at segment onset (Hz).
    pub f0_start_hz: f32,
    /// Fundamental frequency at segment offset (Hz).
    pub f0_end_hz: f32,
    /// Target segment energy (`0.0..=1.0`).
    pub energy: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClauseKind {
    Declarative,
    Question,
    Exclamation,
    Continuation,
}

// ---------------------------------------------------------------------------
// Acoustic formant targets & Klatt 2-pole resonator
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct FormantTarget {
    f1: f32,
    b1: f32,
    f2: f32,
    b2: f32,
    f3: f32,
    b3: f32,
    voicing: f32,
    frication: f32,
    gain: f32,
    /// Relative weighting of F1/F2/F3 in the parallel bank.
    w1: f32,
    w2: f32,
    w3: f32,
}

impl FormantTarget {
    const fn vowel(f1: f32, f2: f32, f3: f32) -> Self {
        Self {
            f1,
            b1: 80.0,
            f2,
            b2: 110.0,
            f3,
            b3: 160.0,
            voicing: 1.0,
            frication: 0.0,
            gain: 0.90,
            w1: 1.0,
            w2: 0.55,
            w3: 0.25,
        }
    }

    const fn sonorant(f1: f32, b1: f32, f2: f32, b2: f32, f3: f32, b3: f32, gain: f32) -> Self {
        Self {
            f1,
            b1,
            f2,
            b2,
            f3,
            b3,
            voicing: 0.85,
            frication: 0.0,
            gain,
            w1: 0.9,
            w2: 0.45,
            w3: 0.20,
        }
    }

    const fn fricative(
        f1: f32,
        f2: f32,
        f3: f32,
        voicing: f32,
        frication: f32,
        gain: f32,
    ) -> Self {
        Self {
            f1,
            b1: 220.0,
            f2,
            b2: 320.0,
            f3,
            b3: 450.0,
            voicing,
            frication,
            gain,
            w1: 0.30,
            w2: 0.55,
            w3: 0.90,
        }
    }

    const fn stop(f1: f32, f2: f32, f3: f32, voicing: f32, frication: f32) -> Self {
        Self {
            f1,
            b1: 160.0,
            f2,
            b2: 240.0,
            f3,
            b3: 320.0,
            voicing,
            frication,
            gain: 0.45,
            w1: 0.55,
            w2: 0.50,
            w3: 0.40,
        }
    }

    const fn silence() -> Self {
        Self {
            f1: 500.0,
            b1: 120.0,
            f2: 1500.0,
            b2: 160.0,
            f3: 2500.0,
            b3: 200.0,
            voicing: 0.0,
            frication: 0.0,
            gain: 0.0,
            w1: 1.0,
            w2: 0.5,
            w3: 0.25,
        }
    }
}

fn formant_target_for(phoneme: Phoneme) -> FormantTarget {
    use Phoneme::*;
    match phoneme {
        // Vowels (classic Peterson-Barney / Klatt formant targets)
        AA => FormantTarget::vowel(730.0, 1090.0, 2440.0),
        AE => FormantTarget::vowel(660.0, 1720.0, 2410.0),
        AH => FormantTarget::vowel(520.0, 1190.0, 2390.0),
        AO => FormantTarget::vowel(570.0, 840.0, 2410.0),
        AW => FormantTarget::vowel(680.0, 1020.0, 2400.0),
        AY => FormantTarget::vowel(660.0, 1500.0, 2480.0),
        EH => FormantTarget::vowel(530.0, 1840.0, 2480.0),
        ER => FormantTarget::vowel(490.0, 1350.0, 1690.0),
        EY => FormantTarget::vowel(450.0, 2050.0, 2650.0),
        IH => FormantTarget::vowel(390.0, 1990.0, 2550.0),
        IY => FormantTarget::vowel(270.0, 2290.0, 3010.0),
        OW => FormantTarget::vowel(460.0, 920.0, 2380.0),
        OY => FormantTarget::vowel(500.0, 1180.0, 2450.0),
        UH => FormantTarget::vowel(440.0, 1020.0, 2240.0),
        UW => FormantTarget::vowel(300.0, 870.0, 2240.0),

        // Nasals & Liquids & Glides
        M => FormantTarget::sonorant(280.0, 100.0, 1050.0, 180.0, 2200.0, 240.0, 0.55),
        N => FormantTarget::sonorant(280.0, 100.0, 1500.0, 180.0, 2400.0, 240.0, 0.55),
        NG => FormantTarget::sonorant(280.0, 110.0, 1900.0, 200.0, 2500.0, 260.0, 0.52),
        L => FormantTarget::sonorant(360.0, 90.0, 1050.0, 140.0, 2650.0, 200.0, 0.70),
        R => FormantTarget::sonorant(420.0, 100.0, 1300.0, 140.0, 1650.0, 160.0, 0.72),
        W => FormantTarget::sonorant(310.0, 90.0, 760.0, 130.0, 2250.0, 200.0, 0.72),
        Y => FormantTarget::sonorant(280.0, 90.0, 2250.0, 130.0, 3000.0, 200.0, 0.72),

        // Fricatives
        S => FormantTarget::fricative(1200.0, 3400.0, 5600.0, 0.0, 0.75, 0.45),
        Z => FormantTarget::fricative(350.0, 3200.0, 5200.0, 0.55, 0.60, 0.50),
        SH => FormantTarget::fricative(900.0, 2400.0, 3600.0, 0.0, 0.75, 0.48),
        ZH => FormantTarget::fricative(350.0, 2300.0, 3400.0, 0.55, 0.55, 0.50),
        F => FormantTarget::fricative(800.0, 2200.0, 4400.0, 0.0, 0.50, 0.35),
        V => FormantTarget::fricative(320.0, 1400.0, 3600.0, 0.60, 0.35, 0.45),
        TH => FormantTarget::fricative(900.0, 2500.0, 4600.0, 0.0, 0.48, 0.35),
        DH => FormantTarget::fricative(320.0, 1600.0, 3800.0, 0.60, 0.32, 0.45),
        HH => FormantTarget::fricative(600.0, 1500.0, 2600.0, 0.0, 0.45, 0.35),

        // Stops & Affricates
        P => FormantTarget::stop(400.0, 1100.0, 2200.0, 0.0, 0.35),
        B => FormantTarget::stop(260.0, 1000.0, 2100.0, 0.55, 0.15),
        T => FormantTarget::stop(500.0, 1800.0, 3600.0, 0.0, 0.42),
        D => FormantTarget::stop(280.0, 1700.0, 2800.0, 0.55, 0.18),
        K => FormantTarget::stop(450.0, 1600.0, 2600.0, 0.0, 0.38),
        G => FormantTarget::stop(260.0, 1500.0, 2400.0, 0.55, 0.16),
        CH => FormantTarget::stop(600.0, 2400.0, 3700.0, 0.0, 0.55),
        JH => FormantTarget::stop(320.0, 2200.0, 3400.0, 0.50, 0.42),

        // Pauses
        Pause(_) => FormantTarget::silence(),
    }
}

fn base_duration_ms(phoneme: Phoneme) -> f32 {
    use Phoneme::*;
    match phoneme {
        Pause(PauseKind::Short) => 160.0,
        Pause(PauseKind::Period | PauseKind::Question | PauseKind::Exclamation) => 300.0,
        p if p.is_diphthong() => 135.0,
        p if p.is_vowel() => 100.0,
        S | SH | Z | ZH | F | V | TH | DH | HH => 82.0,
        CH | JH => 78.0,
        M | N | NG | L | R | W | Y => 68.0,
        P | B | T | D | K | G => 55.0,
        _ => 70.0,
    }
}

/// Precomputed Klatt 2-pole resonator coefficients: `y[n] = a * x[n] + b * y[n-1] + c * y[n-2]`.
#[derive(Clone, Copy, Debug)]
struct ResonatorCoeffs {
    a: f32,
    b: f32,
    c: f32,
}

impl ResonatorCoeffs {
    #[cfg(test)]
    #[inline]
    fn compute(freq_hz: f32, bw_hz: f32, sample_rate: f32) -> Self {
        let fs = clamp_finite(sample_rate, 1_000.0, 384_000.0, SAMPLE_RATE as f32);
        let f = clamp_finite(freq_hz, 80.0, fs * 0.45, 500.0);
        let bw = clamp_finite(bw_hz, 40.0, 2400.0, 120.0);
        let inv_fs = 1.0 / fs;
        let w = TAU * f * inv_fs;
        let r = exp_f32(-PI * bw * inv_fs);
        let (s, cs) = sincos_0_to_pi(w);
        let c = -(r * r);
        let b = 2.0 * r * cs;
        // Normalize resonator peak gain near unity so high-Q formants never clip.
        let a = (1.0 - r) * 2.0 * s.abs().max(0.05);
        Self { a, b, c }
    }

    /// Division-free specialization for the fixed 24 kHz synthesis sample rate.
    /// Reuses cached pole radius `r` when bandwidth is unchanged (skipping `exp_f32`).
    #[inline]
    fn compute_24k_cached(freq_hz: f32, bw_hz: f32, cached_bw: &mut f32, cached_r: &mut f32) -> Self {
        const MAX_F: f32 = FS_F32 * 0.45;
        let f = clamp_finite(freq_hz, 80.0, MAX_F, 500.0);
        let bw = clamp_finite(bw_hz, 40.0, 2400.0, 120.0);
        let r = if bw == *cached_bw {
            *cached_r
        } else {
            let nr = exp_f32(bw * NEG_PI_OVER_FS);
            *cached_bw = bw;
            *cached_r = nr;
            nr
        };
        let w = f * TAU_OVER_FS;
        let (s, cs) = sincos_0_to_pi(w);
        let c = -(r * r);
        let b = 2.0 * r * cs;
        let a = (1.0 - r) * 2.0 * s.abs().max(0.05);
        Self { a, b, c }
    }
}

/// Klatt 2-pole digital resonator bank state for F1/F2/F3 (padded to 4 lanes for SIMD).
#[derive(Clone, Copy, Debug, Default)]
struct ResonatorBank {
    y1: [f32; 4],
    y2: [f32; 4],
}

impl ResonatorBank {
    #[inline]
    fn sanitize(&mut self) {
        flush_denormal(&mut self.y1[0]);
        flush_denormal(&mut self.y1[1]);
        flush_denormal(&mut self.y1[2]);
        flush_denormal(&mut self.y2[0]);
        flush_denormal(&mut self.y2[1]);
        flush_denormal(&mut self.y2[2]);
    }

    #[inline]
    fn is_silent(&self) -> bool {
        self.y1[0] == 0.0
            && self.y1[1] == 0.0
            && self.y1[2] == 0.0
            && self.y2[0] == 0.0
            && self.y2[1] == 0.0
            && self.y2[2] == 0.0
    }
}

/// Single xorshift32 step (linear over GF(2)^32).
#[inline(always)]
const fn xorshift32_step(mut x: u32) -> u32 {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x
}

#[inline(always)]
const fn gf2_apply(cols: &[u32; 32], mut x: u32) -> u32 {
    let mut out = 0u32;
    while x != 0 {
        let tz = x.trailing_zeros() as usize;
        out ^= cols[tz];
        x &= x - 1;
    }
    out
}

const fn gf2_square(cols: &[u32; 32]) -> [u32; 32] {
    let mut out = [0u32; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = gf2_apply(cols, cols[i]);
        i += 1;
    }
    out
}

/// Precomputed GF(2) jump matrices `M^(2^k)` for `k = 0..20` (exact O(log N) xorshift32 skip).
const XORSHIFT32_POW2: [[u32; 32]; 21] = {
    let mut mats = [[0u32; 32]; 21];
    let mut i = 0;
    while i < 32 {
        mats[0][i] = xorshift32_step(1u32 << i);
        i += 1;
    }
    let mut k = 1;
    while k < 21 {
        mats[k] = gf2_square(&mats[k - 1]);
        k += 1;
    }
    mats
};

/// 4x256 byte lookup table for `M^8` over GF(2)^32 (4 KiB, L1-resident).
/// Enables 8-lane parallel bit-exact xorshift32 generation.
const XORSHIFT32_M8_LUT: [[u32; 256]; 4] = {
    let m8 = XORSHIFT32_POW2[3]; // 2^3 = 8 steps
    let mut t = [[0u32; 256]; 4];
    let mut byte_idx = 0;
    while byte_idx < 4 {
        let mut v = 0usize;
        while v < 256 {
            t[byte_idx][v] = gf2_apply(&m8, (v as u32) << (byte_idx * 8));
            v += 1;
        }
        byte_idx += 1;
    }
    t
};

#[inline(always)]
fn xorshift32_advance8(x: u32) -> u32 {
    XORSHIFT32_M8_LUT[0][(x & 0xFF) as usize]
        ^ XORSHIFT32_M8_LUT[1][((x >> 8) & 0xFF) as usize]
        ^ XORSHIFT32_M8_LUT[2][((x >> 16) & 0xFF) as usize]
        ^ XORSHIFT32_M8_LUT[3][(x >> 24) as usize]
}

/// Deterministic xorshift32 white noise generator in `[-1.0, 1.0]` with persistent 8-lane
/// GF(2) `M^8` parallel state (bit-identical to sequential scalar stepping, zero setup overhead).
#[derive(Clone, Copy, Debug)]
struct NoiseGen {
    /// Current scalar state (matches the last emitted sample).
    state: u32,
    /// Pre-primed next 8 states `[M^1(state), ..., M^8(state)]` for instant 8-lane stepping.
    lanes: [u32; 8],
    /// Whether `lanes` is currently synchronized with `state`.
    lanes_valid: bool,
}

impl NoiseGen {
    const fn new(seed: u32) -> Self {
        let state = if seed == 0 { 0x6D2B_79F5 } else { seed };
        let mut lanes = [0u32; 8];
        let mut s = state;
        let mut i = 0;
        while i < 8 {
            s = xorshift32_step(s);
            lanes[i] = s;
            i += 1;
        }
        Self {
            state,
            lanes,
            lanes_valid: true,
        }
    }

    #[inline(always)]
    fn ensure_lanes(&mut self) {
        if !self.lanes_valid {
            let mut s = self.state;
            for l in &mut self.lanes {
                s = xorshift32_step(s);
                *l = s;
            }
            self.lanes_valid = true;
        }
    }

    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        const SCALE: f32 = 2.0 / (u32::MAX as f32);
        let x = xorshift32_step(self.state);
        self.state = x;
        self.lanes_valid = false;
        // Map u32 to [-1.0, 1.0]
        (x as f32) * SCALE - 1.0
    }

    /// Fills `dst` with `scale * next_f32()` using persistent 8-lane GF(2) `M^8` stepping,
    /// bit-identical to calling `next_f32()` sequentially.
    #[inline]
    fn fill_scaled(&mut self, dst: &mut [f32], scale: f32) {
        const U32_SCALE: f32 = 2.0 / (u32::MAX as f32);
        let k = scale * U32_SCALE;
        let bias = -scale;
        let len = dst.len();
        if len >= 8 {
            self.ensure_lanes();
            let mut lanes = self.lanes;
            let chunks = len / 8;
            let mut last = self.state;
            for c in 0..chunks {
                let base = c * 8;
                let v0 = lanes[0];
                let v1 = lanes[1];
                let v2 = lanes[2];
                let v3 = lanes[3];
                let v4 = lanes[4];
                let v5 = lanes[5];
                let v6 = lanes[6];
                let v7 = lanes[7];
                dst[base] = (v0 as f32) * k + bias;
                dst[base + 1] = (v1 as f32) * k + bias;
                dst[base + 2] = (v2 as f32) * k + bias;
                dst[base + 3] = (v3 as f32) * k + bias;
                dst[base + 4] = (v4 as f32) * k + bias;
                dst[base + 5] = (v5 as f32) * k + bias;
                dst[base + 6] = (v6 as f32) * k + bias;
                dst[base + 7] = (v7 as f32) * k + bias;
                last = v7;
                lanes[0] = xorshift32_advance8(v0);
                lanes[1] = xorshift32_advance8(v1);
                lanes[2] = xorshift32_advance8(v2);
                lanes[3] = xorshift32_advance8(v3);
                lanes[4] = xorshift32_advance8(v4);
                lanes[5] = xorshift32_advance8(v5);
                lanes[6] = xorshift32_advance8(v6);
                lanes[7] = xorshift32_advance8(v7);
            }
            self.state = last;
            self.lanes = lanes;
            let rem_start = chunks * 8;
            if rem_start < len {
                for slot in &mut dst[rem_start..] {
                    *slot = scale * self.next_f32();
                }
            }
        } else {
            for slot in dst.iter_mut() {
                *slot = scale * self.next_f32();
            }
        }
    }

    /// Fills `dst` with raw white noise in `[-1.0, 1.0]` using persistent 8-lane GF(2) stepping.
    #[inline]
    fn fill_unit(&mut self, dst: &mut [f32]) {
        self.fill_scaled(dst, 1.0);
    }

    /// Exact O(log N) jump ahead by `n` samples, bit-identical to `n` calls to `next_f32`.
    fn skip(&mut self, mut n: usize) {
        if n == 0 {
            return;
        }
        const MAX_POW: usize = 1usize << 20;
        while n >= MAX_POW {
            self.state = gf2_apply(&XORSHIFT32_POW2[20], self.state);
            n -= MAX_POW;
        }
        let mut bit = 0usize;
        while n != 0 {
            if (n & 1) != 0 {
                self.state = gf2_apply(&XORSHIFT32_POW2[bit], self.state);
            }
            n >>= 1;
            bit += 1;
        }
        self.lanes_valid = false;
    }
}

const T_OPEN: f32 = 0.40;
const T_CLOSE: f32 = 0.56;
const OPEN_STEP: f32 = PI / T_OPEN;
const CLOSE_STEP: f32 = PI / (T_CLOSE - T_OPEN);
const CLOSE_OFFSET: f32 = T_OPEN * CLOSE_STEP + FRAC_PI_2;
const OPEN_SCALE: f32 = (PI / (2.0 * T_OPEN)) * 0.25;
const CLOSE_SCALE: f32 = -(PI / (2.0 * (T_CLOSE - T_OPEN))) * 0.25;

/// `cos(x)` on `[-PI/2, PI/2]` via degree-10 Maclaurin polynomial (`const fn` for LUT build).
#[inline(always)]
const fn cos_half_pi_const(x: f32) -> f32 {
    let x2 = x * x;
    1.0 - x2
        * (0.5
            - x2 * (1.0 / 24.0
                - x2 * (1.0 / 720.0 - x2 * (1.0 / 40_320.0 - x2 * (1.0 / 3_628_800.0)))))
}

/// Exact $C^1$-smooth zero-mean differentiated Rosenberg glottal pulse (used to build LUT).
#[inline(always)]
const fn glottal_pulse_exact(phase: f32) -> f32 {
    if phase < T_OPEN {
        OPEN_SCALE * cos_half_pi_const(phase * OPEN_STEP - FRAC_PI_2)
    } else if phase < T_CLOSE {
        CLOSE_SCALE * cos_half_pi_const(phase * CLOSE_STEP - CLOSE_OFFSET)
    } else {
        0.0
    }
}

/// 1000-bin linear-interpolated glottal pulse LUT stored as `[base, delta]` pairs.
/// Because `0.40 * 1000 = 400` and `0.56 * 1000 = 560` are exact integers, both phase cusps
/// fall on exact bin boundaries with zero cusp smearing; bins `>= 560` clamp to `[0.0, 0.0]`.
/// Table footprint: 561 * 8 B = 4.4 KiB (L1-resident), max abs error `1.18e-4`.
const GLOTTAL_LUT_BINS: usize = 1000;
const GLOTTAL_ACTIVE_BINS: usize = 560;
const GLOTTAL_LUT: [[f32; 2]; GLOTTAL_ACTIVE_BINS + 1] = {
    let mut vals = [0.0f32; GLOTTAL_ACTIVE_BINS + 2];
    let mut i = 0;
    while i <= GLOTTAL_ACTIVE_BINS {
        let ph = (i as f32) / (GLOTTAL_LUT_BINS as f32);
        vals[i] = glottal_pulse_exact(ph);
        i += 1;
    }
    vals[GLOTTAL_ACTIVE_BINS] = 0.0;
    vals[GLOTTAL_ACTIVE_BINS + 1] = 0.0;
    let mut lut = [[0.0f32; 2]; GLOTTAL_ACTIVE_BINS + 1];
    let mut j = 0;
    while j <= GLOTTAL_ACTIVE_BINS {
        lut[j] = [vals[j], vals[j + 1] - vals[j]];
        j += 1;
    }
    lut
};

/// 2^64 as `f64` for converting normalized `[0, 1)` phase increments to 0.64 fixed-point.
const POW2_64: f64 = 18_446_744_073_709_551_616.0;
/// Closed-glottis threshold (`ceil(0.56 * 2^32) << 32`) in 0.64 fixed-point.
const T_CLOSE_U64: u64 = 2_405_181_686u64 << 32;

/// Branchless linear-interpolated glottal pulse lookup from 0.64 fixed-point phase.
#[inline(always)]
fn glottal_from_u64(phase: u64) -> f32 {
    const INV_24BIT: f32 = 1.0 / 16_777_216.0;
    let prod = (phase >> 32).wrapping_mul(GLOTTAL_LUT_BINS as u64);
    let idx = ((prod >> 32) as usize).min(GLOTTAL_ACTIVE_BINS);
    let frac = ((prod as u32) >> 8) as f32 * INV_24BIT;
    let entry = GLOTTAL_LUT[idx];
    entry[0] + frac * entry[1]
}

#[inline]
fn frame_sample_count(duration_ms: f32, sample_rate: f32) -> usize {
    let dur = clamp_finite(duration_ms, 0.0, MAX_FRAME_DURATION_MS, 0.0);
    let n = ((dur * sample_rate / 1000.0) + 0.5) as usize;
    n.max(1)
}

/// Converts a signed normalized phase delta/step in `[-0.5, 0.5]` into wrapping `u64` 0.64 fixed-point.
#[inline]
fn delta_f64_to_u64(delta: f64) -> u64 {
    if delta >= 0.0 {
        (delta * POW2_64) as u64
    } else {
        (((-delta) * POW2_64) as u64).wrapping_neg()
    }
}

/// Exact O(1) advancement of 0.64 fixed-point glottal phase over `n` samples with linear ramp.
#[inline]
fn advance_phase_u64_n(gp: u64, dphase: u64, dphase_step: u64, n: usize) -> u64 {
    let nu = n as u64;
    let tri = (nu as u128 * (nu.saturating_sub(1)) as u128) >> 1;
    let step_contrib = (tri.wrapping_mul(dphase_step as i64 as i128 as u128)) as u64;
    gp.wrapping_add(nu.wrapping_mul(dphase))
        .wrapping_add(step_contrib)
}

/// Caller-owned stack scratch buffers allocated once per `synthesize_prosody` call,
/// eliminating per-block stack zeroing in the hot DSP kernels.
struct SynthScratch {
    exc: [f32; STEADY_BLOCK],
    f2_0: [f32; STEADY_BLOCK / 4],
    f3_0: [f32; STEADY_BLOCK / 4],
    f2_1: [f32; STEADY_BLOCK / 4],
    f3_1: [f32; STEADY_BLOCK / 4],
    f2_2: [f32; STEADY_BLOCK / 4],
    f3_2: [f32; STEADY_BLOCK / 4],
    r0_fir: [f32; STEADY_BLOCK / 4],
    r1_fir: [f32; STEADY_BLOCK / 4],
}

impl SynthScratch {
    #[inline]
    fn new() -> Self {
        Self {
            exc: [0.0; STEADY_BLOCK],
            f2_0: [0.0; STEADY_BLOCK / 4],
            f3_0: [0.0; STEADY_BLOCK / 4],
            f2_1: [0.0; STEADY_BLOCK / 4],
            f3_1: [0.0; STEADY_BLOCK / 4],
            f2_2: [0.0; STEADY_BLOCK / 4],
            f3_2: [0.0; STEADY_BLOCK / 4],
            r0_fir: [0.0; STEADY_BLOCK / 4],
            r1_fir: [0.0; STEADY_BLOCK / 4],
        }
    }
}

/// Stage 1: generates excitation block (`len <= STEADY_BLOCK`) using 0.64 fixed-point phase,
/// 561-entry L1-resident `GLOTTAL_LUT`, and fused 8-lane GF(2) `M^8` noise.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_excitation(
    exc: &mut [f32],
    noise: &mut NoiseGen,
    glottal_phase: &mut u64,
    mut v: f32,
    mut fr: f32,
    dv: f32,
    dfr: f32,
    mut dphase: u64,
    dphase_step: u64,
    breath_scale: f32,
) {
    const U32_SCALE: f32 = 2.0 / (u32::MAX as f32);
    let len = exc.len();

    // Fast path 1: purely unvoiced block (v == 0 and dv == 0) -> zero glottal math.
    if v == 0.0 && dv == 0.0 {
        *glottal_phase = advance_phase_u64_n(*glottal_phase, dphase, dphase_step, len);
        if dfr == 0.0 {
            if fr == 0.0 {
                noise.skip(len);
                exc.fill(0.0);
            } else {
                noise.fill_scaled(exc, fr * 0.22);
            }
        } else {
            noise.fill_unit(exc);
            for dst in exc.iter_mut() {
                fr += dfr;
                *dst *= fr * 0.22;
            }
        }
        return;
    }

    // Fast path 2: constant-gain voiced block -> single-pass fused 8-lane noise + LUT glottal.
    let mut gp = *glottal_phase;
    if dv == 0.0 && dfr == 0.0 {
        // Check if entire block remains strictly inside closed-glottis window [0.56, 1.0).
        let dp_last = dphase.wrapping_add(((len.saturating_sub(1)) as u64).wrapping_mul(dphase_step));
        let non_neg_steps = (dphase as i64) >= 0 && (dp_last as i64) >= 0;
        let max_dp = dphase.max(dp_last);
        if non_neg_steps {
            let first_u128 = (gp as u128) + (dphase as u128);
            let upper_u128 = (gp as u128) + (len as u128) * (max_dp as u128);
            if first_u128 >= (T_CLOSE_U64 as u128) && upper_u128 < (1u128 << 64) {
                *glottal_phase = advance_phase_u64_n(gp, dphase, dphase_step, len);
                let noise_gain = v * breath_scale + fr * 0.22;
                if noise_gain == 0.0 {
                    noise.skip(len);
                    exc.fill(0.0);
                } else {
                    noise.fill_scaled(exc, noise_gain);
                }
                return;
            }
        }
        // Only allow per-chunk closed-glottis skipping when 7 phase steps cannot wrap a full 2^64 cycle.
        let can_chunk_skip = non_neg_steps && max_dp < (u64::MAX / 7);

        let noise_gain = v * breath_scale + fr * 0.22;
        if noise_gain == 0.0 {
            noise.skip(len);
            let quads = len / 4;
            for q in 0..quads {
                let base = q * 4;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p0 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p1 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p2 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p3 = gp;
                exc[base] = v * glottal_from_u64(p0);
                exc[base + 1] = v * glottal_from_u64(p1);
                exc[base + 2] = v * glottal_from_u64(p2);
                exc[base + 3] = v * glottal_from_u64(p3);
            }
            for dst in &mut exc[(quads * 4)..len] {
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                *dst = v * glottal_from_u64(gp);
            }
            *glottal_phase = gp;
            return;
        }

        let nk = noise_gain * U32_SCALE;
        let nbias = -noise_gain;
        let chunks = len / 8;
        if chunks > 0 {
            noise.ensure_lanes();
            let mut lanes = noise.lanes;
            let mut last = noise.state;
            for c in 0..chunks {
                let base = c * 8;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p0 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p1 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p2 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p3 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p4 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p5 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p6 = gp;
                gp = gp.wrapping_add(dphase);
                dphase = dphase.wrapping_add(dphase_step);
                let p7 = gp;

                let v0 = lanes[0];
                let v1 = lanes[1];
                let v2 = lanes[2];
                let v3 = lanes[3];
                let v4 = lanes[4];
                let v5 = lanes[5];
                let v6 = lanes[6];
                let v7 = lanes[7];

                // Per-chunk closed-glottis fast path (~40% of voiced chunks stay in [0.56, 1.0)).
                // Guarded by `can_chunk_skip` so high F0 (>= ~3429 Hz) cannot wrap full cycle and satisfy p7 >= p0.
                if can_chunk_skip && p0 >= T_CLOSE_U64 && p7 >= p0 {
                    exc[base] = (v0 as f32) * nk + nbias;
                    exc[base + 1] = (v1 as f32) * nk + nbias;
                    exc[base + 2] = (v2 as f32) * nk + nbias;
                    exc[base + 3] = (v3 as f32) * nk + nbias;
                    exc[base + 4] = (v4 as f32) * nk + nbias;
                    exc[base + 5] = (v5 as f32) * nk + nbias;
                    exc[base + 6] = (v6 as f32) * nk + nbias;
                    exc[base + 7] = (v7 as f32) * nk + nbias;
                } else {
                    exc[base] = v * glottal_from_u64(p0) + ((v0 as f32) * nk + nbias);
                    exc[base + 1] = v * glottal_from_u64(p1) + ((v1 as f32) * nk + nbias);
                    exc[base + 2] = v * glottal_from_u64(p2) + ((v2 as f32) * nk + nbias);
                    exc[base + 3] = v * glottal_from_u64(p3) + ((v3 as f32) * nk + nbias);
                    exc[base + 4] = v * glottal_from_u64(p4) + ((v4 as f32) * nk + nbias);
                    exc[base + 5] = v * glottal_from_u64(p5) + ((v5 as f32) * nk + nbias);
                    exc[base + 6] = v * glottal_from_u64(p6) + ((v6 as f32) * nk + nbias);
                    exc[base + 7] = v * glottal_from_u64(p7) + ((v7 as f32) * nk + nbias);
                }

                last = v7;
                lanes[0] = xorshift32_advance8(v0);
                lanes[1] = xorshift32_advance8(v1);
                lanes[2] = xorshift32_advance8(v2);
                lanes[3] = xorshift32_advance8(v3);
                lanes[4] = xorshift32_advance8(v4);
                lanes[5] = xorshift32_advance8(v5);
                lanes[6] = xorshift32_advance8(v6);
                lanes[7] = xorshift32_advance8(v7);
            }
            noise.state = last;
            noise.lanes = lanes;
        }
        for dst in &mut exc[(chunks * 8)..len] {
            gp = gp.wrapping_add(dphase);
            dphase = dphase.wrapping_add(dphase_step);
            *dst = v * glottal_from_u64(gp) + noise_gain * noise.next_f32();
        }
        *glottal_phase = gp;
        return;
    }

    // Ramping voiced block (coarticulation): generate unit noise then mix with LUT glottal.
    noise.fill_unit(exc);
    for dst in exc.iter_mut() {
        v += dv;
        fr += dfr;
        gp = gp.wrapping_add(dphase);
        dphase = dphase.wrapping_add(dphase_step);
        *dst = v * glottal_from_u64(gp) + (v * breath_scale + fr * 0.22) * *dst;
    }
    *glottal_phase = gp;
}

/// Precomputed 4-step scattered look-ahead plan for steady-state Klatt 3-resonator bank.
/// Reduces 2-pole IIR recurrence critical-path depth by 4x while collapsing F1/F2/F3
/// output FIRs into a single scalar tap sequence.
#[derive(Clone, Copy, Debug)]
struct SteadyResonatorPlan {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    g: [f32; 3],
    h0: [f32; 3],
    h1: [f32; 3],
    h2: [f32; 3],
    h3: [f32; 3],
    p2: [f32; 3],
    q2: [f32; 3],
    p3: [f32; 3],
    q3: [f32; 3],
    gh0: f32,
    gh1: f32,
    gp0: [f32; 3],
    gq0: [f32; 3],
    gp1: [f32; 3],
    gq1: [f32; 3],
}

impl SteadyResonatorPlan {
    #[inline]
    fn new(c1: ResonatorCoeffs, c2: ResonatorCoeffs, c3: ResonatorCoeffs, g: [f32; 3]) -> Self {
        let a = [c1.a, c2.a, c3.a];
        let b = [c1.b, c2.b, c3.b];
        let c = [c1.c, c2.c, c3.c];
        let mut h0 = [0.0f32; 3];
        let mut h1 = [0.0f32; 3];
        let mut h2 = [0.0f32; 3];
        let mut h3 = [0.0f32; 3];
        let mut p0 = [0.0f32; 3];
        let mut q0 = [0.0f32; 3];
        let mut p1 = [0.0f32; 3];
        let mut q1 = [0.0f32; 3];
        let mut p2 = [0.0f32; 3];
        let mut q2 = [0.0f32; 3];
        let mut p3 = [0.0f32; 3];
        let mut q3 = [0.0f32; 3];
        for k in 0..3 {
            h0[k] = a[k];
            h1[k] = b[k] * h0[k];
            h2[k] = b[k] * h1[k] + c[k] * h0[k];
            h3[k] = b[k] * h2[k] + c[k] * h1[k];
            p0[k] = b[k];
            q0[k] = c[k];
            p1[k] = b[k] * p0[k] + c[k];
            q1[k] = c[k] * p0[k];
            p2[k] = b[k] * p1[k] + c[k] * p0[k];
            q2[k] = c[k] * p1[k];
            p3[k] = b[k] * p2[k] + c[k] * p1[k];
            q3[k] = c[k] * p2[k];
        }
        let gh0 = g[0] * h0[0] + g[1] * h0[1] + g[2] * h0[2];
        let gh1 = g[0] * h1[0] + g[1] * h1[1] + g[2] * h1[2];
        let gp0 = [g[0] * p0[0], g[1] * p0[1], g[2] * p0[2]];
        let gq0 = [g[0] * q0[0], g[1] * q0[1], g[2] * q0[2]];
        let gp1 = [g[0] * p1[0], g[1] * p1[1], g[2] * p1[2]];
        let gq1 = [g[0] * q1[0], g[1] * q1[1], g[2] * q1[2]];
        Self {
            a,
            b,
            c,
            g,
            h0,
            h1,
            h2,
            h3,
            p2,
            q2,
            p3,
            q3,
            gh0,
            gh1,
            gp0,
            gq0,
            gp1,
            gq1,
        }
    }
}

/// Stage 2a: 4-step look-ahead parallel 3-resonator steady-state kernel (exact algebraic identity,
/// zero per-call stack zeroing using caller-owned `SynthScratch`).
#[inline(never)]
fn run_resonators_steady_plan(
    len: usize,
    raw: &mut [f32],
    bank: &mut ResonatorBank,
    plan: &SteadyResonatorPlan,
    sc: &mut SynthScratch,
) {
    let n = len.min(raw.len()).min(STEADY_BLOCK);
    let quads = n / 4;
    let (mut s10, mut s20) = (bank.y1[0], bank.y2[0]);
    let (mut s11, mut s21) = (bank.y1[1], bank.y2[1]);
    let (mut s12, mut s22) = (bank.y1[2], bank.y2[2]);

    if quads > 0 {
        // Pass 1 (pure feedforward FIR, vectorizable, zero loop-carried dependency).
        for q in 0..quads {
            let base = q * 4;
            let x0 = sc.exc[base];
            let x1 = sc.exc[base + 1];
            let x2 = sc.exc[base + 2];
            let x3 = sc.exc[base + 3];
            sc.f2_0[q] = plan.h0[0] * x2 + plan.h1[0] * x1 + plan.h2[0] * x0;
            sc.f3_0[q] = plan.h0[0] * x3 + plan.h1[0] * x2 + plan.h2[0] * x1 + plan.h3[0] * x0;
            sc.f2_1[q] = plan.h0[1] * x2 + plan.h1[1] * x1 + plan.h2[1] * x0;
            sc.f3_1[q] = plan.h0[1] * x3 + plan.h1[1] * x2 + plan.h2[1] * x1 + plan.h3[1] * x0;
            sc.f2_2[q] = plan.h0[2] * x2 + plan.h1[2] * x1 + plan.h2[2] * x0;
            sc.f3_2[q] = plan.h0[2] * x3 + plan.h1[2] * x2 + plan.h2[2] * x1 + plan.h3[2] * x0;
            sc.r0_fir[q] = plan.gh0 * x0;
            sc.r1_fir[q] = plan.gh0 * x1 + plan.gh1 * x0;
        }

        // Pass 2 (3 independent 4-step parallel recurrences; 4x shallower critical path).
        let (p20, q20, p30, q30) = (plan.p2[0], plan.q2[0], plan.p3[0], plan.q3[0]);
        let (p21, q21, p31, q31) = (plan.p2[1], plan.q2[1], plan.p3[1], plan.q3[1]);
        let (p22, q22, p32, q32) = (plan.p2[2], plan.q2[2], plan.p3[2], plan.q3[2]);
        let (g0, g1, g2) = (plan.g[0], plan.g[1], plan.g[2]);

        for q in 0..quads {
            let base = q * 4;
            let r0 = sc.r0_fir[q]
                + (plan.gp0[0] * s10 + plan.gq0[0] * s20)
                + (plan.gp0[1] * s11 + plan.gq0[1] * s21)
                + (plan.gp0[2] * s12 + plan.gq0[2] * s22);
            let r1 = sc.r1_fir[q]
                + (plan.gp1[0] * s10 + plan.gq1[0] * s20)
                + (plan.gp1[1] * s11 + plan.gq1[1] * s21)
                + (plan.gp1[2] * s12 + plan.gq1[2] * s22);

            let ny20 = (sc.f2_0[q] + q20 * s20) + p20 * s10;
            let ny30 = (sc.f3_0[q] + q30 * s20) + p30 * s10;
            s20 = ny20;
            s10 = ny30;

            let ny21 = (sc.f2_1[q] + q21 * s21) + p21 * s11;
            let ny31 = (sc.f3_1[q] + q31 * s21) + p31 * s11;
            s21 = ny21;
            s11 = ny31;

            let ny22 = (sc.f2_2[q] + q22 * s22) + p22 * s12;
            let ny32 = (sc.f3_2[q] + q32 * s22) + p32 * s12;
            s22 = ny22;
            s12 = ny32;

            raw[base] = r0;
            raw[base + 1] = r1;
            raw[base + 2] = g0 * ny20 + g1 * ny21 + g2 * ny22;
            raw[base + 3] = g0 * ny30 + g1 * ny31 + g2 * ny32;
        }
    }

    // Scalar tail for 0..3 leftover samples.
    for i in (quads * 4)..n {
        let x = sc.exc[i];
        let y0 = plan.a[0] * x + plan.b[0] * s10 + plan.c[0] * s20;
        let y1 = plan.a[1] * x + plan.b[1] * s11 + plan.c[1] * s21;
        let y2 = plan.a[2] * x + plan.b[2] * s12 + plan.c[2] * s22;
        s20 = s10;
        s10 = y0;
        s21 = s11;
        s11 = y1;
        s22 = s12;
        s12 = y2;
        raw[i] = plan.g[0] * y0 + plan.g[1] * y1 + plan.g[2] * y2;
    }

    bank.y1 = [s10, s11, s12, 0.0];
    bank.y2 = [s20, s21, s22, 0.0];
}

/// Stage 2b: steady-state fallback for single 16-sample control blocks without plan precompute.
#[inline(never)]
fn run_resonators_steady(
    exc: &[f32],
    raw: &mut [f32],
    bank: &mut ResonatorBank,
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    g: [f32; 4],
) {
    let mut s1 = bank.y1;
    let mut s2 = bank.y2;
    for (&x, dst) in exc.iter().zip(raw.iter_mut()) {
        // Uniform 4-lane update (lane 3 coeffs are 0.0) avoids per-sample lane-insert shuffles.
        let y = [
            a[0] * x + b[0] * s1[0] + c[0] * s2[0],
            a[1] * x + b[1] * s1[1] + c[1] * s2[1],
            a[2] * x + b[2] * s1[2] + c[2] * s2[2],
            a[3] * x + b[3] * s1[3] + c[3] * s2[3],
        ];
        s2 = s1;
        s1 = y;
        *dst = g[0] * y[0] + g[1] * y[1] + g[2] * y[2] + g[3] * y[3];
    }
    bank.y1 = s1;
    bank.y2 = s2;
}

/// Stage 2c: coarticulation-ramping Klatt 3-formant resonator bank (per-sample linear slopes).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_resonators_ramping(
    exc: &[f32],
    raw: &mut [f32],
    bank: &mut ResonatorBank,
    mut a: [f32; 4],
    mut b: [f32; 4],
    mut c: [f32; 4],
    da: [f32; 4],
    db: [f32; 4],
    dc: [f32; 4],
    mut g: [f32; 4],
    dg: [f32; 4],
) {
    let mut s1 = bank.y1;
    let mut s2 = bank.y2;
    for (&x, dst) in exc.iter().zip(raw.iter_mut()) {
        for k in 0..4 {
            a[k] += da[k];
            b[k] += db[k];
            c[k] += dc[k];
            g[k] += dg[k];
        }
        let y = [
            a[0] * x + b[0] * s1[0] + c[0] * s2[0],
            a[1] * x + b[1] * s1[1] + c[1] * s2[1],
            a[2] * x + b[2] * s1[2] + c[2] * s2[2],
            a[3] * x + b[3] * s1[3] + c[3] * s2[3],
        ];
        s2 = s1;
        s1 = y;
        *dst = g[0] * y[0] + g[1] * y[1] + g[2] * y[2] + g[3] * y[3];
    }
    bank.y1 = s1;
    bank.y2 = s2;
}

/// Partial-fraction decomposition constants for the exact cascade of:
/// - DC blocker `H_dc(z) = (1 - z^-1) / (1 - 0.995 z^-1)`
/// - 6.5 kHz 1-pole low-pass `H_lp(z) = 0.55 / (1 - 0.45 z^-1)`
///
/// `H(z) = CA / (1 - PA * z^-1) + CB / (1 - PB * z^-1)` decomposes the serial cascade
/// into two independent 1-pole recurrences with 4-step look-ahead.
const PF_PA: f32 = 0.995;
const PF_PA2: f32 = PF_PA * PF_PA;
const PF_PA3: f32 = PF_PA2 * PF_PA;
const PF_PA4: f32 = PF_PA3 * PF_PA;
const PF_PB: f32 = 0.45;
const PF_PB2: f32 = PF_PB * PF_PB;
const PF_PB3: f32 = PF_PB2 * PF_PB;
const PF_PB4: f32 = PF_PB3 * PF_PB;
const PF_CA: f32 = -0.00275 / 0.545;
const PF_CB: f32 = 0.3025 / 0.545;

/// Stage 3: exact partial-fraction 4-step look-ahead DC-blocker + 6.5 kHz low-pass
/// followed by 4-wide SIMD branchless Padé `[7/6]` soft-limiter (L1-tiled in-place).
#[inline(never)]
fn post_filter_and_limit_in_place(
    buf: &mut [f32],
    pf_a: &mut f32,
    pf_b: &mut f32,
    out_scale: f32,
) {
    let mut sa = *pf_a;
    let mut sb = *pf_b;
    let ca = PF_CA * out_scale;
    let cb = PF_CB * out_scale;

    for tile in buf.chunks_mut(STEADY_BLOCK) {
        let n = tile.len();
        let quads = n / 4;

        for q in 0..quads {
            let base = q * 4;
            let r0 = tile[base];
            let r1 = tile[base + 1];
            let r2 = tile[base + 2];
            let r3 = tile[base + 3];

            let a0 = ca * r0;
            let a1 = ca * r1 + PF_PA * a0;
            let a2 = ca * r2 + PF_PA * a1;
            let a3 = ca * r3 + PF_PA * a2;

            let b0 = cb * r0;
            let b1 = cb * r1 + PF_PB * b0;
            let b2 = cb * r2 + PF_PB * b1;
            let b3 = cb * r3 + PF_PB * b2;

            let ya0 = a0 + PF_PA * sa;
            let ya1 = a1 + PF_PA2 * sa;
            let ya2 = a2 + PF_PA3 * sa;
            let ya3 = a3 + PF_PA4 * sa;
            sa = ya3;

            let yb0 = b0 + PF_PB * sb;
            let yb1 = b1 + PF_PB2 * sb;
            let yb2 = b2 + PF_PB3 * sb;
            let yb3 = b3 + PF_PB4 * sb;
            sb = yb3;

            tile[base] = ya0 + yb0;
            tile[base + 1] = ya1 + yb1;
            tile[base + 2] = ya2 + yb2;
            tile[base + 3] = ya3 + yb3;
        }

        for slot in &mut tile[(quads * 4)..n] {
            let r = *slot;
            sa = PF_PA * sa + ca * r;
            sb = PF_PB * sb + cb * r;
            *slot = sa + sb;
        }

        for s in tile.iter_mut() {
            *s = tanh_fast(*s);
        }
    }

    *pf_a = sa;
    *pf_b = sb;
}

/// Applies a raised-cosine fade using a 2-mul second-order cosine recurrence.
fn apply_raised_cosine_fade(slice: &mut [f32], fade_in: bool) {
    let len = slice.len();
    if len == 0 {
        return;
    }
    let sign = if fade_in { -1.0f32 } else { 1.0f32 };
    slice[0] *= 0.5 * (1.0 + sign);
    if len == 1 {
        return;
    }
    // len >= 2 => step = PI / len <= PI / 2, where degree-10 Maclaurin cos in f64
    // has error < 5e-7 (no cancellation for small step).
    let step = core::f64::consts::PI / (len as f64);
    let x2 = step * step;
    let c1 = 1.0
        - x2 * (0.5
            - x2 * (1.0 / 24.0
                - x2 * (1.0 / 720.0 - x2 * (1.0 / 40_320.0 - x2 * (1.0 / 3_628_800.0)))));
    let two_c1 = 2.0 * c1;
    let mut c_prev = 1.0f64;
    let mut c_cur = c1;

    slice[1] *= 0.5 * (1.0 + sign * (c_cur as f32));
    for s in &mut slice[2..] {
        let c_next = two_c1 * c_cur - c_prev;
        c_prev = c_cur;
        c_cur = c_next;
        *s *= 0.5 * (1.0 + sign * (c_cur as f32));
    }
}

// ---------------------------------------------------------------------------
// TTS Engine
// ---------------------------------------------------------------------------

/// On-device prosody planner and 24 kHz formant PCM synthesizer.
#[derive(Clone, Debug)]
pub struct TtsEngine {
    profile: VoiceProfile,
}

impl Default for TtsEngine {
    fn default() -> Self {
        Self::new(VoiceProfile::default())
    }
}

impl TtsEngine {
    /// Creates a new engine with the given [`VoiceProfile`] (automatically sanitized).
    pub fn new(profile: VoiceProfile) -> Self {
        Self {
            profile: profile.sanitized(),
        }
    }

    /// Returns the active sanitized [`VoiceProfile`].
    pub const fn profile(&self) -> VoiceProfile {
        self.profile
    }

    /// Replaces the active [`VoiceProfile`] (automatically sanitized).
    pub fn set_profile(&mut self, profile: VoiceProfile) {
        self.profile = profile.sanitized();
    }

    /// Predicts per-phoneme F0 pitch contours and durations scaled by `speaking_rate`.
    pub fn plan_prosody(&self, tokens: &[PhonemeToken]) -> Vec<ProsodyFrame> {
        if tokens.is_empty() {
            return Vec::new();
        }
        let profile = self.profile.sanitized();
        let base_f0 = profile.base_pitch_hz;
        let inv_rate = 1.0 / profile.speaking_rate;

        let mut frames = Vec::with_capacity(tokens.len());
        let mut clause_start = 0usize;

        while clause_start < tokens.len() {
            let mut clause_end = clause_start;
            let mut clause_kind = ClauseKind::Declarative;
            let mut speech_count = 0usize;
            let mut last_speech_idx = usize::MAX;
            while clause_end < tokens.len() {
                if let Phoneme::Pause(kind) = tokens[clause_end].phoneme {
                    clause_kind = match kind {
                        PauseKind::Question => ClauseKind::Question,
                        PauseKind::Exclamation => ClauseKind::Exclamation,
                        PauseKind::Short => ClauseKind::Continuation,
                        PauseKind::Period => ClauseKind::Declarative,
                    };
                    clause_end += 1;
                    break;
                }
                speech_count += 1;
                last_speech_idx = clause_end - clause_start;
                clause_end += 1;
            }

            let clause = &tokens[clause_start..clause_end];
            let inv_denom = 1.0 / (speech_count.max(1) as f32);

            let contour_mul = |t: f32| -> f32 {
                match clause_kind {
                    // Declarative fall: 1.06 -> 0.80
                    ClauseKind::Declarative => 1.06 - 0.26 * t,
                    // Question rise: slight dip then strong terminal rise up to 1.32
                    ClauseKind::Question => {
                        if t < 0.60 {
                            0.98 - (0.04 / 0.60) * t
                        } else {
                            let u = (t - 0.60) * (1.0 / 0.40);
                            0.94 + 0.38 * u * u
                        }
                    }
                    // Exclamation: higher onset, energetic fall
                    ClauseKind::Exclamation => 1.14 - 0.22 * t,
                    // Continuation (comma): mild fall then gentle lift
                    ClauseKind::Continuation => {
                        if t < 0.75 {
                            1.04 - (0.10 / 0.75) * t
                        } else {
                            let u = (t - 0.75) * (1.0 / 0.25);
                            0.94 + 0.12 * u
                        }
                    }
                }
            };

            let mut speech_pos = 0usize;
            let mut c0 = contour_mul(0.0);
            for (local_idx, tok) in clause.iter().enumerate() {
                let mut dur = base_duration_ms(tok.phoneme);
                if tok.stress == STRESS_PRIMARY {
                    dur *= 1.20;
                } else if tok.stress == STRESS_SECONDARY {
                    dur *= 1.08;
                }
                if local_idx == last_speech_idx {
                    // Pre-pausal final lengthening
                    dur *= 1.15;
                }
                dur *= inv_rate;

                if tok.phoneme.is_pause() {
                    frames.push(ProsodyFrame {
                        phoneme: tok.phoneme,
                        stress: tok.stress,
                        duration_ms: dur,
                        f0_start_hz: base_f0,
                        f0_end_hz: base_f0,
                        energy: 0.0,
                    });
                    continue;
                }

                speech_pos += 1;
                let t1 = (speech_pos as f32) * inv_denom;
                let c1 = contour_mul(t1);

                let stress_mul = match tok.stress {
                    STRESS_PRIMARY => 1.14,
                    STRESS_SECONDARY => 1.06,
                    _ => 1.0,
                };
                let scale = base_f0 * stress_mul;

                let f0_start_hz = (scale * c0).clamp(55.0, 500.0);
                let f0_end_hz = (scale * c1).clamp(55.0, 500.0);
                c0 = c1;
                let energy = if tok.phoneme.is_vowel() {
                    match tok.stress {
                        STRESS_PRIMARY => 1.0,
                        STRESS_SECONDARY => 0.90,
                        _ => 0.80,
                    }
                } else if tok.phoneme.is_voiced() {
                    0.72
                } else {
                    0.62
                };

                frames.push(ProsodyFrame {
                    phoneme: tok.phoneme,
                    stress: tok.stress,
                    duration_ms: dur,
                    f0_start_hz,
                    f0_end_hz,
                    energy,
                });
            }

            clause_start = clause_end;
        }

        frames
    }

    /// Synthesizes 24 kHz mono `f32` PCM samples in `[-1.0, 1.0]` from [`ProsodyFrame`]s.
    pub fn synthesize_prosody(&self, frames: &[ProsodyFrame]) -> Vec<f32> {
        if frames.is_empty() {
            return Vec::new();
        }
        let profile = self.profile.sanitized();
        let fs = FS_F32;
        let max_f0 = fs * 0.45;
        let out_scale = profile.gain * 1.4;
        let breath_scale = profile.breathiness * 0.20;

        // Compute exact output capacity without allocating an auxiliary sample-count Vec.
        let mut total_samples = 0usize;
        for f in frames {
            total_samples = total_samples.saturating_add(frame_sample_count(f.duration_ms, fs));
        }

        // Fast path: muted profile (gain == 0.0) always synthesizes exact silence.
        if out_scale == 0.0 {
            return alloc::vec![0.0f32; total_samples];
        }

        // Pre-sized output buffer lets resonator stage write directly and post-filter run in-place.
        let mut pcm = alloc::vec![0.0f32; total_samples];
        let mut bank = ResonatorBank::default();
        let mut noise = NoiseGen::new(0x5E05_7751);

        // Exact block-rate coarticulation factor (~6 ms time constant).
        let inv_smooth_samples = 1.0 / (SMOOTH_TIME_S * fs);
        let alpha_full = 1.0 - exp_f32(-(CONTROL_BLOCK as f32) * inv_smooth_samples);
        const INV_CONTROL_BLOCK: f32 = 1.0 / (CONTROL_BLOCK as f32);

        let first_tgt = formant_target_for(frames[0].phoneme);
        let mut cur_f1 = first_tgt.f1 * profile.formant_scale;
        let mut cur_b1 = first_tgt.b1;
        let mut cur_f2 = first_tgt.f2 * profile.formant_scale;
        let mut cur_b2 = first_tgt.b2;
        let mut cur_f3 = first_tgt.f3 * profile.formant_scale;
        let mut cur_b3 = first_tgt.b3;
        let mut cur_voicing = 0.0f32;
        let mut cur_frication = 0.0f32;
        let mut cur_gain = 0.0f32;
        let mut cur_w1 = first_tgt.w1;
        let mut cur_w2 = first_tgt.w2;
        let mut cur_w3 = first_tgt.w3;

        let mut last_f1 = cur_f1;
        let mut last_b1 = cur_b1;
        let mut last_f2 = cur_f2;
        let mut last_b2 = cur_b2;
        let mut last_f3 = cur_f3;
        let mut last_b3 = cur_b3;
        let mut r_bw1 = -1.0f32;
        let mut r_val1 = 0.0f32;
        let mut r_bw2 = -1.0f32;
        let mut r_val2 = 0.0f32;
        let mut r_bw3 = -1.0f32;
        let mut r_val3 = 0.0f32;
        let mut c1 = ResonatorCoeffs::compute_24k_cached(cur_f1, cur_b1, &mut r_bw1, &mut r_val1);
        let mut c2 = ResonatorCoeffs::compute_24k_cached(cur_f2, cur_b2, &mut r_bw2, &mut r_val2);
        let mut c3 = ResonatorCoeffs::compute_24k_cached(cur_f3, cur_b3, &mut r_bw3, &mut r_val3);

        // Keep glottal phase in 0.64 fixed-point u64: 64-bit precision + branchless wrap.
        let mut glottal_phase = 0u64;
        let mut pf_a = 0.0f32;
        let mut pf_b = 0.0f32;
        let mut scratch = SynthScratch::new();
        let mut write_pos = 0usize;

        for frame in frames {
            let n_samples = frame_sample_count(frame.duration_ms, fs)
                .min(pcm.len().saturating_sub(write_pos));
            if n_samples == 0 {
                break;
            }
            let frame_start = write_pos;
            let mut active_end = frame_start;

            let tgt = formant_target_for(frame.phoneme);
            let tgt_f1 = tgt.f1 * profile.formant_scale;
            let tgt_f2 = tgt.f2 * profile.formant_scale;
            let tgt_f3 = tgt.f3 * profile.formant_scale;
            let energy = clamp_finite(frame.energy, 0.0, 1.0, 0.0);
            let tgt_gain = tgt.gain * energy;

            let f0_start = clamp_finite(frame.f0_start_hz, 0.0, max_f0, profile.base_pitch_hz);
            let f0_end = clamp_finite(frame.f0_end_hz, 0.0, max_f0, f0_start);
            let denom = (n_samples.saturating_sub(1)).max(1) as f64;
            let dphase_start_u64 = delta_f64_to_u64((f0_start as f64) * INV_FS_F64);
            let dphase_step_u64 = delta_f64_to_u64(((f0_end - f0_start) as f64) * INV_FS_F64 / denom);
            let is_silent_target = tgt.voicing == 0.0 && tgt.frication == 0.0 && tgt_gain == 0.0;

            let mut idx = 0usize;
            while idx < n_samples {
                let rem = n_samples - idx;

                // Exact O(1) silence skip once pause/silent frame has fully decayed.
                if is_silent_target
                    && cur_gain < DENORMAL_FLOOR
                    && cur_voicing < DENORMAL_FLOOR
                    && cur_frication < DENORMAL_FLOOR
                    && bank.is_silent()
                {
                    // Flush pending active part of this frame through post-filter first.
                    if active_end > frame_start {
                        post_filter_and_limit_in_place(
                            &mut pcm[frame_start..active_end],
                            &mut pf_a,
                            &mut pf_b,
                            out_scale,
                        );
                        flush_denormal(&mut pf_a);
                        flush_denormal(&mut pf_b);
                    }
                    let dphase = dphase_start_u64
                        .wrapping_add((idx as u64).wrapping_mul(dphase_step_u64));
                    if pf_a == 0.0 && pf_b == 0.0 {
                        glottal_phase =
                            advance_phase_u64_n(glottal_phase, dphase, dphase_step_u64, rem);
                        noise.skip(rem);
                        let alpha_rem = 1.0 - exp_f32(-(rem as f32) * inv_smooth_samples);
                        cur_f1 += alpha_rem * (tgt_f1 - cur_f1);
                        cur_b1 += alpha_rem * (tgt.b1 - cur_b1);
                        cur_f2 += alpha_rem * (tgt_f2 - cur_f2);
                        cur_b2 += alpha_rem * (tgt.b2 - cur_b2);
                        cur_f3 += alpha_rem * (tgt_f3 - cur_f3);
                        cur_b3 += alpha_rem * (tgt.b3 - cur_b3);
                        cur_voicing = 0.0;
                        cur_frication = 0.0;
                        cur_gain = 0.0;
                        cur_w1 += alpha_rem * (tgt.w1 - cur_w1);
                        cur_w2 += alpha_rem * (tgt.w2 - cur_w2);
                        cur_w3 += alpha_rem * (tgt.w3 - cur_w3);
                        if (cur_f1 - last_f1).abs() > COEFF_EPS_HZ
                            || (cur_b1 - last_b1).abs() > COEFF_EPS_HZ
                        {
                            last_f1 = cur_f1;
                            last_b1 = cur_b1;
                            c1 = ResonatorCoeffs::compute_24k_cached(
                                cur_f1,
                                cur_b1,
                                &mut r_bw1,
                                &mut r_val1,
                            );
                        }
                        if (cur_f2 - last_f2).abs() > COEFF_EPS_HZ
                            || (cur_b2 - last_b2).abs() > COEFF_EPS_HZ
                        {
                            last_f2 = cur_f2;
                            last_b2 = cur_b2;
                            c2 = ResonatorCoeffs::compute_24k_cached(
                                cur_f2,
                                cur_b2,
                                &mut r_bw2,
                                &mut r_val2,
                            );
                        }
                        if (cur_f3 - last_f3).abs() > COEFF_EPS_HZ
                            || (cur_b3 - last_b3).abs() > COEFF_EPS_HZ
                        {
                            last_f3 = cur_f3;
                            last_b3 = cur_b3;
                            c3 = ResonatorCoeffs::compute_24k_cached(
                                cur_f3,
                                cur_b3,
                                &mut r_bw3,
                                &mut r_val3,
                            );
                        }
                        write_pos += rem;
                        active_end = frame_start;
                        break;
                    }
                    // Post-filter still ringing down on zero resonator output: drain in-place.
                    let mut p_idx = idx;
                    while p_idx < n_samples {
                        let chunk = (n_samples - p_idx).min(STEADY_BLOCK);
                        post_filter_and_limit_in_place(
                            &mut pcm[write_pos..write_pos + chunk],
                            &mut pf_a,
                            &mut pf_b,
                            out_scale,
                        );
                        flush_denormal(&mut pf_a);
                        flush_denormal(&mut pf_b);
                        write_pos += chunk;
                        p_idx += chunk;
                        if pf_a == 0.0 && pf_b == 0.0 {
                            write_pos += n_samples - p_idx;
                            break;
                        }
                    }
                    glottal_phase =
                        advance_phase_u64_n(glottal_phase, dphase, dphase_step_u64, rem);
                    noise.skip(rem);
                    active_end = frame_start;
                    break;
                }

                // Check if all acoustic targets & resonator coefficients have converged.
                let converged = (tgt_f1 - last_f1).abs() <= STEADY_FREQ_EPS_HZ
                    && (tgt.b1 - last_b1).abs() <= STEADY_FREQ_EPS_HZ
                    && (tgt_f2 - last_f2).abs() <= STEADY_FREQ_EPS_HZ
                    && (tgt.b2 - last_b2).abs() <= STEADY_FREQ_EPS_HZ
                    && (tgt_f3 - last_f3).abs() <= STEADY_FREQ_EPS_HZ
                    && (tgt.b3 - last_b3).abs() <= STEADY_FREQ_EPS_HZ
                    && (tgt.voicing - cur_voicing).abs() <= PARAM_EPS
                    && (tgt.frication - cur_frication).abs() <= PARAM_EPS
                    && (tgt_gain - cur_gain).abs() <= PARAM_EPS
                    && (tgt.w1 - cur_w1).abs() <= PARAM_EPS
                    && (tgt.w2 - cur_w2).abs() <= PARAM_EPS
                    && (tgt.w3 - cur_w3).abs() <= PARAM_EPS;

                if converged {
                    // Snap converged state to exact target and render 256-sample 4-step look-ahead blocks.
                    cur_f1 = tgt_f1;
                    cur_b1 = tgt.b1;
                    cur_f2 = tgt_f2;
                    cur_b2 = tgt.b2;
                    cur_f3 = tgt_f3;
                    cur_b3 = tgt.b3;
                    if (cur_f1 - last_f1).abs() > COEFF_EPS_HZ
                        || (cur_b1 - last_b1).abs() > COEFF_EPS_HZ
                    {
                        last_f1 = cur_f1;
                        last_b1 = cur_b1;
                        c1 = ResonatorCoeffs::compute_24k_cached(
                            cur_f1,
                            cur_b1,
                            &mut r_bw1,
                            &mut r_val1,
                        );
                    }
                    if (cur_f2 - last_f2).abs() > COEFF_EPS_HZ
                        || (cur_b2 - last_b2).abs() > COEFF_EPS_HZ
                    {
                        last_f2 = cur_f2;
                        last_b2 = cur_b2;
                        c2 = ResonatorCoeffs::compute_24k_cached(
                            cur_f2,
                            cur_b2,
                            &mut r_bw2,
                            &mut r_val2,
                        );
                    }
                    if (cur_f3 - last_f3).abs() > COEFF_EPS_HZ
                        || (cur_b3 - last_b3).abs() > COEFF_EPS_HZ
                    {
                        last_f3 = cur_f3;
                        last_b3 = cur_b3;
                        c3 = ResonatorCoeffs::compute_24k_cached(
                            cur_f3,
                            cur_b3,
                            &mut r_bw3,
                            &mut r_val3,
                        );
                    }
                    cur_voicing = tgt.voicing;
                    cur_frication = tgt.frication;
                    cur_gain = tgt_gain;
                    cur_w1 = tgt.w1;
                    cur_w2 = tgt.w2;
                    cur_w3 = tgt.w3;

                    let plan = SteadyResonatorPlan::new(
                        c1,
                        c2,
                        c3,
                        [cur_w1 * cur_gain, cur_w2 * cur_gain, cur_w3 * cur_gain],
                    );

                    while idx < n_samples {
                        let len = (n_samples - idx).min(STEADY_BLOCK);
                        let dphase = dphase_start_u64
                            .wrapping_add((idx as u64).wrapping_mul(dphase_step_u64));
                        fill_excitation(
                            &mut scratch.exc[..len],
                            &mut noise,
                            &mut glottal_phase,
                            cur_voicing,
                            cur_frication,
                            0.0,
                            0.0,
                            dphase,
                            dphase_step_u64,
                            breath_scale,
                        );
                        run_resonators_steady_plan(
                            len,
                            &mut pcm[write_pos..write_pos + len],
                            &mut bank,
                            &plan,
                            &mut scratch,
                        );
                        bank.sanitize();
                        write_pos += len;
                        active_end = write_pos;
                        idx += len;

                        if is_silent_target && bank.is_silent() {
                            break;
                        }
                    }
                    if idx < n_samples {
                        continue;
                    }
                    break;
                }

                // Coarticulation ramping block (exact CONTROL_BLOCK = 16).
                let len = rem.min(CONTROL_BLOCK);
                let (alpha, inv_len) = if len == CONTROL_BLOCK {
                    (alpha_full, INV_CONTROL_BLOCK)
                } else {
                    (
                        1.0 - exp_f32(-(len as f32) * inv_smooth_samples),
                        1.0 / (len as f32),
                    )
                };

                // Exact end-of-block coarticulated acoustic state.
                let next_f1 = cur_f1 + alpha * (tgt_f1 - cur_f1);
                let next_b1 = cur_b1 + alpha * (tgt.b1 - cur_b1);
                let next_f2 = cur_f2 + alpha * (tgt_f2 - cur_f2);
                let next_b2 = cur_b2 + alpha * (tgt.b2 - cur_b2);
                let next_f3 = cur_f3 + alpha * (tgt_f3 - cur_f3);
                let next_b3 = cur_b3 + alpha * (tgt.b3 - cur_b3);
                let next_voicing = cur_voicing + alpha * (tgt.voicing - cur_voicing);
                let next_frication = cur_frication + alpha * (tgt.frication - cur_frication);
                let next_gain = cur_gain + alpha * (tgt_gain - cur_gain);
                let next_w1 = cur_w1 + alpha * (tgt.w1 - cur_w1);
                let next_w2 = cur_w2 + alpha * (tgt.w2 - cur_w2);
                let next_w3 = cur_w3 + alpha * (tgt.w3 - cur_w3);

                // Recompute resonator coefficients at control rate only when meaningfully changed.
                let mut coeffs_changed = false;
                let c1_end = if (next_f1 - last_f1).abs() > COEFF_EPS_HZ
                    || (next_b1 - last_b1).abs() > COEFF_EPS_HZ
                {
                    last_f1 = next_f1;
                    last_b1 = next_b1;
                    coeffs_changed = true;
                    ResonatorCoeffs::compute_24k_cached(next_f1, next_b1, &mut r_bw1, &mut r_val1)
                } else {
                    c1
                };
                let c2_end = if (next_f2 - last_f2).abs() > COEFF_EPS_HZ
                    || (next_b2 - last_b2).abs() > COEFF_EPS_HZ
                {
                    last_f2 = next_f2;
                    last_b2 = next_b2;
                    coeffs_changed = true;
                    ResonatorCoeffs::compute_24k_cached(next_f2, next_b2, &mut r_bw2, &mut r_val2)
                } else {
                    c2
                };
                let c3_end = if (next_f3 - last_f3).abs() > COEFF_EPS_HZ
                    || (next_b3 - last_b3).abs() > COEFF_EPS_HZ
                {
                    last_f3 = next_f3;
                    last_b3 = next_b3;
                    coeffs_changed = true;
                    ResonatorCoeffs::compute_24k_cached(next_f3, next_b3, &mut r_bw3, &mut r_val3)
                } else {
                    c3
                };

                let g1 = cur_w1 * cur_gain;
                let g2 = cur_w2 * cur_gain;
                let g3 = cur_w3 * cur_gain;
                let dg1 = (next_w1 * next_gain - g1) * inv_len;
                let dg2 = (next_w2 * next_gain - g2) * inv_len;
                let dg3 = (next_w3 * next_gain - g3) * inv_len;
                let dv = (next_voicing - cur_voicing) * inv_len;
                let dfr = (next_frication - cur_frication) * inv_len;
                let dphase = dphase_start_u64
                    .wrapping_add((idx as u64).wrapping_mul(dphase_step_u64));

                fill_excitation(
                    &mut scratch.exc[..len],
                    &mut noise,
                    &mut glottal_phase,
                    cur_voicing,
                    cur_frication,
                    dv,
                    dfr,
                    dphase,
                    dphase_step_u64,
                    breath_scale,
                );

                let a = [c1.a, c2.a, c3.a, 0.0];
                let b = [c1.b, c2.b, c3.b, 0.0];
                let c = [c1.c, c2.c, c3.c, 0.0];
                let g = [g1, g2, g3, 0.0];

                if coeffs_changed || dg1 != 0.0 || dg2 != 0.0 || dg3 != 0.0 {
                    let da = [
                        (c1_end.a - c1.a) * inv_len,
                        (c2_end.a - c2.a) * inv_len,
                        (c3_end.a - c3.a) * inv_len,
                        0.0,
                    ];
                    let db = [
                        (c1_end.b - c1.b) * inv_len,
                        (c2_end.b - c2.b) * inv_len,
                        (c3_end.b - c3.b) * inv_len,
                        0.0,
                    ];
                    let dc = [
                        (c1_end.c - c1.c) * inv_len,
                        (c2_end.c - c2.c) * inv_len,
                        (c3_end.c - c3.c) * inv_len,
                        0.0,
                    ];
                    let dg = [dg1, dg2, dg3, 0.0];
                    run_resonators_ramping(
                        &scratch.exc[..len],
                        &mut pcm[write_pos..write_pos + len],
                        &mut bank,
                        a,
                        b,
                        c,
                        da,
                        db,
                        dc,
                        g,
                        dg,
                    );
                } else {
                    run_resonators_steady(
                        &scratch.exc[..len],
                        &mut pcm[write_pos..write_pos + len],
                        &mut bank,
                        a,
                        b,
                        c,
                        g,
                    );
                }

                // Flush resonator denormals once per control block.
                bank.sanitize();

                // Snap block-end state to prevent cumulative f32 interpolation drift.
                cur_f1 = next_f1;
                cur_b1 = next_b1;
                cur_f2 = next_f2;
                cur_b2 = next_b2;
                cur_f3 = next_f3;
                cur_b3 = next_b3;
                cur_voicing = next_voicing;
                cur_frication = next_frication;
                cur_gain = next_gain;
                cur_w1 = next_w1;
                cur_w2 = next_w2;
                cur_w3 = next_w3;
                c1 = c1_end;
                c2 = c2_end;
                c3 = c3_end;
                write_pos += len;
                active_end = write_pos;
                idx += len;
            }

            // Run partial-fraction post-filter + SIMD soft-limiter once over the active frame slice.
            if active_end > frame_start {
                post_filter_and_limit_in_place(
                    &mut pcm[frame_start..active_end],
                    &mut pf_a,
                    &mut pf_b,
                    out_scale,
                );
                flush_denormal(&mut pf_a);
                flush_denormal(&mut pf_b);
            }
        }

        // Raised-cosine utterance fade-in (5 ms) and fade-out (8 ms) for click-free edges.
        let fade_in = ((0.005 * fs) as usize).min(pcm.len() / 2);
        apply_raised_cosine_fade(&mut pcm[..fade_in], true);
        let fade_out = ((0.008 * fs) as usize).min(pcm.len() / 2);
        let start_out = pcm.len().saturating_sub(fade_out);
        apply_raised_cosine_fade(&mut pcm[start_out..], false);

        pcm
    }

    /// Full text-to-PCM pipeline: normalize -> G2P -> prosody -> 24 kHz `f32` PCM.
    pub fn synthesize_text(&self, text: &str) -> Vec<f32> {
        let tokens = text_to_phonemes(text);
        let frames = self.plan_prosody(&tokens);
        self.synthesize_prosody(&frames)
    }

    /// Full text-to-PCM pipeline quantized to signed 16-bit PCM (`i16`) at 24 kHz.
    pub fn synthesize_text_i16(&self, text: &str) -> Vec<i16> {
        let pcm = self.synthesize_text(text);
        let mut out = Vec::with_capacity(pcm.len());
        out.extend(pcm.iter().map(|&s| (s * 32767.0) as i16));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn question_rises_and_statement_falls_in_f0() {
        let engine = TtsEngine::default();

        let stmt_tokens = text_to_phonemes("Hello world.");
        let stmt_frames = engine.plan_prosody(&stmt_tokens);
        let stmt_voiced: Vec<&ProsodyFrame> = stmt_frames
            .iter()
            .filter(|f| !f.phoneme.is_pause())
            .collect();
        assert!(stmt_voiced.len() >= 4);
        // Declarative statement falls toward the end.
        assert!(
            stmt_voiced.last().unwrap().f0_end_hz < stmt_voiced.first().unwrap().f0_start_hz,
            "expected declarative fall: start={} end={}",
            stmt_voiced.first().unwrap().f0_start_hz,
            stmt_voiced.last().unwrap().f0_end_hz
        );

        let q_tokens = text_to_phonemes("Hello world?");
        let q_frames = engine.plan_prosody(&q_tokens);
        let q_voiced: Vec<&ProsodyFrame> = q_frames
            .iter()
            .filter(|f| !f.phoneme.is_pause())
            .collect();
        // Question rises strongly at the end and finishes higher than statement.
        assert!(
            q_voiced.last().unwrap().f0_end_hz > q_voiced.first().unwrap().f0_start_hz,
            "expected question rise: start={} end={}",
            q_voiced.first().unwrap().f0_start_hz,
            q_voiced.last().unwrap().f0_end_hz
        );
        assert!(
            q_voiced.last().unwrap().f0_end_hz > stmt_voiced.last().unwrap().f0_end_hz + 30.0
        );

        // Stressed syllables receive a pitch boost over adjacent unstressed syllables.
        let stressed = stmt_voiced
            .iter()
            .find(|f| f.stress == STRESS_PRIMARY)
            .unwrap();
        let unstressed = stmt_voiced.iter().find(|f| f.stress == 0).unwrap();
        assert!(stressed.f0_start_hz > unstressed.f0_start_hz);
    }

    #[test]
    fn speaking_rate_scales_duration_and_clamps_bounds() {
        let tokens = text_to_phonemes("Audio system ready.");

        let slow = TtsEngine::new(VoiceProfile {
            speaking_rate: 0.5,
            ..VoiceProfile::default()
        });
        let normal = TtsEngine::new(VoiceProfile {
            speaking_rate: 1.0,
            ..VoiceProfile::default()
        });
        let fast = TtsEngine::new(VoiceProfile {
            speaking_rate: 2.5,
            ..VoiceProfile::default()
        });
        let clamped_fast = TtsEngine::new(VoiceProfile {
            speaking_rate: 9.0,
            ..VoiceProfile::default()
        });

        let sum_ms = |e: &TtsEngine| -> f32 {
            e.plan_prosody(&tokens)
                .iter()
                .map(|f| f.duration_ms)
                .sum()
        };

        let d_slow = sum_ms(&slow);
        let d_norm = sum_ms(&normal);
        let d_fast = sum_ms(&fast);
        let d_clamped = sum_ms(&clamped_fast);

        assert!((d_slow - d_norm * 2.0).abs() < 1e-3);
        assert!((d_fast - d_norm / 2.5).abs() < 1e-3);
        assert!((d_clamped - d_fast).abs() < 1e-3);
    }

    #[test]
    fn synthesizes_bounded_finite_click_free_24khz_pcm() {
        let engine = TtsEngine::new(VoiceProfile::warm_baritone());
        let pcm = engine.synthesize_text("Dr. Smith paid $42.50, right?");
        assert!(
            pcm.len() > (SAMPLE_RATE as usize),
            "expected > 1 second of 24 kHz audio, got {} samples",
            pcm.len()
        );

        let mut peak = 0.0f32;
        let mut max_delta = 0.0f32;
        let mut prev = 0.0f32;
        for &s in &pcm {
            assert!(s.is_finite(), "non-finite PCM sample encountered");
            assert!(
                (-1.0..=1.0).contains(&s),
                "PCM sample out of [-1, 1] bounds: {s}"
            );
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            let d = (s - prev).abs();
            if d > max_delta {
                max_delta = d;
            }
            prev = s;
        }

        // Audible non-silent output, smooth edges, and no hard click discontinuities.
        assert!(peak > 0.05, "synthesized speech was too quiet: peak={peak}");
        assert!(
            pcm[0].abs() < 1e-4 && pcm[pcm.len() - 1].abs() < 1e-2,
            "utterance edges should fade smoothly"
        );
        assert!(
            max_delta < 0.65,
            "unexpected click discontinuity: max sample-to-sample delta={max_delta}"
        );

        // Verify i16 conversion path and empty input handling.
        assert!(engine.synthesize_text("").is_empty());
        let pcm_i16 = engine.synthesize_text_i16("Hello.");
        assert!(!pcm_i16.is_empty());
        assert!(pcm_i16.iter().any(|&s| s.abs() > 500));
    }

    #[test]
    fn voice_profile_sanitizes_extreme_and_non_finite_values() {
        let dirty = VoiceProfile {
            base_pitch_hz: f32::NAN,
            speaking_rate: f32::INFINITY,
            formant_scale: -5.0,
            breathiness: 9.0,
            gain: f32::NEG_INFINITY,
        };
        let clean = dirty.sanitized();
        assert_eq!(clean.base_pitch_hz, 155.0);
        assert_eq!(clean.speaking_rate, 1.0);
        assert_eq!(clean.formant_scale, 0.75);
        assert_eq!(clean.breathiness, 0.5);
        assert_eq!(clean.gain, 0.85);

        let engine = TtsEngine::new(dirty);
        let pcm = engine.synthesize_text("SexOS 16ms.");
        assert!(!pcm.is_empty());
        assert!(pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }

    // High-precision pure-core f64 reference math (keeps crate #![no_std]).
    fn ref_sin_f64(mut x: f64) -> f64 {
        const PI64: f64 = core::f64::consts::PI;
        const TAU64: f64 = core::f64::consts::TAU;
        const FRAC_PI_2_64: f64 = core::f64::consts::FRAC_PI_2;
        let k = (x / TAU64 + if x >= 0.0 { 0.5 } else { -0.5 }) as i64;
        x -= (k as f64) * TAU64;
        if x > FRAC_PI_2_64 {
            x = PI64 - x;
        } else if x < -FRAC_PI_2_64 {
            x = -PI64 - x;
        }
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        for n in 1..=10 {
            term *= -x2 / ((2 * n) as f64 * (2 * n + 1) as f64);
            sum += term;
        }
        sum
    }

    fn ref_cos_f64(x: f64) -> f64 {
        ref_sin_f64(x + core::f64::consts::FRAC_PI_2)
    }

    fn ref_exp_f64(x: f64) -> f64 {
        let ln2 = core::f64::consts::LN_2;
        let x = x.clamp(-700.0, 700.0);
        let kf = x / ln2;
        let k = if kf >= 0.0 {
            (kf + 0.5) as i64
        } else {
            (kf - 0.5) as i64
        };
        let r = x - (k as f64) * ln2;
        let mut term = 1.0f64;
        let mut sum = 1.0f64;
        for n in 1..=18 {
            term *= r / (n as f64);
            sum += term;
        }
        f64::from_bits(((k + 1023) as u64) << 52) * sum
    }

    fn ref_tanh_f64(x: f64) -> f64 {
        if x > 20.0 {
            1.0
        } else if x < -20.0 {
            -1.0
        } else {
            let e2x = ref_exp_f64(2.0 * x);
            (e2x - 1.0) / (e2x + 1.0)
        }
    }

    fn ref_synthesize_prosody(profile: VoiceProfile, frames: &[ProsodyFrame]) -> Vec<f32> {
        let profile = profile.sanitized();
        let fs = SAMPLE_RATE as f64;
        let mut pcm = Vec::new();
        let mut r1 = (0.0f64, 0.0f64);
        let mut r2 = (0.0f64, 0.0f64);
        let mut r3 = (0.0f64, 0.0f64);
        let mut noise = NoiseGen::new(0x5E05_7751);

        let smooth_alpha = 1.0 - ref_exp_f64(-1.0 / (0.006 * fs));
        let first = formant_target_for(frames[0].phoneme);
        let mut cf1 = (first.f1 * profile.formant_scale) as f64;
        let mut cb1 = first.b1 as f64;
        let mut cf2 = (first.f2 * profile.formant_scale) as f64;
        let mut cb2 = first.b2 as f64;
        let mut cf3 = (first.f3 * profile.formant_scale) as f64;
        let mut cb3 = first.b3 as f64;
        let mut cv = 0.0f64;
        let mut cfr = 0.0f64;
        let mut cg = 0.0f64;
        let mut cw1 = first.w1 as f64;
        let mut cw2 = first.w2 as f64;
        let mut cw3 = first.w3 as f64;
        let mut gp = 0.0f64;
        let mut dc_x1 = 0.0f64;
        let mut dc_y1 = 0.0f64;
        let mut lp_y1 = 0.0f64;

        let step_res = |st: &mut (f64, f64), inp: f64, f: f64, bw: f64| -> f64 {
            let f = f.clamp(80.0, fs * 0.45);
            let bw = bw.clamp(40.0, 2400.0);
            let w = core::f64::consts::TAU * f / fs;
            let r = ref_exp_f64(-core::f64::consts::PI * bw / fs);
            let c = -(r * r);
            let b = 2.0 * r * ref_cos_f64(w);
            let a = (1.0 - r) * 2.0 * ref_sin_f64(w).abs().max(0.05);
            let y = a * inp + b * st.0 + c * st.1;
            st.1 = st.0;
            st.0 = y;
            y
        };

        for frame in frames {
            let n = frame_sample_count(frame.duration_ms, fs as f32);
            let tgt = formant_target_for(frame.phoneme);
            let tf1 = (tgt.f1 * profile.formant_scale) as f64;
            let tf2 = (tgt.f2 * profile.formant_scale) as f64;
            let tf3 = (tgt.f3 * profile.formant_scale) as f64;
            let tg = (tgt.gain * clamp_finite(frame.energy, 0.0, 1.0, 0.0)) as f64;
            let denom = (n.saturating_sub(1)).max(1) as f64;
            for i in 0..n {
                let u = (i as f64) / denom;
                let f0 = frame.f0_start_hz as f64
                    + (frame.f0_end_hz as f64 - frame.f0_start_hz as f64) * u;
                cf1 += smooth_alpha * (tf1 - cf1);
                cb1 += smooth_alpha * (tgt.b1 as f64 - cb1);
                cf2 += smooth_alpha * (tf2 - cf2);
                cb2 += smooth_alpha * (tgt.b2 as f64 - cb2);
                cf3 += smooth_alpha * (tf3 - cf3);
                cb3 += smooth_alpha * (tgt.b3 as f64 - cb3);
                cv += smooth_alpha * (tgt.voicing as f64 - cv);
                cfr += smooth_alpha * (tgt.frication as f64 - cfr);
                cg += smooth_alpha * (tg - cg);
                cw1 += smooth_alpha * (tgt.w1 as f64 - cw1);
                cw2 += smooth_alpha * (tgt.w2 as f64 - cw2);
                cw3 += smooth_alpha * (tgt.w3 as f64 - cw3);
                gp += f0 / fs;
                if gp >= 1.0 {
                    gp -= (gp as u64) as f64;
                }
                let ns = noise.next_f32() as f64;
                let gl = if gp < 0.40 {
                    let ug = gp / 0.40;
                    (core::f64::consts::PI / 0.80) * ref_sin_f64(core::f64::consts::PI * ug) * 0.25
                } else if gp < 0.56 {
                    let ug = (gp - 0.40) / 0.16;
                    -(core::f64::consts::PI / 0.32) * ref_sin_f64(core::f64::consts::PI * ug) * 0.25
                } else {
                    0.0
                } + profile.breathiness as f64 * ns * 0.20;
                let exc = cv * gl + cfr * ns * 0.22;
                let y1 = step_res(&mut r1, exc, cf1, cb1);
                let y2 = step_res(&mut r2, exc, cf2, cb2);
                let y3 = step_res(&mut r3, exc, cf3, cb3);
                let raw = (cw1 * y1 + cw2 * y2 + cw3 * y3) * cg;
                let hp = raw - dc_x1 + 0.995 * dc_y1;
                dc_x1 = raw;
                dc_y1 = hp;
                lp_y1 += 0.55 * (hp - lp_y1);
                pcm.push(ref_tanh_f64(lp_y1 * profile.gain as f64 * 1.4).clamp(-1.0, 1.0) as f32);
            }
        }
        let fade_in = ((0.005 * fs) as usize).min(pcm.len() / 2);
        for (i, s) in pcm.iter_mut().take(fade_in).enumerate() {
            let w = 0.5 * (1.0 - ref_cos_f64(core::f64::consts::PI * (i as f64) / (fade_in.max(1) as f64)));
            *s = ((*s as f64) * w) as f32;
        }
        let fade_out = ((0.008 * fs) as usize).min(pcm.len() / 2);
        let start_out = pcm.len().saturating_sub(fade_out);
        for (i, s) in pcm[start_out..].iter_mut().enumerate() {
            let w = 0.5 * (1.0 + ref_cos_f64(core::f64::consts::PI * (i as f64) / (fade_out.max(1) as f64)));
            *s = ((*s as f64) * w) as f32;
        }
        pcm
    }

    #[test]
    fn waveform_matches_exact_per_sample_reference_with_high_snr() {
        let profiles = [
            VoiceProfile::default(),
            VoiceProfile::warm_baritone(),
            VoiceProfile::bright_soprano(),
        ];
        for profile in profiles {
            let engine = TtsEngine::new(profile);
            let tokens = text_to_phonemes(
                "The quick brown fox jumps over the lazy dog, and Dr. Smith paid $42.50?",
            );
            let frames = engine.plan_prosody(&tokens);
            let expected = ref_synthesize_prosody(profile, &frames);
            let actual = engine.synthesize_prosody(&frames);
            assert_eq!(actual.len(), expected.len());

            let mut sig_sq = 0.0f64;
            let mut err_sq = 0.0f64;
            let mut max_err = 0.0f64;
            for (&r, &g) in expected.iter().zip(actual.iter()) {
                assert!(g.is_finite() && (-1.0..=1.0).contains(&g));
                let rf = r as f64;
                let gf = g as f64;
                let e = (rf - gf).abs();
                sig_sq += rf * rf;
                err_sq += e * e;
                if e > max_err {
                    max_err = e;
                }
            }
            // SNR >= 60 dB (max abs error < 0.005) vs exact per-sample f64 Klatt reference.
            assert!(
                err_sq * 1_000_000.0 <= sig_sq,
                "expected SNR >= 60 dB (sig_sq={sig_sq}, err_sq={err_sq}, max_err={max_err})"
            );
            assert!(max_err < 0.005, "max abs error too high: {max_err}");
        }
    }

    #[test]
    fn math_helpers_and_fade_edges_are_accurate_and_bounded() {
        // sincos_0_to_pi accuracy across [0, PI].
        for i in 0..=1000 {
            let w = PI * (i as f32) / 1000.0;
            let (s, c) = sincos_0_to_pi(w);
            assert!((s as f64 - ref_sin_f64(w as f64)).abs() < 1e-6);
            assert!((c as f64 - ref_cos_f64(w as f64)).abs() < 1e-6);
        }
        // tanh_fast bounds, non-finite handling, monotonicity, and accuracy.
        assert_eq!(tanh_fast(f32::NAN), 0.0);
        assert_eq!(tanh_fast(f32::INFINITY), 0.0);
        assert_eq!(tanh_fast(f32::NEG_INFINITY), 0.0);
        let mut prev = -2.0f32;
        for i in -1000..=1000 {
            let x = (i as f32) / 100.0;
            let y = tanh_fast(x);
            assert!(y.is_finite() && (-1.0..=1.0).contains(&y));
            assert!(y >= prev, "tanh_fast not monotonic at x={x}: {y} < {prev}");
            assert!((y as f64 - ref_tanh_f64(x as f64)).abs() < 1e-4);
            prev = y;
        }
        // Raised cosine fade for degenerate and normal lengths.
        for len in [0usize, 1, 2, 3, 120, 192] {
            let mut buf_in = alloc::vec![1.0f32; len];
            apply_raised_cosine_fade(&mut buf_in, true);
            assert!(buf_in.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            if len > 0 {
                assert_eq!(buf_in[0], 0.0);
            }
            for (i, &v) in buf_in.iter().enumerate() {
                let w = 0.5 * (1.0 - ref_cos_f64(core::f64::consts::PI * (i as f64) / (len.max(1) as f64))) as f32;
                assert!((v - w).abs() < 1e-5, "fade_in mismatch len={len} i={i}: {v} vs {w}");
            }

            let mut buf_out = alloc::vec![1.0f32; len];
            apply_raised_cosine_fade(&mut buf_out, false);
            assert!(buf_out.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            if len > 0 {
                assert_eq!(buf_out[0], 1.0);
            }
            for (i, &v) in buf_out.iter().enumerate() {
                let w = 0.5 * (1.0 + ref_cos_f64(core::f64::consts::PI * (i as f64) / (len.max(1) as f64))) as f32;
                assert!((v - w).abs() < 1e-5, "fade_out mismatch len={len} i={i}: {v} vs {w}");
            }
        }
    }

    #[test]
    fn synthesis_is_deterministic_and_handles_edge_cases() {
        let engine = TtsEngine::default();
        assert!(engine.synthesize_prosody(&[]).is_empty());
        assert!(engine.synthesize_text("").is_empty());
        assert!(engine.synthesize_text("   ").is_empty());

        // Determinism: repeated synthesis yields bit-identical PCM.
        let a = engine.synthesize_text("Determinism check, 123!");
        let b = engine.synthesize_text("Determinism check, 123!");
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));

        // Extreme / non-finite frame parameters & block-boundary lengths.
        let frames = [
            ProsodyFrame {
                phoneme: Phoneme::AA,
                stress: STRESS_PRIMARY,
                duration_ms: 0.0,
                f0_start_hz: f32::NAN,
                f0_end_hz: f32::INFINITY,
                energy: 1.0,
            },
            ProsodyFrame {
                phoneme: Phoneme::IY,
                stress: 0,
                duration_ms: f32::NEG_INFINITY,
                f0_start_hz: -100.0,
                f0_end_hz: 1_000_000.0,
                energy: f32::NAN,
            },
            ProsodyFrame {
                phoneme: Phoneme::S,
                stress: 0,
                duration_ms: 1e-6,
                f0_start_hz: 0.0,
                f0_end_hz: 20_000.0,
                energy: 99.0,
            },
            ProsodyFrame {
                phoneme: Phoneme::OW,
                stress: STRESS_PRIMARY,
                duration_ms: 15.0 / 24.0,
                f0_start_hz: 120.0,
                f0_end_hz: 140.0,
                energy: 1.0,
            },
            ProsodyFrame {
                phoneme: Phoneme::UH,
                stress: 0,
                duration_ms: 16.0 / 24.0,
                f0_start_hz: 140.0,
                f0_end_hz: 160.0,
                energy: 1.0,
            },
            ProsodyFrame {
                phoneme: Phoneme::AE,
                stress: 0,
                duration_ms: 17.0 / 24.0,
                f0_start_hz: 160.0,
                f0_end_hz: 120.0,
                energy: 1.0,
            },
            ProsodyFrame {
                phoneme: Phoneme::Pause(PauseKind::Period),
                stress: 0,
                duration_ms: 2_000.0,
                f0_start_hz: 120.0,
                f0_end_hz: 120.0,
                energy: 0.0,
            },
        ];
        let pcm = engine.synthesize_prosody(&frames);
        assert!(pcm.len() > 48_000);
        assert!(pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        // Long trailing pause decays smoothly to zero without denormals or residual noise.
        assert!(pcm[pcm.len() - 1].abs() < 1e-6);
        assert_eq!(frame_sample_count(f32::MAX, SAMPLE_RATE as f32), (MAX_FRAME_DURATION_MS * 24.0) as usize);

        // Resonator coefficient stability under extreme/non-finite sample rates and frequencies.
        for sr in [0.0f32, -100.0, f32::NAN, f32::INFINITY, 500.0, 24_000.0, 1_000_000.0] {
            for f in [-50.0f32, 0.0, 80.0, 5000.0, 100_000.0, f32::NAN] {
                for bw in [-10.0f32, 0.0, 40.0, 5000.0, f32::INFINITY] {
                    let c = ResonatorCoeffs::compute(f, bw, sr);
                    assert!(c.a.is_finite() && c.b.is_finite() && c.c.is_finite());
                    // 2-pole filter stability triangle: -1 < c < 1 - |b|.
                    assert!(c.c > -1.0 && c.c < 1.0 - c.b.abs(), "unstable coeffs {c:?}");
                }
            }
        }
    }

    #[test]
    fn optimized_primitives_match_exact_references() {
        // 1. NoiseGen::skip & fill_scaled are bit-identical to sequential next_f32().
        for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 256, 7_200, 100_000] {
            let mut ref_ng = NoiseGen::new(0x5E05_7751);
            for _ in 0..n {
                let _ = ref_ng.next_f32();
            }
            let mut fast_ng = NoiseGen::new(0x5E05_7751);
            fast_ng.skip(n);
            assert_eq!(fast_ng.state, ref_ng.state, "skip mismatch at n={n}");
            assert_eq!(
                fast_ng.next_f32().to_bits(),
                ref_ng.next_f32().to_bits(),
                "post-skip sample mismatch at n={n}"
            );
        }
        let mut ref_ng = NoiseGen::new(0x1234_5678);
        let mut fast_ng = NoiseGen::new(0x1234_5678);
        let mut buf = [0.0f32; 259];
        fast_ng.fill_scaled(&mut buf, 0.35);
        for (i, &got) in buf.iter().enumerate() {
            let exp = 0.35 * ref_ng.next_f32();
            assert!((got - exp).abs() < 1e-6, "fill_scaled mismatch at i={i}: {got} vs {exp}");
        }
        assert_eq!(fast_ng.state, ref_ng.state);

        // 2. GLOTTAL_LUT accuracy and closed-glottis exact zero.
        for i in 0..10_000u64 {
            let ph = (i as f64) / 10_000.0;
            let ph_u64 = (ph * POW2_64) as u64;
            let got = glottal_from_u64(ph_u64);
            let exp = glottal_pulse_exact(ph as f32);
            assert!(
                (got - exp).abs() < 1.5e-4,
                "GLOTTAL_LUT mismatch at ph={ph}: {got} vs {exp}"
            );
            if ph_u64 >= T_CLOSE_U64 {
                assert_eq!(got, 0.0);
            }
        }

        // 3. advance_phase_u64_n matches sequential wrapping_add for rising & falling ramps.
        for &(dp_f, step_f, n) in &[
            (155.0 / 24_000.0, 0.0, 7_200usize),
            (120.0 / 24_000.0, 80.0 / (24_000.0 * 2_400.0), 2_400),
            (220.0 / 24_000.0, -90.0 / (24_000.0 * 2_400.0), 2_400),
        ] {
            let dp = delta_f64_to_u64(dp_f);
            let step = delta_f64_to_u64(step_f);
            let mut seq_gp = 0x1234_5678_9ABC_DEF0u64;
            let mut seq_dp = dp;
            for _ in 0..n {
                seq_gp = seq_gp.wrapping_add(seq_dp);
                seq_dp = seq_dp.wrapping_add(step);
            }
            let fast_gp = advance_phase_u64_n(0x1234_5678_9ABC_DEF0u64, dp, step, n);
            assert_eq!(fast_gp, seq_gp, "advance_phase_u64_n mismatch");
        }

        // 4. 4-step look-ahead SteadyResonatorPlan matches direct 1-step resonator within 1e-5.
        let c1 = ResonatorCoeffs::compute(520.0, 80.0, FS_F32);
        let c2 = ResonatorCoeffs::compute(1190.0, 110.0, FS_F32);
        let c3 = ResonatorCoeffs::compute(2390.0, 160.0, FS_F32);
        let g = [0.90f32, 0.495, 0.225];
        let plan = SteadyResonatorPlan::new(c1, c2, c3, g);
        let mut sc = SynthScratch::new();
        let mut ng = NoiseGen::new(0xCAFE_BABE);
        ng.fill_unit(&mut sc.exc);
        let mut out_plan = [0.0f32; STEADY_BLOCK];
        let mut out_ref = [0.0f32; STEADY_BLOCK];
        let mut bank_plan = ResonatorBank::default();
        let mut bank_ref = ResonatorBank::default();
        run_resonators_steady_plan(STEADY_BLOCK, &mut out_plan, &mut bank_plan, &plan, &mut sc);
        run_resonators_steady(
            &sc.exc,
            &mut out_ref,
            &mut bank_ref,
            [c1.a, c2.a, c3.a, 0.0],
            [c1.b, c2.b, c3.b, 0.0],
            [c1.c, c2.c, c3.c, 0.0],
            [g[0], g[1], g[2], 0.0],
        );
        for (i, (&a, &b)) in out_plan.iter().zip(out_ref.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "SteadyResonatorPlan mismatch at {i}: {a} vs {b}");
        }

        // 5. Partial-fraction 4-step post_filter_and_limit_in_place matches serial DC + LP + tanh.
        let mut pf_out = out_ref;
        let mut pf_a = 0.0f32;
        let mut pf_b = 0.0f32;
        let scale = 1.19f32;
        post_filter_and_limit_in_place(&mut pf_out, &mut pf_a, &mut pf_b, scale);
        let (mut dx1, mut dy1, mut ly1) = (0.0f32, 0.0f32, 0.0f32);
        for (i, (&r, &got)) in out_ref.iter().zip(pf_out.iter()).enumerate() {
            let hp = (r - dx1) + 0.995 * dy1;
            dx1 = r;
            dy1 = hp;
            ly1 += 0.55 * (hp - ly1);
            let exp = tanh_fast(ly1 * scale);
            assert!((got - exp).abs() < 1e-5, "post_filter mismatch at {i}: {got} vs {exp}");
        }
    }
}
