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

/// Control-rate update period in samples (~0.67 ms at 24 kHz; exact 4×4 NEON width).
const CONTROL_BLOCK: usize = 16;
/// Coarticulation filter time constant in seconds (~6 ms).
const SMOOTH_TIME_S: f32 = 0.006;
/// Minimum formant/bandwidth delta (Hz) before recomputing resonator coefficients.
const COEFF_EPS_HZ: f32 = 0.01;
/// Subnormal flush threshold for recursive filter state.
const DENORMAL_FLOOR: f32 = 1e-20;
/// Maximum sanitized single-phoneme duration in milliseconds (prevents OOM on bogus input).
const MAX_FRAME_DURATION_MS: f32 = 60_000.0;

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
#[inline]
fn tanh_fast(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let xc = x.clamp(-4.85, 4.85);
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
    #[inline]
    fn compute(freq_hz: f32, bw_hz: f32, sample_rate: f32) -> Self {
        let fs = clamp_finite(sample_rate, 1_000.0, 384_000.0, SAMPLE_RATE as f32);
        let f = clamp_finite(freq_hz, 80.0, fs * 0.45, 500.0);
        let bw = clamp_finite(bw_hz, 40.0, 2400.0, 120.0);
        let w = TAU * f / fs;
        let r = exp_f32(-PI * bw / fs);
        let (s, cs) = sincos_0_to_pi(w);
        let c = -(r * r);
        let b = 2.0 * r * cs;
        // Normalize resonator peak gain near unity so high-Q formants never clip.
        let a = (1.0 - r) * 2.0 * s.abs().max(0.05);
        Self { a, b, c }
    }
}

/// Klatt 2-pole digital resonator state.
#[derive(Clone, Copy, Debug, Default)]
struct Resonator {
    y1: f32,
    y2: f32,
}

impl Resonator {
    #[inline]
    fn tick(&mut self, input: f32, a: f32, b: f32, c: f32) -> f32 {
        let y = a * input + b * self.y1 + c * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    #[inline]
    fn sanitize(&mut self) {
        flush_denormal(&mut self.y1);
        flush_denormal(&mut self.y2);
    }
}

/// Deterministic xorshift32 white noise generator in `[-1.0, 1.0]`.
#[derive(Clone, Copy, Debug)]
struct NoiseGen {
    state: u32,
}

impl NoiseGen {
    const fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x6D2B_79F5 } else { seed },
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        const SCALE: f32 = 2.0 / (u32::MAX as f32);
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        // Map u32 to [-1.0, 1.0]
        (x as f32) * SCALE - 1.0
    }
}

/// $C^1$-smooth zero-mean differentiated Rosenberg glottal pulse.
#[inline]
fn glottal_pulse(phase: f32) -> f32 {
    const T_OPEN: f32 = 0.40;
    const T_CLOSE: f32 = 0.56;
    const OPEN_STEP: f32 = PI / T_OPEN;
    const CLOSE_STEP: f32 = PI / (T_CLOSE - T_OPEN);
    const CLOSE_OFFSET: f32 = T_OPEN * CLOSE_STEP + FRAC_PI_2;
    const OPEN_SCALE: f32 = (PI / (2.0 * T_OPEN)) * 0.25;
    const CLOSE_SCALE: f32 = -(PI / (2.0 * (T_CLOSE - T_OPEN))) * 0.25;
    if phase < T_OPEN {
        OPEN_SCALE * cos_half_pi(phase * OPEN_STEP - FRAC_PI_2)
    } else if phase < T_CLOSE {
        CLOSE_SCALE * cos_half_pi(phase * CLOSE_STEP - CLOSE_OFFSET)
    } else {
        0.0
    }
}

#[inline]
fn frame_sample_count(duration_ms: f32, sample_rate: f32) -> usize {
    let dur = clamp_finite(duration_ms, 0.0, MAX_FRAME_DURATION_MS, 0.0);
    let n = ((dur * sample_rate / 1000.0) + 0.5) as usize;
    n.max(1)
}

/// Processes one control block (generic over static full-block vs tail length for SIMD).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn render_control_block(
    out: &mut [f32],
    res1: &mut Resonator,
    res2: &mut Resonator,
    res3: &mut Resonator,
    noise: &mut NoiseGen,
    glottal_phase: &mut f64,
    dc_x1: &mut f32,
    dc_y1: &mut f32,
    lp_y1: &mut f32,
    mut a1: f32,
    mut b1: f32,
    mut cc1: f32,
    da1: f32,
    db1: f32,
    dc1: f32,
    mut a2: f32,
    mut b2: f32,
    mut cc2: f32,
    da2: f32,
    db2: f32,
    dc2: f32,
    mut a3: f32,
    mut b3: f32,
    mut cc3: f32,
    da3: f32,
    db3: f32,
    dc3: f32,
    mut v: f32,
    mut fr: f32,
    dv: f32,
    dfr: f32,
    mut g1: f32,
    mut g2: f32,
    mut g3: f32,
    dg1: f32,
    dg2: f32,
    dg3: f32,
    mut dphase: f64,
    dphase_step: f64,
    breath_scale: f32,
    out_scale: f32,
) {
    let mut gp = *glottal_phase;
    let mut dx1 = *dc_x1;
    let mut dy1 = *dc_y1;
    let mut ly1 = *lp_y1;
    for s in out.iter_mut() {
        a1 += da1;
        b1 += db1;
        cc1 += dc1;
        a2 += da2;
        b2 += db2;
        cc2 += dc2;
        a3 += da3;
        b3 += db3;
        cc3 += dc3;
        v += dv;
        fr += dfr;
        g1 += dg1;
        g2 += dg2;
        g3 += dg3;

        // Advance continuous glottal phase (dphase is strictly in [0, 0.45]).
        gp += dphase;
        dphase += dphase_step;
        if gp >= 1.0 {
            gp -= 1.0;
        }

        let n_sample = noise.next_f32();
        let glottal = glottal_pulse(gp as f32) + breath_scale * n_sample;
        let exc = v * glottal + fr * n_sample * 0.22;

        // Klatt parallel 3-formant resonator bank.
        let y1 = res1.tick(exc, a1, b1, cc1);
        let y2 = res2.tick(exc, a2, b2, cc2);
        let y3 = res3.tick(exc, a3, b3, cc3);
        let raw = g1 * y1 + g2 * y2 + g3 * y3;

        // DC-blocking filter + gentle 6.5 kHz low-pass smoothing.
        let hp = raw - dx1 + 0.995 * dy1;
        dx1 = raw;
        dy1 = hp;
        ly1 += 0.55 * (hp - ly1);
        *s = ly1 * out_scale;
    }
    *glottal_phase = gp;
    *dc_x1 = dx1;
    *dc_y1 = dy1;
    *lp_y1 = ly1;

    // Separate stateless soft-limiting pass enables SIMD auto-vectorization.
    for s in out.iter_mut() {
        *s = tanh_fast(*s);
    }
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
        let rate = profile.speaking_rate;

        let mut frames = Vec::with_capacity(tokens.len());
        let mut clause_start = 0usize;

        while clause_start < tokens.len() {
            let mut clause_end = clause_start;
            let mut clause_kind = ClauseKind::Declarative;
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
                clause_end += 1;
            }

            let clause = &tokens[clause_start..clause_end];
            // Count non-pause speech segments in this clause for normalized position t in [0, 1].
            let speech_count = clause.iter().filter(|t| !t.phoneme.is_pause()).count();
            let last_speech_idx = clause.iter().rposition(|t| !t.phoneme.is_pause());

            let mut speech_pos = 0usize;
            for (local_idx, tok) in clause.iter().enumerate() {
                let mut dur = base_duration_ms(tok.phoneme);
                if tok.stress == STRESS_PRIMARY {
                    dur *= 1.20;
                } else if tok.stress == STRESS_SECONDARY {
                    dur *= 1.08;
                }
                if Some(local_idx) == last_speech_idx {
                    // Pre-pausal final lengthening
                    dur *= 1.15;
                }
                dur /= rate;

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

                let denom = speech_count.max(1) as f32;
                let t0 = (speech_pos as f32) / denom;
                let t1 = ((speech_pos + 1) as f32) / denom;
                speech_pos += 1;

                let contour_mul = |t: f32| -> f32 {
                    match clause_kind {
                        // Declarative fall: 1.06 -> 0.80
                        ClauseKind::Declarative => 1.06 - 0.26 * t,
                        // Question rise: slight dip then strong terminal rise up to 1.32
                        ClauseKind::Question => {
                            if t < 0.60 {
                                0.98 - 0.04 * (t / 0.60)
                            } else {
                                let u = (t - 0.60) / 0.40;
                                0.94 + 0.38 * u * u
                            }
                        }
                        // Exclamation: higher onset, energetic fall
                        ClauseKind::Exclamation => 1.14 - 0.22 * t,
                        // Continuation (comma): mild fall then gentle lift
                        ClauseKind::Continuation => {
                            if t < 0.75 {
                                1.04 - 0.10 * (t / 0.75)
                            } else {
                                let u = (t - 0.75) / 0.25;
                                0.94 + 0.12 * u
                            }
                        }
                    }
                };

                let stress_mul = match tok.stress {
                    STRESS_PRIMARY => 1.14,
                    STRESS_SECONDARY => 1.06,
                    _ => 1.0,
                };

                let f0_start_hz = (base_f0 * contour_mul(t0) * stress_mul).clamp(55.0, 500.0);
                let f0_end_hz = (base_f0 * contour_mul(t1) * stress_mul).clamp(55.0, 500.0);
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
        let fs = SAMPLE_RATE as f32;
        let fs_f64 = SAMPLE_RATE as f64;
        let max_f0 = fs * 0.45;
        let out_scale = profile.gain * 1.4;
        let breath_scale = profile.breathiness * 0.20;

        // Compute exact output capacity without allocating an auxiliary sample-count Vec.
        let mut total_samples = 0usize;
        for f in frames {
            total_samples = total_samples.saturating_add(frame_sample_count(f.duration_ms, fs));
        }

        let mut pcm = Vec::with_capacity(total_samples);
        let mut res1 = Resonator::default();
        let mut res2 = Resonator::default();
        let mut res3 = Resonator::default();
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
        let mut c1 = ResonatorCoeffs::compute(cur_f1, cur_b1, fs);
        let mut c2 = ResonatorCoeffs::compute(cur_f2, cur_b2, fs);
        let mut c3 = ResonatorCoeffs::compute(cur_f3, cur_b3, fs);

        // Keep glottal phase in f64 to eliminate cumulative phase drift over long utterances.
        let mut glottal_phase = 0.0f64;
        let mut dc_x1 = 0.0f32;
        let mut dc_y1 = 0.0f32;
        let mut lp_y1 = 0.0f32;
        let mut block_buf = [0.0f32; CONTROL_BLOCK];

        for frame in frames {
            let n_samples = frame_sample_count(frame.duration_ms, fs);
            let tgt = formant_target_for(frame.phoneme);
            let tgt_f1 = tgt.f1 * profile.formant_scale;
            let tgt_f2 = tgt.f2 * profile.formant_scale;
            let tgt_f3 = tgt.f3 * profile.formant_scale;
            let energy = clamp_finite(frame.energy, 0.0, 1.0, 0.0);
            let tgt_gain = tgt.gain * energy;

            let f0_start = clamp_finite(frame.f0_start_hz, 0.0, max_f0, profile.base_pitch_hz);
            let f0_end = clamp_finite(frame.f0_end_hz, 0.0, max_f0, f0_start);
            let denom = (n_samples.saturating_sub(1)).max(1) as f64;
            let dphase_start = (f0_start as f64) / fs_f64;
            let dphase_step = ((f0_end - f0_start) as f64) / (fs_f64 * denom);

            let mut idx = 0usize;
            while idx < n_samples {
                let len = (n_samples - idx).min(CONTROL_BLOCK);
                let is_full = len == CONTROL_BLOCK;
                let (alpha, inv_len) = if is_full {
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
                let c1_end = if (next_f1 - last_f1).abs() > COEFF_EPS_HZ
                    || (next_b1 - last_b1).abs() > COEFF_EPS_HZ
                {
                    last_f1 = next_f1;
                    last_b1 = next_b1;
                    ResonatorCoeffs::compute(next_f1, next_b1, fs)
                } else {
                    c1
                };
                let c2_end = if (next_f2 - last_f2).abs() > COEFF_EPS_HZ
                    || (next_b2 - last_b2).abs() > COEFF_EPS_HZ
                {
                    last_f2 = next_f2;
                    last_b2 = next_b2;
                    ResonatorCoeffs::compute(next_f2, next_b2, fs)
                } else {
                    c2
                };
                let c3_end = if (next_f3 - last_f3).abs() > COEFF_EPS_HZ
                    || (next_b3 - last_b3).abs() > COEFF_EPS_HZ
                {
                    last_f3 = next_f3;
                    last_b3 = next_b3;
                    ResonatorCoeffs::compute(next_f3, next_b3, fs)
                } else {
                    c3
                };

                // Linear per-sample interpolation slopes eliminate control-rate zipper noise.
                let da1 = (c1_end.a - c1.a) * inv_len;
                let db1 = (c1_end.b - c1.b) * inv_len;
                let dc1 = (c1_end.c - c1.c) * inv_len;
                let da2 = (c2_end.a - c2.a) * inv_len;
                let db2 = (c2_end.b - c2.b) * inv_len;
                let dc2 = (c2_end.c - c2.c) * inv_len;
                let da3 = (c3_end.a - c3.a) * inv_len;
                let db3 = (c3_end.b - c3.b) * inv_len;
                let dc3 = (c3_end.c - c3.c) * inv_len;

                let g1 = cur_w1 * cur_gain;
                let g2 = cur_w2 * cur_gain;
                let g3 = cur_w3 * cur_gain;
                let dg1 = (next_w1 * next_gain - g1) * inv_len;
                let dg2 = (next_w2 * next_gain - g2) * inv_len;
                let dg3 = (next_w3 * next_gain - g3) * inv_len;
                let dv = (next_voicing - cur_voicing) * inv_len;
                let dfr = (next_frication - cur_frication) * inv_len;
                let dphase = dphase_start + dphase_step * (idx as f64);
                if is_full {
                    render_control_block(
                        &mut block_buf,
                        &mut res1,
                        &mut res2,
                        &mut res3,
                        &mut noise,
                        &mut glottal_phase,
                        &mut dc_x1,
                        &mut dc_y1,
                        &mut lp_y1,
                        c1.a, c1.b, c1.c, da1, db1, dc1,
                        c2.a, c2.b, c2.c, da2, db2, dc2,
                        c3.a, c3.b, c3.c, da3, db3, dc3,
                        cur_voicing, cur_frication, dv, dfr,
                        g1, g2, g3, dg1, dg2, dg3,
                        dphase, dphase_step,
                        breath_scale, out_scale,
                    );
                    pcm.extend_from_slice(&block_buf);
                } else {
                    let out_slice = &mut block_buf[..len];
                    render_control_block(
                        out_slice,
                        &mut res1,
                        &mut res2,
                        &mut res3,
                        &mut noise,
                        &mut glottal_phase,
                        &mut dc_x1,
                        &mut dc_y1,
                        &mut lp_y1,
                        c1.a, c1.b, c1.c, da1, db1, dc1,
                        c2.a, c2.b, c2.c, da2, db2, dc2,
                        c3.a, c3.b, c3.c, da3, db3, dc3,
                        cur_voicing, cur_frication, dv, dfr,
                        g1, g2, g3, dg1, dg2, dg3,
                        dphase, dphase_step,
                        breath_scale, out_scale,
                    );
                    pcm.extend_from_slice(out_slice);
                }

                // Flush filter denormals / non-finite state once per control block.
                res1.sanitize();
                res2.sanitize();
                res3.sanitize();
                flush_denormal(&mut dc_x1);
                flush_denormal(&mut dc_y1);
                flush_denormal(&mut lp_y1);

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
                idx += len;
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
        self.synthesize_text(text)
            .into_iter()
            .map(|s| (s.clamp(-1.0, 1.0) * 32767.0) as i16)
            .collect()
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
}
