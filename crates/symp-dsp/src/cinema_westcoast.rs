//! Project SYMP — Cinema & West Coast Flagship Synthesis Engines (`cinema_westcoast.rs`).
//!
//! Four zero-dependency, zero-allocation, zero-trademark `SympInstrument` engines:
//! 1. `SympChoirEngine`     (`"org.symp.choir"`,     `"SYMP Choir"`,     `"Vocal"`)     — 8-voice Parallel-Formant Vocal Choir Synthesizer with continuous A-E-I-O-U vowel morphing, voice register/gender shift, glottal source + breath noise, ensemble unison drift, and cathedral plate reverb.
//! 2. `SympDreadEngine`     (`"org.symp.dread"`,     `"SYMP Dread"`,     `"Cinematic"`) — 6-voice Dark Cinematic & Horror Tension Synthesizer with bowed metallic dissonance cluster, sub-harmonic rumble, cross-modulated scrape/screech oscillator, dark resonant comb + SVF, chaotic pitch drift, tape drive, and cavernous reverb.
//! 3. `SympImpactEngine`    (`"org.symp.impact"`,    `"SYMP Impact"`,    `"Cinematic"`) — 6-voice Zero-Sample Cinematic Percussion & Sub-Boom Impact Designer with 3-layer seismic sub drop, morphing taiko-to-anvil 6-mode modal resonator, high metallic/shatter transient layer, bus smash, and stereo hall tail.
//! 4. `SympWestCoastEngine` (`"org.symp.westcoast"`, `"SYMP WestCoast"`, `"Physical"`)  — 8-voice West Coast & Microtonal Physical Synthesizer with 5-stage wavefolder, authentic cadmium-sulfide Vactrol Low-Pass Gate (LPG), Golden-Ratio (phi = 1.618034) FM bells, 6-mode wood/glass modal resonator, and 12-scale live microtonal tuning table.
//!
//! Hard real-time & numerical invariants:
//! - Zero external crate dependencies beyond `symp-model` and internal `symp-dsp` primitives.
//! - Strict 0 heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, and `reset()`.
//! - Sample-rate-invariant envelopes, filters, resonators, and delay taps across 44.1 kHz, 48 kHz, and 96 kHz.
//! - Bit-deterministic (`DetRng`), finite, bounded stereo output (`peak <= 1.0`).

use alloc::{boxed::Box};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

const CHOIR_VOICES: usize = 8;
const DREAD_VOICES: usize = 6;
const IMPACT_VOICES: usize = 6;
const WESTCOAST_VOICES: usize = 8;
const COMB_BUF_LEN: usize = 2048;
const COMB_BUF_MASK: usize = COMB_BUF_LEN - 1;
const GOLDEN_RATIO: f32 = 1.618_034;

// ============================================================================
// Shared Zero-Allocation DSP Building Blocks
// ============================================================================

#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if t < dt {
        let u = t / dt;
        u + u - u * u - 1.0
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt;
        u * u + u + u + 1.0
    } else {
        0.0
    }
}

#[inline]
fn exp_coeff(time_s: f32, sr: f32) -> f32 {
    let samples = (time_s.max(0.0005) * sr).max(1.0);
    1.0 - (-1.0 / samples).exp()
}

#[inline]
fn semitones_ratio(semi: f32) -> f32 {
    2.0_f32.powf(semi * (1.0 / 12.0))
}

#[inline]
fn cents_ratio(cents: f32) -> f32 {
    2.0_f32.powf(cents * (1.0 / 1200.0))
}

#[inline]
fn wrap_phase(mut p: f32) -> f32 {
    p -= p.floor();
    p
}

/// Sample-rate-invariant ADSR envelope with smooth exponential segments.
#[derive(Debug, Clone, Copy)]
struct AdsrEnv {
    stage: u8, // 0 = Idle, 1 = Attack, 2 = Decay, 3 = Sustain, 4 = Release
    level: f32,
}

impl AdsrEnv {
    const fn new() -> Self {
        Self {
            stage: 0,
            level: 0.0,
        }
    }

    fn reset(&mut self) {
        self.stage = 0;
        self.level = 0.0;
    }

    fn trigger(&mut self) {
        self.stage = 1;
    }

    fn release(&mut self) {
        if self.stage != 0 {
            self.stage = 4;
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.stage != 0
    }

    #[inline]
    fn process(&mut self, attack_s: f32, decay_s: f32, sustain: f32, release_s: f32, sr: f32) -> f32 {
        match self.stage {
            1 => {
                // Fast exponential approach toward 1.15 so attack reaches 1.0 crisply
                let c = exp_coeff(attack_s * 0.45, sr);
                self.level += c * (1.15 - self.level);
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = 2;
                }
            }
            2 => {
                let s = sustain.clamp(0.0, 1.0);
                let c = exp_coeff(decay_s, sr);
                self.level += c * (s - self.level);
                if (self.level - s).abs() < 1e-4 {
                    self.level = s;
                    self.stage = 3;
                }
            }
            3 => {
                let s = sustain.clamp(0.0, 1.0);
                let c = exp_coeff(0.02, sr);
                self.level += c * (s - self.level);
            }
            4 => {
                let c = exp_coeff(release_s, sr);
                self.level += c * (0.0 - self.level);
                if self.level < 1e-4 {
                    self.level = 0.0;
                    self.stage = 0;
                }
            }
            _ => {
                self.level = 0.0;
            }
        }
        self.level
    }
}

/// Unconditionally stable TPT 2-pole resonant bandpass filter for vocal formants and modal banks.
#[derive(Debug, Clone, Copy)]
struct TptResonator {
    ic1: f32,
    ic2: f32,
}

impl TptResonator {
    const fn new() -> Self {
        Self { ic1: 0.0, ic2: 0.0 }
    }

    fn clear(&mut self) {
        self.ic1 = 0.0;
        self.ic2 = 0.0;
    }

    /// Returns unit-gain-at-center bandpass output (`bp * k`), unconditionally stable under modulation.
    #[inline]
    fn process_bp(&mut self, x: f32, freq_hz: f32, q: f32, sr: f32) -> f32 {
        let fc = freq_hz.clamp(25.0, sr * 0.43);
        let g = (PI * fc / sr).tan();
        let k = 1.0 / q.clamp(0.5, 160.0);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        v1 * k
    }

    /// Returns resonant modal ping output (higher Q, scaled for clean impulse excitation).
    #[inline]
    fn process_modal(&mut self, x: f32, freq_hz: f32, decay_s: f32, sr: f32) -> f32 {
        let fc = freq_hz.clamp(30.0, sr * 0.42);
        let bw = (1.0 / (PI * decay_s.max(0.015))).max(0.4);
        let q = (fc / bw).clamp(1.2, 220.0);
        let g = (PI * fc / sr).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        v1 * k.sqrt()
    }
}

/// Damped fractional-delay comb resonator (fixed-size ring buffer, zero allocation).
#[derive(Clone)]
struct CombResonator {
    buf: [f32; COMB_BUF_LEN],
    idx: usize,
    lp: f32,
}

impl CombResonator {
    fn new() -> Self {
        Self {
            buf: [0.0; COMB_BUF_LEN],
            idx: 0,
            lp: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.lp = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32, delay_samples: f32, feedback: f32, damp: f32) -> f32 {
        let d = delay_samples.clamp(4.0, (COMB_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & COMB_BUF_MASK;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & COMB_BUF_MASK;
        let frac = d - fl;
        let delayed = self.buf[i0] + frac * (self.buf[i1] - self.buf[i0]);
        let dm = damp.clamp(0.05, 0.95);
        self.lp = (1.0 - dm) * delayed + dm * self.lp;
        let fb = feedback.clamp(-0.94, 0.94);
        let write_val = (x + fb * self.lp).clamp(-4.0, 4.0);
        self.buf[self.idx] = write_val;
        self.idx = (self.idx + 1) & COMB_BUF_MASK;
        self.lp
    }
}

/// Smooth chaotic drift generator (logistic-map target interpolated by slow exponential smoother).
#[derive(Debug, Clone, Copy)]
struct ChaoticDrift {
    phase: f32,
    state: f32,
    smooth: f32,
}

impl ChaoticDrift {
    const fn new(seed: f32) -> Self {
        Self {
            phase: 0.0,
            state: seed,
            smooth: 0.0,
        }
    }

    fn reset(&mut self, seed: f32) {
        self.phase = 0.0;
        self.state = seed;
        self.smooth = 0.0;
    }

    #[inline]
    fn next(&mut self, rate_hz: f32, sr: f32) -> f32 {
        let dt = (rate_hz.clamp(0.02, 20.0) / sr).clamp(1e-6, 0.25);
        self.phase += dt;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            // Logistic map at r = 3.92 stays chaotic and bounded in (0, 1)
            self.state = (3.92 * self.state * (1.0 - self.state)).clamp(0.02, 0.98);
        }
        let target = self.state * 2.0 - 1.0;
        let c = exp_coeff(0.18 / rate_hz.max(0.1), sr);
        self.smooth += c * (target - self.smooth);
        self.smooth
    }
}

/// 5-Stage West Coast Wavefolder (Adaa1Tanh soft clipping + trigonometric sinusoidal folding).
#[derive(Debug, Clone, Copy)]
struct Wavefolder5Stage {
    sat: [Adaa1Tanh; 5],
}

impl Wavefolder5Stage {
    const fn new() -> Self {
        Self {
            sat: [
                Adaa1Tanh::new(),
                Adaa1Tanh::new(),
                Adaa1Tanh::new(),
                Adaa1Tanh::new(),
                Adaa1Tanh::new(),
            ],
        }
    }

    fn clear(&mut self) {
        for s in &mut self.sat {
            s.clear();
        }
    }

    #[inline]
    fn process(&mut self, x: f32, fold_amount: f32, symmetry: f32) -> f32 {
        let amount = fold_amount.clamp(0.0, 1.0);
        let bias = symmetry.clamp(-1.0, 1.0) * 0.45 * amount;
        // Stage drive scales gently from clean (1.0) to intense 5-stage folding (2.45 per stage)
        let stage_gain = 1.0 + amount * 1.45;
        let mut y = x + bias;
        for i in 0..5 {
            let driven = y * stage_gain;
            let folded = (driven * 1.35).sin();
            let shaped = self.sat[i].process(driven * 0.85);
            y = (1.0 - amount) * shaped + amount * (0.68 * folded + 0.32 * shaped);
        }
        // Remove symmetry DC offset lightly
        y - bias * 0.25
    }
}

/// Authentic Cadmium-Sulfide (CdS) Vactrol Low-Pass Gate (LPG).
///
/// Models optical cell inertia: rapid LED strike illumination followed by a dual-stage
/// organic decay (fast initial relaxation + lingering memory tail) simultaneously modulating
/// a 12 dB TPT low-pass filter cutoff and VCA amplitude.
#[derive(Debug, Clone, Copy)]
struct VactrolLpg {
    fast_cell: f32,
    slow_cell: f32,
    svf: CytomicSvf,
}

impl VactrolLpg {
    const fn new() -> Self {
        Self {
            fast_cell: 0.0,
            slow_cell: 0.0,
            svf: CytomicSvf::new(),
        }
    }

    fn clear(&mut self) {
        self.fast_cell = 0.0;
        self.slow_cell = 0.0;
        self.svf.clear();
    }

    /// Process audio `x` with control excitation `cv` (`0..=1`), `mode` (`0=LPF, 1=Both, 2=VCA`).
    #[inline]
    fn process(
        &mut self,
        x: f32,
        cv: f32,
        decay_s: f32,
        max_cutoff_hz: f32,
        resonance: f32,
        mode: u8,
        sr: f32,
    ) -> f32 {
        let target = cv.clamp(0.0, 1.0);
        // Fast attack (~2.2 ms), organic dual-time-constant optical decay
        let atk_fast = exp_coeff(0.0022, sr);
        let atk_slow = exp_coeff(0.012, sr);
        let dec_fast = exp_coeff((decay_s * 0.35).max(0.012), sr);
        let dec_slow = exp_coeff((decay_s * 1.45).max(0.045), sr);

        if target > self.fast_cell {
            self.fast_cell += atk_fast * (target - self.fast_cell);
        } else {
            self.fast_cell += dec_fast * (target - self.fast_cell);
        }

        if target > self.slow_cell {
            self.slow_cell += atk_slow * (target - self.slow_cell);
        } else {
            self.slow_cell += dec_slow * (target - self.slow_cell);
        }

        // Combined vactrol cell conductance (organic nonlinear curve)
        let cell = (0.68 * self.fast_cell + 0.32 * self.slow_cell).clamp(0.0, 1.0);
        let vca = cell * cell.sqrt(); // ~x^1.5 natural perceptual taper
        let cutoff = (55.0 + cell * cell * (max_cutoff_hz.clamp(120.0, 14_000.0) - 55.0))
            .clamp(55.0, sr * 0.43);

        match mode {
            0 => {
                // Pure LPF mode (gentle VCA gate at very bottom so idle voices stay silent)
                let lp = self.svf.process(x, cutoff, resonance, SvfMode::Lp12, sr);
                lp * (cell * 4.0).min(1.0)
            }
            2 => {
                // Pure VCA mode
                x * vca
            }
            _ => {
                // Authentic Both (LPG) mode: coupled low-pass + VCA
                let lp = self.svf.process(x, cutoff, resonance, SvfMode::Lp12, sr);
                lp * vca
            }
        }
    }

    #[inline]
    fn energy(&self) -> f32 {
        self.fast_cell.max(self.slow_cell)
    }
}

// ============================================================================
// Built-In 12-Scale Microtonal Tuning Table (Zero Allocation)
// ============================================================================

/// 12-step cent offsets (relative to root) for scales mapped onto a 12-key octave.
const JUST_INTONATION_CENTS: [f32; 12] = [
    0.0, 111.731, 203.910, 315.641, 386.314, 498.045, 590.224, 701.955, 813.686, 884.359,
    1017.596, 1088.269,
];
const PYTHAGOREAN_CENTS: [f32; 12] = [
    0.0, 90.225, 203.910, 294.135, 407.820, 498.045, 611.730, 701.955, 792.180, 905.865,
    996.090, 1109.775,
];
const HIJAZ_MAQAM_CENTS: [f32; 12] = [
    0.0, 112.0, 204.0, 386.0, 420.0, 498.0, 610.0, 702.0, 814.0, 906.0, 1000.0, 1110.0,
];
const RAST_MAQAM_CENTS: [f32; 12] = [
    0.0, 102.0, 204.0, 351.0, 386.0, 498.0, 600.0, 702.0, 804.0, 906.0, 1051.0, 1088.0,
];
const IN_SEN_CENTS: [f32; 12] = [
    0.0, 100.0, 100.0, 500.0, 500.0, 500.0, 700.0, 700.0, 1000.0, 1000.0, 1000.0, 1200.0,
];
const PELOG_CENTS: [f32; 12] = [
    0.0, 125.0, 265.0, 405.0, 540.0, 675.0, 785.0, 895.0, 955.0, 1020.0, 1105.0, 1165.0,
];
const SLENDRO_CENTS: [f32; 12] = [
    0.0, 0.0, 240.0, 240.0, 480.0, 480.0, 720.0, 720.0, 960.0, 960.0, 960.0, 1200.0,
];

/// Convert MIDI note + pitch bend (in semitones) to Hz using one of 12 microtonal scales.
///
/// Scale indices:
/// 0=12-TET, 1=Just Intonation, 2=19-EDO, 3=31-EDO, 4=Bohlen-Pierce, 5=Pythagorean,
/// 6=Hijaz Maqam, 7=Rast Maqam, 8=In-Sen, 9=Pelog, 10=Slendro, 11=Whole-Tone.
#[inline]
fn microtonal_note_to_hz(note: u8, bend_semi: f32, scale_idx: u8) -> f32 {
    let rel = note as i32 - 60; // relative to Middle C (C4 = 261.625565 Hz)
    let c4_hz = 261.625_58_f32;
    let base_hz = match scale_idx {
        0 => midi_note_to_hz(note as f32),
        1 => {
            let oct = rel.div_euclid(12);
            let deg = rel.rem_euclid(12) as usize;
            c4_hz * 2.0_f32.powi(oct) * cents_ratio(JUST_INTONATION_CENTS[deg])
        }
        2 => {
            // 19-EDO: 19 equal steps per octave
            c4_hz * 2.0_f32.powf(rel as f32 / 19.0)
        }
        3 => {
            // 31-EDO: 31 equal steps per octave
            c4_hz * 2.0_f32.powf(rel as f32 / 31.0)
        }
        4 => {
            // Bohlen-Pierce: 13 equal steps per tritave (3:1)
            c4_hz * 3.0_f32.powf(rel as f32 / 13.0)
        }
        5 => {
            let oct = rel.div_euclid(12);
            let deg = rel.rem_euclid(12) as usize;
            c4_hz * 2.0_f32.powi(oct) * cents_ratio(PYTHAGOREAN_CENTS[deg])
        }
        6 => {
            let oct = rel.div_euclid(12);
            let deg = rel.rem_euclid(12) as usize;
            c4_hz * 2.0_f32.powi(oct) * cents_ratio(HIJAZ_MAQAM_CENTS[deg])
        }
        7 => {
            let oct = rel.div_euclid(12);
            let deg = rel.rem_euclid(12) as usize;
            c4_hz * 2.0_f32.powi(oct) * cents_ratio(RAST_MAQAM_CENTS[deg])
        }
        8 => {
            let oct = rel.div_euclid(12);
            let deg = rel.rem_euclid(12) as usize;
            c4_hz * 2.0_f32.powi(oct) * cents_ratio(IN_SEN_CENTS[deg])
        }
        9 => {
            let oct = rel.div_euclid(12);
            let deg = rel.rem_euclid(12) as usize;
            c4_hz * 2.0_f32.powi(oct) * cents_ratio(PELOG_CENTS[deg])
        }
        10 => {
            let oct = rel.div_euclid(12);
            let deg = rel.rem_euclid(12) as usize;
            c4_hz * 2.0_f32.powi(oct) * cents_ratio(SLENDRO_CENTS[deg])
        }
        _ => {
            // Whole-Tone: 6 equal steps per octave (200 cents per MIDI step)
            c4_hz * 2.0_f32.powf(rel as f32 / 6.0)
        }
    };
    (base_hz * semitones_ratio(bend_semi)).clamp(16.0, 16_000.0)
}

// ============================================================================
// ENGINE 1: SYMP Choir ("org.symp.choir") — Parallel-Formant Vocal Choir
// ============================================================================

const CHOIR_PARAM_COUNT: usize = 18;
const CHOIR_PRESET_COUNT: usize = 12;

/// 5-Formant vocal tract tables: `[F1..F5]` frequencies (Hz), Q factors, and relative linear gains
/// for cardinal vowels: 0=A ("Ah"), 1=E ("Eh"), 2=I ("Ee"), 3=O ("Oh"), 4=U ("Oo").
const VOWEL_FREQ: [[f32; 5]; 5] = [
    [730.0, 1090.0, 2440.0, 3400.0, 4500.0], // A
    [530.0, 1840.0, 2480.0, 3500.0, 4600.0], // E
    [270.0, 2290.0, 3010.0, 3700.0, 4800.0], // I
    [570.0, 840.0, 2410.0, 3300.0, 4400.0],  // O
    [300.0, 870.0, 2240.0, 3200.0, 4300.0],  // U
];

const VOWEL_Q: [[f32; 5]; 5] = [
    [8.0, 10.0, 16.0, 18.0, 20.0],
    [8.5, 13.0, 16.0, 18.0, 20.0],
    [9.0, 15.0, 18.0, 19.0, 20.0],
    [8.0, 10.5, 15.0, 18.0, 20.0],
    [8.5, 11.0, 15.0, 18.0, 20.0],
];

const VOWEL_GAIN: [[f32; 5]; 5] = [
    [1.00, 0.72, 0.34, 0.16, 0.08], // A
    [0.95, 0.68, 0.38, 0.18, 0.09], // E
    [0.90, 0.56, 0.42, 0.22, 0.11], // I
    [1.00, 0.64, 0.24, 0.12, 0.06], // O
    [1.00, 0.48, 0.18, 0.09, 0.05], // U
];

pub const CHOIR_PARAM_SPECS: [ParamSpec; CHOIR_PARAM_COUNT] = [
    ParamSpec::new(0, "Vowel Morph", "Vocal", 0.0, 4.0, 0.0, "A-U", false),
    ParamSpec::new(1, "Voice Register", "Vocal", 0.0, 3.0, 1.5, "B-S", false),
    ParamSpec::new(2, "Formant Shift", "Vocal", -12.0, 12.0, 0.0, "st", false),
    ParamSpec::new(3, "Formant Q", "Vocal", 0.5, 2.5, 1.1, "x", false),
    ParamSpec::new(4, "Glottal Bright", "Source", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(5, "Breath Noise", "Source", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(6, "Ensemble Detune", "Ensemble", 0.0, 35.0, 12.0, "ct", false),
    ParamSpec::new(7, "Pitch Drift", "Ensemble", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(8, "Vibrato Rate", "Expr", 2.0, 8.0, 5.2, "Hz", false),
    ParamSpec::new(9, "Vibrato Depth", "Expr", 0.0, 50.0, 14.0, "ct", false),
    ParamSpec::new(10, "Attack", "Env", 0.005, 3.0, 0.28, "s", false),
    ParamSpec::new(11, "Decay", "Env", 0.05, 3.0, 0.60, "s", false),
    ParamSpec::new(12, "Sustain", "Env", 0.0, 1.0, 0.85, "", false),
    ParamSpec::new(13, "Release", "Env", 0.05, 5.0, 0.95, "s", false),
    ParamSpec::new(14, "Stereo Width", "Space", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(15, "Cathedral Verb", "Space", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(16, "Reverb Size", "Space", 0.1, 0.98, 0.78, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.84, "", false),
];

struct ChoirPreset {
    name: &'static str,
    category: &'static str,
    values: [f32; CHOIR_PARAM_COUNT],
}

const CHOIR_PRESETS: [ChoirPreset; CHOIR_PRESET_COUNT] = [
    ChoirPreset {
        name: "Cathedral Mixed Choir",
        category: "Choir",
        values: [0.15, 1.5, 0.0, 1.15, 0.56, 0.20, 14.0, 0.30, 5.1, 14.0, 0.32, 0.65, 0.86, 1.25, 0.82, 0.48, 0.84, 0.86],
    },
    ChoirPreset {
        name: "Angelic Soprano Aah",
        category: "Soprano",
        values: [0.05, 2.95, 2.5, 1.30, 0.72, 0.26, 10.0, 0.24, 5.6, 18.0, 0.25, 0.50, 0.88, 1.40, 0.85, 0.54, 0.88, 0.84],
    },
    ChoirPreset {
        name: "Dark Gregorian Bass",
        category: "Bass",
        values: [3.25, 0.10, -3.5, 1.25, 0.36, 0.14, 11.0, 0.22, 4.4, 9.0, 0.38, 0.75, 0.90, 1.60, 0.65, 0.52, 0.90, 0.88],
    },
    ChoirPreset {
        name: "Whispering Breath Choir",
        category: "Ambient",
        values: [1.40, 2.20, 1.0, 1.45, 0.25, 0.78, 18.0, 0.45, 4.8, 10.0, 0.45, 0.80, 0.82, 1.80, 0.92, 0.60, 0.86, 0.86],
    },
    ChoirPreset {
        name: "Morphing Vowel Pad",
        category: "Pad",
        values: [1.85, 1.65, 0.5, 1.35, 0.60, 0.22, 20.0, 0.55, 5.0, 20.0, 0.52, 0.90, 0.85, 1.90, 0.95, 0.56, 0.85, 0.85],
    },
    ChoirPreset {
        name: "Chamber Alto Ooh",
        category: "Alto",
        values: [3.75, 2.05, -0.5, 1.15, 0.44, 0.16, 8.5, 0.20, 5.2, 12.0, 0.18, 0.45, 0.86, 0.85, 0.68, 0.30, 0.62, 0.86],
    },
    ChoirPreset {
        name: "Cinematic Epic Voices",
        category: "Cinematic",
        values: [0.35, 1.25, -1.0, 1.40, 0.82, 0.24, 22.0, 0.36, 5.4, 16.0, 0.14, 0.55, 0.92, 1.50, 0.90, 0.50, 0.88, 0.88],
    },
    ChoirPreset {
        name: "Ghostly Glass Choir",
        category: "Ethereal",
        values: [2.15, 2.70, 5.0, 1.95, 0.64, 0.42, 16.0, 0.62, 5.9, 24.0, 0.42, 0.70, 0.80, 2.40, 1.00, 0.68, 0.94, 0.84],
    },
    ChoirPreset {
        name: "Warm Tenor Ensemble",
        category: "Tenor",
        values: [2.90, 1.00, -1.5, 1.05, 0.52, 0.15, 11.5, 0.25, 5.0, 13.0, 0.20, 0.50, 0.88, 0.95, 0.72, 0.36, 0.72, 0.86],
    },
    ChoirPreset {
        name: "Sacred Vespers Hum",
        category: "Drone",
        values: [3.95, 0.60, -4.0, 0.95, 0.22, 0.12, 9.0, 0.32, 4.2, 8.0, 0.55, 0.90, 0.92, 2.10, 0.60, 0.55, 0.90, 0.88],
    },
    ChoirPreset {
        name: "Shimmering Eee Halo",
        category: "Pad",
        values: [1.95, 2.60, 3.0, 1.55, 0.76, 0.30, 19.0, 0.40, 5.5, 19.0, 0.35, 0.65, 0.84, 1.75, 0.94, 0.58, 0.89, 0.84],
    },
    ChoirPreset {
        name: "Staccato Choral Brass",
        category: "Choir",
        values: [0.65, 1.40, 0.0, 1.35, 0.88, 0.18, 15.0, 0.18, 5.3, 10.0, 0.015, 0.28, 0.65, 0.35, 0.76, 0.32, 0.68, 0.88],
    },
];

#[derive(Clone)]
struct ChoirVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    phases: [f32; 3],
    vib_phase: f32,
    vib_delay: f32,
    drift: [ChaoticDrift; 3],
    env: AdsrEnv,
    formants: [TptResonator; 5],
    breath_bp: TptResonator,
    pan: f32,
}

impl ChoirVoice {
    fn new(voice_idx: usize) -> Self {
        let pan = ((voice_idx as f32 / (CHOIR_VOICES - 1) as f32) * 2.0 - 1.0) * 0.85;
        let s0 = 0.21 + 0.07 * voice_idx as f32;
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            phases: [0.0, 0.33, 0.67],
            vib_phase: 0.0,
            vib_delay: 0.0,
            drift: [
                ChaoticDrift::new(s0.fract().clamp(0.1, 0.9)),
                ChaoticDrift::new((s0 + 0.29).fract().clamp(0.1, 0.9)),
                ChaoticDrift::new((s0 + 0.61).fract().clamp(0.1, 0.9)),
            ],
            env: AdsrEnv::new(),
            formants: [TptResonator::new(); 5],
            breath_bp: TptResonator::new(),
            pan,
        }
    }

    fn reset(&mut self, voice_idx: usize) {
        self.active = false;
        self.note = 60;
        self.velocity = 0.8;
        self.age = 0;
        self.phases = [0.0, 0.33, 0.67];
        self.vib_phase = 0.0;
        self.vib_delay = 0.0;
        let s0 = 0.21 + 0.07 * voice_idx as f32;
        self.drift[0].reset(s0.fract().clamp(0.1, 0.9));
        self.drift[1].reset((s0 + 0.29).fract().clamp(0.1, 0.9));
        self.drift[2].reset((s0 + 0.61).fract().clamp(0.1, 0.9));
        self.env.reset();
        for f in &mut self.formants {
            f.clear();
        }
        self.breath_bp.clear();
    }

    fn trigger(&mut self, note: u8, velocity: f32, age: u64) {
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.vib_delay = 0.0;
        self.env.trigger();
    }

    /// Rosenberg glottal pulse blended with band-limited PolyBLEP sawtooth.
    #[inline]
    fn glottal_sample(p: f32, dt: f32, bright: f32) -> f32 {
        // Rosenberg glottal pulse: open quotient ~ 0.65 (opening 0..0.48, closing 0.48..0.65)
        let rosenberg = if p < 0.48 {
            0.5 * (1.0 - (PI * p / 0.48).cos())
        } else if p < 0.65 {
            (0.5 * PI * (p - 0.48) / 0.17).cos()
        } else {
            0.0
        } * 1.45
            - 0.42;

        // Band-limited sawtooth for bright choral upper harmonics
        let mut saw = 2.0 * p - 1.0;
        saw -= poly_blep(p, dt);

        (1.0 - bright) * rosenberg + bright * saw
    }
}

#[derive(Clone)]
pub struct SympChoirEngine {
    sr: f32,
    params: [f32; CHOIR_PARAM_COUNT],
    vowel_smooth: Smoother,
    gain_smooth: Smoother,
    voices: [ChoirVoice; CHOIR_VOICES],
    voice_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    rng: DetRng,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympChoirEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: CHOIR_PRESETS[0].values,
            vowel_smooth: Smoother::new(CHOIR_PRESETS[0].values[0], 14.0, sr),
            gain_smooth: Smoother::new(CHOIR_PRESETS[0].values[17], 6.0, sr),
            voices: core::array::from_fn(ChoirVoice::new),
            voice_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            rng: DetRng::new(0xC018_0001_57A1_0001),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        if velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        self.voice_counter += 1;
        // Reuse same note, or first free voice, or oldest voice
        let mut slot = None;
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                slot = Some(i);
                break;
            }
        }
        if slot.is_none() {
            for (i, v) in self.voices.iter().enumerate() {
                if !v.active {
                    slot = Some(i);
                    break;
                }
            }
        }
        let idx = slot.unwrap_or_else(|| {
            let mut oldest_i = 0;
            let mut oldest_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.age < oldest_age {
                    oldest_age = v.age;
                    oldest_i = i;
                }
            }
            oldest_i
        });
        self.voices[idx].trigger(note, velocity, self.voice_counter);
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.env.release();
            }
        }
    }

    #[inline]
    fn interp_vowel(vowel_pos: f32) -> ([f32; 5], [f32; 5], [f32; 5]) {
        let vp = vowel_pos.clamp(0.0, 4.0);
        let i0 = (vp.floor() as usize).min(3);
        let i1 = i0 + 1;
        let frac = vp - i0 as f32;
        let mut f = [0.0_f32; 5];
        let mut q = [0.0_f32; 5];
        let mut g = [0.0_f32; 5];
        for k in 0..5 {
            // Log-frequency interpolation preserves perceptual vowel glides
            let f0 = VOWEL_FREQ[i0][k];
            let f1 = VOWEL_FREQ[i1][k];
            f[k] = f0 * (f1 / f0).powf(frac);
            q[k] = VOWEL_Q[i0][k] + frac * (VOWEL_Q[i1][k] - VOWEL_Q[i0][k]);
            g[k] = VOWEL_GAIN[i0][k] + frac * (VOWEL_GAIN[i1][k] - VOWEL_GAIN[i0][k]);
        }
        (f, q, g)
    }
}

impl SympInstrument for SympChoirEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.choir"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Choir"
    }
    fn category(&self) -> &'static str {
        "Vocal"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &CHOIR_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < CHOIR_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < CHOIR_PARAM_COUNT {
            let c = CHOIR_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            if idx == 0 {
                self.vowel_smooth.set_target(c);
            } else if idx == 17 {
                self.gain_smooth.set_target(c);
            }
        }
    }
    fn preset_count(&self) -> usize {
        CHOIR_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(CHOIR_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: CHOIR_PRESETS[idx].name,
            category: CHOIR_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let idx = index.min(CHOIR_PRESET_COUNT - 1);
        self.params = CHOIR_PRESETS[idx].values;
        self.vowel_smooth.reset(self.params[0]);
        self.gain_smooth.reset(self.params[17]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.vowel_smooth.set_time_ms(14.0, self.sr);
        self.gain_smooth.set_time_ms(6.0, self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }
    fn reset(&mut self) {
        for (i, v) in self.voices.iter_mut().enumerate() {
            v.reset(i);
        }
        self.voice_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.rng = DetRng::new(0xC018_0001_57A1_0001);
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.vowel_smooth.reset(self.params[0]);
        self.gain_smooth.reset(self.params[17]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let sr = self.sr;
        let mut ev_idx = 0usize;

        let register = self.params[1]; // 0=Bass(0.78), 1=Tenor(0.92), 2=Alto(1.06), 3=Soprano(1.22)
        let reg_scale = 0.78 + (register.clamp(0.0, 3.0) / 3.0) * 0.44;
        let formant_scale = reg_scale * semitones_ratio(self.params[2]);
        let q_scale = self.params[3];
        let bright = self.params[4];
        let breath_amt = self.params[5];
        let detune_ct = self.params[6];
        let drift_amt = self.params[7];
        let vib_rate = self.params[8];
        let vib_depth_ct = self.params[9];
        let atk = self.params[10];
        let dec = self.params[11];
        let sus = self.params[12];
        let rel = self.params[13];
        let width = self.params[14];
        let verb_mix = self.params[15];
        let verb_size = self.params[16];

        let det_lo = cents_ratio(-detune_ct);
        let det_hi = cents_ratio(detune_ct);

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc, value } => {
                        if cc == 1 {
                            self.mod_wheel = value.clamp(0.0, 1.0);
                        } else if cc == 120 || cc == 123 {
                            for v in &mut self.voices {
                                v.env.release();
                            }
                        }
                    }
                    SympEventKind::ChannelPressure { pressure } => {
                        self.mod_wheel = pressure.clamp(0.0, 1.0);
                    }
                    SympEventKind::ParamSet { .. } => {}
                    _ => {}
                }
                ev_idx += 1;
            }

            let vowel = (self.vowel_smooth.next() + self.mod_wheel * 1.2).clamp(0.0, 4.0);
            let master_gain = self.gain_smooth.next();
            let (f_base, q_base, g_base) = Self::interp_vowel(vowel);

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let env_val = v.env.process(atk, dec, sus, rel, sr);
                if !v.env.is_active() {
                    v.active = false;
                    continue;
                }

                // Delayed vocal vibrato onset (~0.35 s ramp)
                v.vib_delay = (v.vib_delay + 1.0 / (0.35 * sr)).min(1.0);
                v.vib_phase = wrap_phase(v.vib_phase + vib_rate / sr);
                let vib_ct =
                    (v.vib_phase * TAU).sin() * (vib_depth_ct + self.mod_wheel * 18.0) * v.vib_delay;

                let base_freq = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi)
                    * cents_ratio(vib_ct);

                // 3-oscillator ensemble unison with independent organic pitch drift
                let d0 = v.drift[0].next(0.45, sr) * drift_amt * 14.0;
                let d1 = v.drift[1].next(0.53, sr) * drift_amt * 16.0;
                let d2 = v.drift[2].next(0.39, sr) * drift_amt * 16.0;

                let freqs = [
                    base_freq * cents_ratio(d0),
                    base_freq * det_lo * cents_ratio(d1),
                    base_freq * det_hi * cents_ratio(d2),
                ];

                let mut glottal = 0.0_f32;
                for k in 0..3 {
                    let dt = (freqs[k] / sr).clamp(1e-6, 0.45);
                    glottal += ChoirVoice::glottal_sample(v.phases[k], dt, bright);
                    v.phases[k] = wrap_phase(v.phases[k] + dt);
                }
                glottal *= 0.36;

                // Aspirated breath noise filtered through upper vocal tract
                let noise = self.rng.next_bipolar();
                let breath = v.breath_bp.process_bp(noise, 3100.0 * reg_scale, 1.8, sr) * breath_amt * 0.75;
                let source = glottal + breath;

                // 5 parallel vocal-tract formant resonators
                let mut vocal = 0.0_f32;
                for f_idx in 0..5 {
                    let ff = (f_base[f_idx] * formant_scale).clamp(60.0, sr * 0.42);
                    let fq = (q_base[f_idx] * q_scale).clamp(1.5, 45.0);
                    vocal += v.formants[f_idx].process_bp(source, ff, fq, sr) * g_base[f_idx];
                }

                // Subtle chest-fundamental warmth so low voices stay grounded
                let body_sample = (vocal * 1.35 + glottal * 0.10) * env_val * v.velocity;
                let pan = v.pan * width;
                let gl = ((1.0 - pan) * 0.5).clamp(0.0, 1.0).sqrt();
                let gr = ((1.0 + pan) * 0.5).clamp(0.0, 1.0).sqrt();
                sum_l += body_sample * gl;
                sum_r += body_sample * gr;
            }

            let dry_l = sum_l * 0.42;
            let dry_r = sum_r * 0.42;
            let (wet_l, wet_r) = self.reverb.process(dry_l, dry_r, verb_size, 0.42);

            let mix_l = (dry_l * (1.0 - verb_mix * 0.45) + wet_l * verb_mix * 0.85) * master_gain;
            let mix_r = (dry_r * (1.0 - verb_mix * 0.45) + wet_r * verb_mix * 0.85) * master_gain;

            let clean_l = self.sat_l.process(self.dc_l.process(mix_l) * 1.15);
            let clean_r = self.sat_r.process(self.dc_r.process(mix_r) * 1.15);
            out_l[i] = soft_limit(clean_l);
            out_r[i] = soft_limit(clean_r);
        }
    }
}

// ============================================================================
// ENGINE 2: SYMP Dread ("org.symp.dread") — Dark Cinematic & Horror Tension
// ============================================================================

const DREAD_PARAM_COUNT: usize = 16;
const DREAD_PRESET_COUNT: usize = 12;

pub const DREAD_PARAM_SPECS: [ParamSpec; DREAD_PARAM_COUNT] = [
    ParamSpec::new(0, "Cluster Spread", "Cluster", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(1, "Bow Friction", "Cluster", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(2, "Sub Rumble", "Sub", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(3, "Screech FM", "Scrape", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(4, "Scrape Ratio", "Scrape", 1.0, 7.0, 2.73, "x", false),
    ParamSpec::new(5, "Comb Mix", "Filter", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(6, "Comb Feedback", "Filter", 0.0, 0.92, 0.68, "", false),
    ParamSpec::new(7, "Dark Cutoff", "Filter", 80.0, 10000.0, 1800.0, "Hz", false),
    ParamSpec::new(8, "Filter Resonance", "Filter", 0.5, 10.0, 2.4, "Q", false),
    ParamSpec::new(9, "Chaos Rate", "Mod", 0.05, 8.0, 0.65, "Hz", false),
    ParamSpec::new(10, "Chaos Depth", "Mod", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(11, "Tape Drive", "Grit", 0.0, 1.0, 0.40, "", false),
    ParamSpec::new(12, "Attack", "Env", 0.005, 4.0, 0.45, "s", false),
    ParamSpec::new(13, "Release", "Env", 0.05, 6.0, 2.20, "s", false),
    ParamSpec::new(14, "Cavern Reverb", "Space", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(15, "Master Gain", "Out", 0.0, 1.0, 0.84, "", false),
];

struct DreadPreset {
    name: &'static str,
    category: &'static str,
    values: [f32; DREAD_PARAM_COUNT],
}

const DREAD_PRESETS: [DreadPreset; DREAD_PRESET_COUNT] = [
    DreadPreset {
        name: "Subterranean Dread",
        category: "Drone",
        values: [0.55, 0.40, 0.82, 0.28, 2.41, 0.52, 0.72, 1150.0, 2.6, 0.45, 0.42, 0.48, 0.42, 2.80, 0.62, 0.86],
    },
    DreadPreset {
        name: "Rusted Metal Bow",
        category: "Bowed",
        values: [0.68, 0.85, 0.30, 0.64, 3.73, 0.65, 0.82, 3400.0, 4.2, 0.85, 0.52, 0.58, 0.28, 1.90, 0.58, 0.84],
    },
    DreadPreset {
        name: "Abyssal Sub Rumble",
        category: "Sub",
        values: [0.22, 0.25, 1.00, 0.12, 1.50, 0.25, 0.50, 480.0, 1.8, 0.28, 0.30, 0.55, 0.35, 3.20, 0.48, 0.88],
    },
    DreadPreset {
        name: "Haunted Corridor",
        category: "Atmosphere",
        values: [0.74, 0.52, 0.45, 0.40, 2.91, 0.78, 0.86, 2200.0, 3.5, 0.55, 0.65, 0.32, 0.50, 3.50, 0.76, 0.84],
    },
    DreadPreset {
        name: "Dissonant Cluster Swell",
        category: "Tension",
        values: [0.95, 0.62, 0.55, 0.52, 1.93, 0.44, 0.64, 2900.0, 3.0, 0.72, 0.58, 0.44, 0.55, 2.40, 0.60, 0.85],
    },
    DreadPreset {
        name: "Radioactive Geiger",
        category: "FX",
        values: [0.80, 0.92, 0.25, 0.88, 5.83, 0.60, 0.76, 5600.0, 5.8, 5.20, 0.85, 0.72, 0.012, 0.85, 0.45, 0.82],
    },
    DreadPreset {
        name: "Dark Tension Risers",
        category: "Riser",
        values: [0.88, 0.58, 0.68, 0.74, 3.14, 0.58, 0.78, 4200.0, 4.8, 1.35, 0.70, 0.62, 0.48, 2.60, 0.64, 0.85],
    },
    DreadPreset {
        name: "Bowed Iron Waterphone",
        category: "Bowed",
        values: [0.62, 0.76, 0.18, 0.80, 4.47, 0.82, 0.88, 4900.0, 5.2, 0.92, 0.62, 0.36, 0.22, 2.90, 0.72, 0.82],
    },
    DreadPreset {
        name: "Frozen Catacomb Wind",
        category: "Atmosphere",
        values: [0.40, 0.95, 0.48, 0.22, 2.15, 0.70, 0.80, 1650.0, 4.4, 0.38, 0.72, 0.28, 0.58, 3.80, 0.78, 0.85],
    },
    DreadPreset {
        name: "Industrial Boiler Groan",
        category: "Drone",
        values: [0.48, 0.65, 0.88, 0.46, 1.62, 0.62, 0.74, 920.0, 3.6, 0.32, 0.45, 0.82, 0.24, 2.10, 0.54, 0.86],
    },
    DreadPreset {
        name: "Fractured Cello Nightmare",
        category: "Tension",
        values: [0.72, 0.82, 0.58, 0.56, 2.73, 0.50, 0.70, 2600.0, 3.2, 1.10, 0.54, 0.60, 0.16, 1.80, 0.56, 0.85],
    },
    DreadPreset {
        name: "Void Event Horizon",
        category: "Sub",
        values: [0.64, 0.35, 0.95, 0.36, 1.41, 0.48, 0.76, 780.0, 2.8, 0.22, 0.48, 0.68, 0.52, 4.20, 0.70, 0.86],
    },
];

#[derive(Clone)]
struct DreadVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    cluster_phases: [f32; 4],
    sub_phase: f32,
    sub2_phase: f32,
    scrape_c_phase: f32,
    scrape_m_phase: f32,
    drift: ChaoticDrift,
    env: AdsrEnv,
    comb: CombResonator,
    svf: CytomicSvf,
    fric_bp: TptResonator,
    pan: f32,
}

impl DreadVoice {
    fn new(idx: usize) -> Self {
        let pan = ((idx as f32 / (DREAD_VOICES - 1) as f32) * 2.0 - 1.0) * 0.78;
        Self {
            active: false,
            note: 45,
            velocity: 0.8,
            age: 0,
            cluster_phases: [0.0, 0.19, 0.47, 0.73],
            sub_phase: 0.0,
            sub2_phase: 0.25,
            scrape_c_phase: 0.0,
            scrape_m_phase: 0.0,
            drift: ChaoticDrift::new((0.17 + 0.13 * idx as f32).fract().clamp(0.1, 0.9)),
            env: AdsrEnv::new(),
            comb: CombResonator::new(),
            svf: CytomicSvf::new(),
            fric_bp: TptResonator::new(),
            pan,
        }
    }

    fn reset(&mut self, idx: usize) {
        self.active = false;
        self.note = 45;
        self.velocity = 0.8;
        self.age = 0;
        self.cluster_phases = [0.0, 0.19, 0.47, 0.73];
        self.sub_phase = 0.0;
        self.sub2_phase = 0.25;
        self.scrape_c_phase = 0.0;
        self.scrape_m_phase = 0.0;
        self.drift.reset((0.17 + 0.13 * idx as f32).fract().clamp(0.1, 0.9));
        self.env.reset();
        self.comb.clear();
        self.svf.clear();
        self.fric_bp.clear();
    }

    fn trigger(&mut self, note: u8, velocity: f32, age: u64) {
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.env.trigger();
    }
}

#[derive(Clone)]
pub struct SympDreadEngine {
    sr: f32,
    params: [f32; DREAD_PARAM_COUNT],
    cutoff_smooth: Smoother,
    gain_smooth: Smoother,
    voices: [DreadVoice; DREAD_VOICES],
    voice_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    rng: DetRng,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    tape_l: Adaa1Tanh,
    tape_r: Adaa1Tanh,
}

impl SympDreadEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: DREAD_PRESETS[0].values,
            cutoff_smooth: Smoother::new(DREAD_PRESETS[0].values[7], 10.0, sr),
            gain_smooth: Smoother::new(DREAD_PRESETS[0].values[15], 6.0, sr),
            voices: core::array::from_fn(DreadVoice::new),
            voice_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            rng: DetRng::new(0xD8EA_0002_57A1_0002),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 14.0),
            dc_r: SrDcBlocker::new(sr, 14.0),
            tape_l: Adaa1Tanh::new(),
            tape_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        if velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        self.voice_counter += 1;
        let mut slot = None;
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                slot = Some(i);
                break;
            }
        }
        if slot.is_none() {
            for (i, v) in self.voices.iter().enumerate() {
                if !v.active {
                    slot = Some(i);
                    break;
                }
            }
        }
        let idx = slot.unwrap_or_else(|| {
            let mut oldest_i = 0;
            let mut oldest_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.age < oldest_age {
                    oldest_age = v.age;
                    oldest_i = i;
                }
            }
            oldest_i
        });
        self.voices[idx].trigger(note, velocity, self.voice_counter);
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.env.release();
            }
        }
    }
}

impl SympInstrument for SympDreadEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.dread"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Dread"
    }
    fn category(&self) -> &'static str {
        "Cinematic"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &DREAD_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < DREAD_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < DREAD_PARAM_COUNT {
            let c = DREAD_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            if idx == 7 {
                self.cutoff_smooth.set_target(c);
            } else if idx == 15 {
                self.gain_smooth.set_target(c);
            }
        }
    }
    fn preset_count(&self) -> usize {
        DREAD_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(DREAD_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: DREAD_PRESETS[idx].name,
            category: DREAD_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let idx = index.min(DREAD_PRESET_COUNT - 1);
        self.params = DREAD_PRESETS[idx].values;
        self.cutoff_smooth.reset(self.params[7]);
        self.gain_smooth.reset(self.params[15]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.cutoff_smooth.set_time_ms(10.0, self.sr);
        self.gain_smooth.set_time_ms(6.0, self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 14.0);
        self.dc_r.set_sample_rate(self.sr, 14.0);
    }
    fn reset(&mut self) {
        for (i, v) in self.voices.iter_mut().enumerate() {
            v.reset(i);
        }
        self.voice_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.rng = DetRng::new(0xD8EA_0002_57A1_0002);
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.tape_l.clear();
        self.tape_r.clear();
        self.cutoff_smooth.reset(self.params[7]);
        self.gain_smooth.reset(self.params[15]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let sr = self.sr;
        let mut ev_idx = 0usize;

        let spread = self.params[0];
        let friction = self.params[1];
        let sub_amt = self.params[2];
        let screech_amt = self.params[3];
        let scrape_ratio = self.params[4];
        let comb_mix = self.params[5];
        let comb_fb = self.params[6];
        let res = self.params[8];
        let chaos_rate = self.params[9];
        let chaos_depth = self.params[10];
        let tape_drive = self.params[11];
        let atk = self.params[12];
        let rel = self.params[13];
        let verb_mix = self.params[14];

        // Dissonant inharmonic cluster ratios expanding smoothly with Cluster Spread
        let cluster_ratios = [
            1.0,
            1.0 + spread * 0.068,
            1.0 + spread * 0.414,
            1.0 + spread * 1.756,
        ];

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc, value } => {
                        if cc == 1 {
                            self.mod_wheel = value.clamp(0.0, 1.0);
                        } else if cc == 120 || cc == 123 {
                            for v in &mut self.voices {
                                v.env.release();
                            }
                        }
                    }
                    SympEventKind::ChannelPressure { pressure } => {
                        self.mod_wheel = pressure.clamp(0.0, 1.0);
                    }
                    SympEventKind::ParamSet { .. } => {}
                    _ => {}
                }
                ev_idx += 1;
            }

            let cutoff_base = self.cutoff_smooth.next();
            let master_gain = self.gain_smooth.next();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let env_val = v.env.process(atk, 0.85, 0.88, rel, sr);
                if !v.env.is_active() {
                    v.active = false;
                    continue;
                }

                let chaos = v.drift.next(chaos_rate, sr);
                let chaos_semi = chaos * (chaos_depth + self.mod_wheel * 0.45) * 1.8;
                let base_freq = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi + chaos_semi);

                // 1. Bowed metallic dissonance cluster
                let mut cluster = 0.0_f32;
                let weights = [0.40_f32, 0.28, 0.20, 0.16];
                for k in 0..4 {
                    let f = (base_freq * cluster_ratios[k]).clamp(20.0, sr * 0.42);
                    let dt = (f / sr).clamp(1e-6, 0.45);
                    let mut saw = 2.0 * v.cluster_phases[k] - 1.0;
                    saw -= poly_blep(v.cluster_phases[k], dt);
                    // Subtle bowed Helmholtz asymmetry
                    let bowed = saw * 0.72 + (v.cluster_phases[k] * TAU).sin() * 0.28;
                    cluster += bowed * weights[k];
                    v.cluster_phases[k] = wrap_phase(v.cluster_phases[k] + dt);
                }

                // Rosin / metallic bow friction noise
                let raw_noise = self.rng.next_bipolar();
                let fric_freq = (base_freq * 4.5 + chaos.abs() * 1400.0).clamp(240.0, sr * 0.38);
                let fric = v.fric_bp.process_bp(raw_noise, fric_freq, 2.2, sr) * friction * 0.85;

                // 2. Sub-harmonic rumble (octave & two-octave sub with tremor)
                let sub_f = (base_freq * 0.5).clamp(22.0, 220.0);
                let sub2_f = (base_freq * 0.25).clamp(18.0, 110.0);
                v.sub_phase = wrap_phase(v.sub_phase + sub_f / sr);
                v.sub2_phase = wrap_phase(v.sub2_phase + sub2_f / sr);
                let sub = ((v.sub_phase * TAU).sin() * 0.70 + (v.sub2_phase * TAU).sin() * 0.35)
                    * sub_amt
                    * (0.85 + 0.15 * chaos);

                // 3. Cross-modulated screech / scrape oscillator
                let sc_f = (base_freq * 1.732).clamp(40.0, sr * 0.38);
                let sm_f = (sc_f * scrape_ratio).clamp(50.0, sr * 0.42);
                v.scrape_c_phase = wrap_phase(v.scrape_c_phase + sc_f / sr);
                v.scrape_m_phase = wrap_phase(v.scrape_m_phase + sm_f / sr);
                let mod_sig = (v.scrape_m_phase * TAU).sin();
                let fm_idx = (2.5 + screech_amt * 5.5) * (0.6 + 0.4 * chaos.abs());
                let screech = (v.scrape_c_phase * TAU + mod_sig * fm_idx).sin()
                    * (0.55 + 0.45 * mod_sig)
                    * screech_amt
                    * 0.55;

                // 4. Dark resonant comb filter + SVF
                let pre_filter = cluster + fric + screech;
                let comb_delay = (sr / (base_freq * 1.5).clamp(45.0, 2000.0))
                    * (1.0 + chaos * chaos_depth * 0.06);
                let combed = v.comb.process(pre_filter, comb_delay, comb_fb, 0.38);
                let blended = pre_filter * (1.0 - comb_mix * 0.55) + combed * comb_mix * 0.75;

                let mod_cut = (cutoff_base * (1.0 + chaos * chaos_depth * 0.55))
                    .clamp(70.0, sr * 0.43);
                let filtered = v.svf.process(blended, mod_cut, res, SvfMode::Lp12, sr);

                let voice_out = (filtered + sub) * env_val * v.velocity;
                let gl = ((1.0 - v.pan) * 0.5).clamp(0.0, 1.0).sqrt();
                let gr = ((1.0 + v.pan) * 0.5).clamp(0.0, 1.0).sqrt();
                sum_l += voice_out * gl;
                sum_r += voice_out * gr;
            }

            // 5. Gritty tape drive (asymmetric ADAA1 tanh) + cavernous dark reverb
            let drive = 1.0 + tape_drive * 3.8;
            let bias = tape_drive * 0.14;
            let driven_l = self.tape_l.process(sum_l * 0.46 * drive + bias) - bias * 0.4;
            let driven_r = self.tape_r.process(sum_r * 0.46 * drive - bias) + bias * 0.4;

            let (wet_l, wet_r) = self.reverb.process(driven_l, driven_r, 0.90, 0.72);
            let mix_l = (driven_l * (1.0 - verb_mix * 0.45) + wet_l * verb_mix * 0.85) * master_gain;
            let mix_r = (driven_r * (1.0 - verb_mix * 0.45) + wet_r * verb_mix * 0.85) * master_gain;

            out_l[i] = soft_limit(self.dc_l.process(mix_l));
            out_r[i] = soft_limit(self.dc_r.process(mix_r));
        }
    }
}

// ============================================================================
// ENGINE 3: SYMP Impact ("org.symp.impact") — Cinematic Percussion & Sub-Boom
// ============================================================================

const IMPACT_PARAM_COUNT: usize = 16;
const IMPACT_PRESET_COUNT: usize = 12;

/// Modal frequency ratios for Taiko drumhead (Bessel J_mn zeros) vs Steel Anvil.
const TAIKO_MODES: [f32; 6] = [1.000, 1.593, 2.135, 2.295, 2.917, 3.598];
const ANVIL_MODES: [f32; 6] = [1.000, 1.472, 2.094, 2.861, 3.793, 4.921];
const MODE_AMPS: [f32; 6] = [1.00, 0.78, 0.62, 0.48, 0.36, 0.25];

pub const IMPACT_PARAM_SPECS: [ParamSpec; IMPACT_PARAM_COUNT] = [
    ParamSpec::new(0, "Sub Level", "Sub", 0.0, 1.0, 0.85, "", false),
    ParamSpec::new(1, "Sub Start Hz", "Sub", 45.0, 260.0, 125.0, "Hz", false),
    ParamSpec::new(2, "Sub End Hz", "Sub", 18.0, 90.0, 30.0, "Hz", false),
    ParamSpec::new(3, "Sub Pitch Time", "Sub", 0.01, 1.5, 0.22, "s", false),
    ParamSpec::new(4, "Sub Decay", "Sub", 0.08, 4.0, 1.20, "s", false),
    ParamSpec::new(5, "Body Level", "Body", 0.0, 1.0, 0.75, "", false),
    ParamSpec::new(6, "Body Material", "Body", 0.0, 1.0, 0.25, "Drm-Stl", false),
    ParamSpec::new(7, "Body Tune", "Body", 40.0, 600.0, 110.0, "Hz", false),
    ParamSpec::new(8, "Body Decay", "Body", 0.05, 3.0, 0.65, "s", false),
    ParamSpec::new(9, "Transient Level", "Crack", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(10, "Transient Tone", "Crack", 600.0, 12000.0, 4200.0, "Hz", false),
    ParamSpec::new(11, "Shatter Spread", "Crack", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(12, "Bus Smash", "Bus", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(13, "Hall Reverb", "Space", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(14, "Hall Size", "Space", 0.1, 0.98, 0.82, "", false),
    ParamSpec::new(15, "Master Gain", "Out", 0.0, 1.0, 0.86, "", false),
];

struct ImpactPreset {
    name: &'static str,
    category: &'static str,
    values: [f32; IMPACT_PARAM_COUNT],
}

const IMPACT_PRESETS: [ImpactPreset; IMPACT_PRESET_COUNT] = [
    ImpactPreset {
        name: "Seismic Sub Drop",
        category: "Sub Boom",
        values: [1.00, 130.0, 26.0, 0.35, 2.20, 0.35, 0.15, 85.0, 0.55, 0.40, 2600.0, 0.15, 0.55, 0.42, 0.84, 0.88],
    },
    ImpactPreset {
        name: "Colossal Taiko Hit",
        category: "Taiko",
        values: [0.82, 115.0, 38.0, 0.14, 0.95, 0.96, 0.05, 92.0, 0.85, 0.62, 3200.0, 0.18, 0.48, 0.50, 0.80, 0.88],
    },
    ImpactPreset {
        name: "Steel Anvil Strike",
        category: "Metallic",
        values: [0.28, 160.0, 52.0, 0.06, 0.35, 1.00, 0.98, 340.0, 1.85, 0.85, 7200.0, 0.42, 0.52, 0.46, 0.78, 0.86],
    },
    ImpactPreset {
        name: "Trailer Braam Impact",
        category: "Trailer",
        values: [0.95, 150.0, 32.0, 0.28, 1.90, 0.85, 0.62, 118.0, 1.35, 0.78, 4800.0, 0.38, 0.82, 0.58, 0.90, 0.88],
    },
    ImpactPreset {
        name: "Cinematic Slam",
        category: "Impact",
        values: [0.90, 140.0, 30.0, 0.18, 1.30, 0.88, 0.35, 125.0, 0.75, 0.88, 5400.0, 0.32, 0.72, 0.54, 0.86, 0.88],
    },
    ImpactPreset {
        name: "Glass Shatter Boom",
        category: "Shatter",
        values: [0.76, 120.0, 28.0, 0.22, 1.40, 0.68, 0.88, 460.0, 0.90, 1.00, 9200.0, 0.95, 0.56, 0.52, 0.82, 0.86],
    },
    ImpactPreset {
        name: "Deep Cavern Thud",
        category: "Sub Boom",
        values: [0.94, 95.0, 24.0, 0.20, 1.65, 0.70, 0.10, 68.0, 0.60, 0.32, 1400.0, 0.10, 0.42, 0.64, 0.92, 0.88],
    },
    ImpactPreset {
        name: "War Drum Ensemble",
        category: "Taiko",
        values: [0.85, 125.0, 42.0, 0.12, 0.82, 0.92, 0.14, 108.0, 0.72, 0.68, 3600.0, 0.48, 0.58, 0.46, 0.76, 0.88],
    },
    ImpactPreset {
        name: "Iron Gate Crash",
        category: "Metallic",
        values: [0.68, 145.0, 34.0, 0.16, 1.15, 0.95, 0.86, 195.0, 1.45, 0.92, 6400.0, 0.65, 0.74, 0.60, 0.88, 0.86],
    },
    ImpactPreset {
        name: "Orbital Cannon Hit",
        category: "Trailer",
        values: [1.00, 220.0, 22.0, 0.48, 2.80, 0.78, 0.52, 95.0, 1.10, 0.84, 5800.0, 0.55, 0.88, 0.62, 0.94, 0.88],
    },
    ImpactPreset {
        name: "Timber Log Strike",
        category: "Percussion",
        values: [0.45, 110.0, 48.0, 0.05, 0.32, 0.94, 0.42, 185.0, 0.38, 0.72, 3100.0, 0.16, 0.36, 0.34, 0.62, 0.88],
    },
    ImpactPreset {
        name: "Tectonic Sub Quake",
        category: "Sub Boom",
        values: [1.00, 90.0, 20.0, 0.65, 3.20, 0.55, 0.20, 62.0, 1.25, 0.48, 1800.0, 0.40, 0.66, 0.56, 0.92, 0.88],
    },
];

#[derive(Clone)]
struct ImpactVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    time_s: f32,
    sub_phase: f32,
    sub_env: f32,
    sub_pitch_env: f32,
    exciter_env: f32,
    crack_env: f32,
    shatter_phase: f32,
    modes: [TptResonator; 6],
    crack_svf: CytomicSvf,
    pan: f32,
}

impl ImpactVoice {
    fn new(idx: usize) -> Self {
        let pan = ((idx as f32 / (IMPACT_VOICES - 1) as f32) * 2.0 - 1.0) * 0.42;
        Self {
            active: false,
            note: 48,
            velocity: 1.0,
            age: 0,
            time_s: 0.0,
            sub_phase: 0.0,
            sub_env: 0.0,
            sub_pitch_env: 0.0,
            exciter_env: 0.0,
            crack_env: 0.0,
            shatter_phase: 0.0,
            modes: [TptResonator::new(); 6],
            crack_svf: CytomicSvf::new(),
            pan,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.note = 48;
        self.velocity = 1.0;
        self.age = 0;
        self.time_s = 0.0;
        self.sub_phase = 0.0;
        self.sub_env = 0.0;
        self.sub_pitch_env = 0.0;
        self.exciter_env = 0.0;
        self.crack_env = 0.0;
        self.shatter_phase = 0.0;
        for m in &mut self.modes {
            m.clear();
        }
        self.crack_svf.clear();
    }

    fn trigger(&mut self, note: u8, velocity: f32, age: u64) {
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.08, 1.0);
        self.age = age;
        self.time_s = 0.0;
        self.sub_phase = 0.0;
        self.sub_env = 1.0;
        self.sub_pitch_env = 1.0;
        self.exciter_env = 1.0;
        self.crack_env = 1.0;
        self.shatter_phase = 0.0;
        for m in &mut self.modes {
            m.clear();
        }
    }
}

#[derive(Clone)]
pub struct SympImpactEngine {
    sr: f32,
    params: [f32; IMPACT_PARAM_COUNT],
    gain_smooth: Smoother,
    voices: [ImpactVoice; IMPACT_VOICES],
    voice_counter: u64,
    pitch_bend_semi: f32,
    rng: DetRng,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    smash_l: Adaa1Tanh,
    smash_r: Adaa1Tanh,
}

impl SympImpactEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: IMPACT_PRESETS[0].values,
            gain_smooth: Smoother::new(IMPACT_PRESETS[0].values[15], 5.0, sr),
            voices: core::array::from_fn(ImpactVoice::new),
            voice_counter: 0,
            pitch_bend_semi: 0.0,
            rng: DetRng::new(0x149A_0003_57A1_0003),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 12.0),
            dc_r: SrDcBlocker::new(sr, 12.0),
            smash_l: Adaa1Tanh::new(),
            smash_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        if velocity <= 0.0 {
            return;
        }
        self.voice_counter += 1;
        let mut slot = None;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                slot = Some(i);
                break;
            }
        }
        let idx = slot.unwrap_or_else(|| {
            let mut oldest_i = 0;
            let mut oldest_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.age < oldest_age {
                    oldest_age = v.age;
                    oldest_i = i;
                }
            }
            oldest_i
        });
        self.voices[idx].trigger(note, velocity, self.voice_counter);
    }
}

impl SympInstrument for SympImpactEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.impact"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Impact"
    }
    fn category(&self) -> &'static str {
        "Cinematic"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &IMPACT_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < IMPACT_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < IMPACT_PARAM_COUNT {
            let c = IMPACT_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            if idx == 15 {
                self.gain_smooth.set_target(c);
            }
        }
    }
    fn preset_count(&self) -> usize {
        IMPACT_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(IMPACT_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: IMPACT_PRESETS[idx].name,
            category: IMPACT_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let idx = index.min(IMPACT_PRESET_COUNT - 1);
        self.params = IMPACT_PRESETS[idx].values;
        self.gain_smooth.reset(self.params[15]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.gain_smooth.set_time_ms(5.0, self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 12.0);
        self.dc_r.set_sample_rate(self.sr, 12.0);
    }
    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.voice_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.rng = DetRng::new(0x149A_0003_57A1_0003);
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.smash_l.clear();
        self.smash_r.clear();
        self.gain_smooth.reset(self.params[15]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let sr = self.sr;
        let inv_sr = 1.0 / sr;
        let mut ev_idx = 0usize;

        let sub_lvl = self.params[0];
        let sub_start = self.params[1];
        let sub_end = self.params[2];
        let sub_pitch_c = exp_coeff(self.params[3], sr);
        let sub_dec_c = exp_coeff(self.params[4], sr);
        let body_lvl = self.params[5];
        let material = self.params[6];
        let body_tune = self.params[7];
        let body_dec = self.params[8];
        let crack_lvl = self.params[9];
        let crack_tone = self.params[10];
        let shatter = self.params[11];
        let smash = self.params[12];
        let hall_mix = self.params[13];
        let hall_size = self.params[14];

        let exc_c = exp_coeff(0.0045 + (1.0 - material) * 0.004, sr);
        let crack_c = exp_coeff(0.018 + shatter * 0.14, sr);

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc, .. } => {
                        if cc == 120 || cc == 123 {
                            for v in &mut self.voices {
                                v.active = false;
                            }
                        }
                    }
                    _ => {}
                }
                ev_idx += 1;
            }

            let master_gain = self.gain_smooth.next();
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                v.time_s += inv_sr;
                // Gentle keyboard tracking (0.4x semitone scaling around C3 = 48)
                let note_ratio = semitones_ratio((v.note as f32 - 48.0) * 0.4 + self.pitch_bend_semi);

                // Layer 1: Seismic Sub-Bass Drop
                let sub_hz = ((sub_end + (sub_start - sub_end) * v.sub_pitch_env) * note_ratio)
                    .clamp(16.0, 400.0);
                v.sub_phase = wrap_phase(v.sub_phase + sub_hz * inv_sr);
                // Add subtle 2nd harmonic warmth during high-energy impact
                let sub_raw = (v.sub_phase * TAU).sin()
                    + 0.18 * v.sub_pitch_env * (v.sub_phase * 2.0 * TAU).sin();
                let sub_sig = sub_raw * v.sub_env * sub_lvl;
                v.sub_pitch_env *= 1.0 - sub_pitch_c;
                v.sub_env *= 1.0 - sub_dec_c;

                // Layer 2: Mid-Body Taiko / Anvil 6-Mode Modal Resonator
                let noise = self.rng.next_bipolar();
                let mallet_pulse = (v.exciter_env * (0.65 + 0.35 * noise)) * 2.2;
                v.exciter_env *= 1.0 - exc_c;

                let mut body_sig = 0.0_f32;
                let base_body = (body_tune * note_ratio).clamp(35.0, 1400.0);
                for m in 0..6 {
                    let ratio = TAIKO_MODES[m] + material * (ANVIL_MODES[m] - TAIKO_MODES[m]);
                    let mf = base_body * ratio;
                    if mf < sr * 0.42 {
                        // Higher modes decay faster on drums, ring longer on steel anvil
                        let mode_dec = body_dec
                            / (1.0 + (m as f32) * (0.65 - 0.45 * material));
                        body_sig += v.modes[m].process_modal(mallet_pulse, mf, mode_dec, sr)
                            * MODE_AMPS[m];
                    }
                }
                body_sig *= body_lvl * 0.42;

                // Layer 3: High Transient Metallic / Crack Shatter
                v.shatter_phase = wrap_phase(v.shatter_phase + (28.0 + shatter * 95.0) * inv_sr);
                let shatter_gate = if shatter > 0.05 {
                    let burst = ((v.shatter_phase * TAU).sin().abs()).powf(2.0);
                    (1.0 - shatter) + shatter * (0.35 + 1.15 * burst)
                } else {
                    1.0
                };
                let crack_noise = self.rng.next_bipolar() * v.crack_env * shatter_gate;
                let crack_sig = v.crack_svf.process(
                    crack_noise,
                    crack_tone,
                    1.2 + shatter * 2.4,
                    SvfMode::Bp12,
                    sr,
                ) * crack_lvl
                    * 1.45;
                v.crack_env *= 1.0 - crack_c;

                let voice_mono = (sub_sig + body_sig + crack_sig) * v.velocity;
                // Stereo spread slightly wider on crack/body, centered on sub
                let pan = v.pan;
                let gl = ((1.0 - pan) * 0.5).clamp(0.0, 1.0).sqrt();
                let gr = ((1.0 + pan) * 0.5).clamp(0.0, 1.0).sqrt();
                sum_l += sub_sig * v.velocity * 0.707 + (body_sig + crack_sig) * v.velocity * gl;
                sum_r += sub_sig * v.velocity * 0.707 + (body_sig + crack_sig) * v.velocity * gr;

                let max_time = self.params[4].max(body_dec) * 4.5 + 0.5;
                if v.time_s > max_time && v.sub_env < 1e-4 && v.crack_env < 1e-4 && voice_mono.abs() < 1e-5 {
                    v.active = false;
                }
            }

            // Master Bus Smash + Stereo Hall Tail
            let smash_gain = 1.0 + smash * 3.2;
            let dry_l = self.smash_l.process(sum_l * 0.62 * smash_gain);
            let dry_r = self.smash_r.process(sum_r * 0.62 * smash_gain);

            let (wet_l, wet_r) = self.reverb.process(dry_l, dry_r, hall_size, 0.36);
            let mix_l = (dry_l * (1.0 - hall_mix * 0.40) + wet_l * hall_mix * 0.85) * master_gain;
            let mix_r = (dry_r * (1.0 - hall_mix * 0.40) + wet_r * hall_mix * 0.85) * master_gain;

            out_l[i] = soft_limit(self.dc_l.process(mix_l));
            out_r[i] = soft_limit(self.dc_r.process(mix_r));
        }
    }
}

// ============================================================================
// ENGINE 4: SYMP WestCoast ("org.symp.westcoast") — Wavefolder + LPG + Microtonal
// ============================================================================

const WESTCOAST_PARAM_COUNT: usize = 18;
const WESTCOAST_PRESET_COUNT: usize = 12;

/// 6-Mode physical resonator ratios: Marimba/Wood bar vs Glass/Crystal bar.
const WOOD_MODES: [f32; 6] = [1.000, 2.756, 3.980, 5.404, 7.120, 8.933];
const GLASS_MODES: [f32; 6] = [1.000, 2.320, 4.250, 6.630, 9.380, 12.500];
const MODAL_WEIGHTS: [f32; 6] = [1.00, 0.62, 0.42, 0.28, 0.18, 0.12];

pub const WESTCOAST_PARAM_SPECS: [ParamSpec; WESTCOAST_PARAM_COUNT] = [
    ParamSpec::new(0, "Tuning Scale", "Tuning", 0.0, 11.0, 0.0, "Scale", true),
    ParamSpec::new(1, "Fold Amount", "Folder", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(2, "Fold Symmetry", "Folder", -1.0, 1.0, 0.12, "", false),
    ParamSpec::new(3, "FM Index", "FM", 0.0, 6.0, 1.20, "rad", false),
    ParamSpec::new(4, "FM Ratio", "FM", 0.5, 5.0, GOLDEN_RATIO, "x", false),
    ParamSpec::new(5, "FM Decay", "FM", 0.02, 3.0, 0.55, "s", false),
    ParamSpec::new(6, "Modal Mix", "Modal", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(7, "Modal Material", "Modal", 0.0, 1.0, 0.45, "Wd-Gls", false),
    ParamSpec::new(8, "Modal Decay", "Modal", 0.05, 4.0, 0.85, "s", false),
    ParamSpec::new(9, "LPG Mode", "LPG", 0.0, 2.0, 1.0, "LP/B/A", true),
    ParamSpec::new(10, "LPG Decay", "LPG", 0.03, 4.0, 0.52, "s", false),
    ParamSpec::new(11, "LPG Cutoff", "LPG", 120.0, 12000.0, 3600.0, "Hz", false),
    ParamSpec::new(12, "LPG Resonance", "LPG", 0.5, 6.0, 1.30, "Q", false),
    ParamSpec::new(13, "Strike Attack", "Env", 0.001, 1.5, 0.004, "s", false),
    ParamSpec::new(14, "Sustain Hold", "Env", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(15, "Stereo Spread", "Space", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(16, "Reverb Mix", "Space", 0.0, 1.0, 0.34, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.84, "", false),
];

struct WestCoastPreset {
    name: &'static str,
    category: &'static str,
    values: [f32; WESTCOAST_PARAM_COUNT],
}

const WESTCOAST_PRESETS: [WestCoastPreset; WESTCOAST_PRESET_COUNT] = [
    WestCoastPreset {
        name: "West Coast Fold Bass",
        category: "Bass",
        values: [0.0, 0.82, 0.24, 1.40, 1.00, 0.24, 0.12, 0.15, 0.30, 1.0, 0.34, 2800.0, 2.2, 0.002, 0.20, 0.35, 0.14, 0.86],
    },
    WestCoastPreset {
        name: "Vactrol Bongos",
        category: "Percussion",
        values: [0.0, 0.46, 0.08, 2.60, 1.414, 0.08, 0.55, 0.10, 0.28, 1.0, 0.16, 4400.0, 3.1, 0.001, 0.02, 0.58, 0.24, 0.86],
    },
    WestCoastPreset {
        name: "Golden Ratio Bells",
        category: "Bell",
        values: [0.0, 0.28, 0.00, 3.80, GOLDEN_RATIO, 1.45, 0.48, 0.92, 1.95, 1.0, 1.65, 8800.0, 1.1, 0.002, 0.12, 0.78, 0.46, 0.84],
    },
    WestCoastPreset {
        name: "Glass Marimba Modal",
        category: "Mallet",
        values: [0.0, 0.22, -0.05, 0.85, 2.00, 0.18, 0.85, 0.78, 1.15, 1.0, 0.58, 7200.0, 1.2, 0.001, 0.05, 0.72, 0.36, 0.85],
    },
    WestCoastPreset {
        name: "19-EDO Pluck",
        category: "Microtonal",
        values: [2.0, 0.68, 0.18, 1.65, 1.50, 0.30, 0.32, 0.40, 0.55, 1.0, 0.38, 4600.0, 1.8, 0.002, 0.10, 0.65, 0.32, 0.85],
    },
    WestCoastPreset {
        name: "31-EDO Shimmer",
        category: "Microtonal",
        values: [3.0, 0.52, -0.15, 2.40, GOLDEN_RATIO, 1.10, 0.52, 0.86, 1.60, 0.0, 1.25, 6400.0, 1.4, 0.080, 0.72, 0.88, 0.52, 0.84],
    },
    WestCoastPreset {
        name: "Bohlen-Pierce Drone",
        category: "Microtonal",
        values: [4.0, 0.74, 0.32, 2.10, 1.618, 1.80, 0.44, 0.65, 2.20, 0.0, 2.10, 3200.0, 2.0, 0.350, 0.86, 0.84, 0.58, 0.84],
    },
    WestCoastPreset {
        name: "Organic LPG Sequence",
        category: "Pluck",
        values: [0.0, 0.76, 0.16, 1.90, 2.00, 0.22, 0.28, 0.30, 0.45, 1.0, 0.26, 5200.0, 2.4, 0.001, 0.08, 0.62, 0.28, 0.86],
    },
    WestCoastPreset {
        name: "Hijaz Desert Pluck",
        category: "Microtonal",
        values: [6.0, 0.62, 0.28, 1.35, 1.50, 0.32, 0.42, 0.22, 0.68, 1.0, 0.44, 4800.0, 1.7, 0.002, 0.14, 0.68, 0.38, 0.85],
    },
    WestCoastPreset {
        name: "Pelog Gamelan Chimes",
        category: "Microtonal",
        values: [9.0, 0.36, 0.04, 3.20, GOLDEN_RATIO, 1.25, 0.76, 0.88, 1.85, 1.0, 1.35, 7800.0, 1.2, 0.001, 0.08, 0.82, 0.44, 0.84],
    },
    WestCoastPreset {
        name: "In-Sen Bamboo Glass",
        category: "Mallet",
        values: [8.0, 0.30, -0.10, 1.15, 2.00, 0.28, 0.82, 0.32, 0.92, 1.0, 0.62, 5600.0, 1.5, 0.002, 0.12, 0.74, 0.40, 0.85],
    },
    WestCoastPreset {
        name: "Just Intonation Harmonics",
        category: "Pad",
        values: [1.0, 0.58, 0.10, 1.45, 1.50, 1.40, 0.38, 0.70, 1.75, 2.0, 1.50, 6200.0, 1.1, 0.240, 0.84, 0.86, 0.48, 0.84],
    },
];

#[derive(Clone)]
struct WestCoastVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    carrier_phase: f32,
    mod_phase: f32,
    env: AdsrEnv,
    fm_env: f32,
    mallet_env: f32,
    folder: Wavefolder5Stage,
    modes: [TptResonator; 6],
    lpg: VactrolLpg,
    pan: f32,
}

impl WestCoastVoice {
    fn new(idx: usize) -> Self {
        let pan = ((idx as f32 / (WESTCOAST_VOICES - 1) as f32) * 2.0 - 1.0) * 0.85;
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            carrier_phase: 0.0,
            mod_phase: 0.0,
            env: AdsrEnv::new(),
            fm_env: 0.0,
            mallet_env: 0.0,
            folder: Wavefolder5Stage::new(),
            modes: [TptResonator::new(); 6],
            lpg: VactrolLpg::new(),
            pan,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.note = 60;
        self.velocity = 0.8;
        self.age = 0;
        self.carrier_phase = 0.0;
        self.mod_phase = 0.0;
        self.env.reset();
        self.fm_env = 0.0;
        self.mallet_env = 0.0;
        self.folder.clear();
        for m in &mut self.modes {
            m.clear();
        }
        self.lpg.clear();
    }

    fn trigger(&mut self, note: u8, velocity: f32, age: u64) {
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.fm_env = 1.0;
        self.mallet_env = 1.0;
        self.env.trigger();
    }
}

#[derive(Clone)]
pub struct SympWestCoastEngine {
    sr: f32,
    params: [f32; WESTCOAST_PARAM_COUNT],
    fold_smooth: Smoother,
    cutoff_smooth: Smoother,
    gain_smooth: Smoother,
    voices: [WestCoastVoice; WESTCOAST_VOICES],
    voice_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    rng: DetRng,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympWestCoastEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: WESTCOAST_PRESETS[0].values,
            fold_smooth: Smoother::new(WESTCOAST_PRESETS[0].values[1], 8.0, sr),
            cutoff_smooth: Smoother::new(WESTCOAST_PRESETS[0].values[11], 8.0, sr),
            gain_smooth: Smoother::new(WESTCOAST_PRESETS[0].values[17], 5.0, sr),
            voices: core::array::from_fn(WestCoastVoice::new),
            voice_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            rng: DetRng::new(0x1E57_C0A5_57A1_0004),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        if velocity <= 0.0 {
            self.note_off(note);
            return;
        }
        self.voice_counter += 1;
        let mut slot = None;
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                slot = Some(i);
                break;
            }
        }
        if slot.is_none() {
            for (i, v) in self.voices.iter().enumerate() {
                if !v.active {
                    slot = Some(i);
                    break;
                }
            }
        }
        let idx = slot.unwrap_or_else(|| {
            let mut oldest_i = 0;
            let mut oldest_age = u64::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.age < oldest_age {
                    oldest_age = v.age;
                    oldest_i = i;
                }
            }
            oldest_i
        });
        self.voices[idx].trigger(note, velocity, self.voice_counter);
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.env.release();
            }
        }
    }
}

impl SympInstrument for SympWestCoastEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.westcoast"
    }
    fn display_name(&self) -> &'static str {
        "SYMP WestCoast"
    }
    fn category(&self) -> &'static str {
        "Physical"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &WESTCOAST_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < WESTCOAST_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < WESTCOAST_PARAM_COUNT {
            let c = WESTCOAST_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            if idx == 1 {
                self.fold_smooth.set_target(c);
            } else if idx == 11 {
                self.cutoff_smooth.set_target(c);
            } else if idx == 17 {
                self.gain_smooth.set_target(c);
            }
        }
    }
    fn preset_count(&self) -> usize {
        WESTCOAST_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(WESTCOAST_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: WESTCOAST_PRESETS[idx].name,
            category: WESTCOAST_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let idx = index.min(WESTCOAST_PRESET_COUNT - 1);
        self.params = WESTCOAST_PRESETS[idx].values;
        self.fold_smooth.reset(self.params[1]);
        self.cutoff_smooth.reset(self.params[11]);
        self.gain_smooth.reset(self.params[17]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.fold_smooth.set_time_ms(8.0, self.sr);
        self.cutoff_smooth.set_time_ms(8.0, self.sr);
        self.gain_smooth.set_time_ms(5.0, self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 15.0);
        self.dc_r.set_sample_rate(self.sr, 15.0);
    }
    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.voice_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.rng = DetRng::new(0x1E57_C0A5_57A1_0004);
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.fold_smooth.reset(self.params[1]);
        self.cutoff_smooth.reset(self.params[11]);
        self.gain_smooth.reset(self.params[17]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let sr = self.sr;
        let inv_sr = 1.0 / sr;
        let mut ev_idx = 0usize;

        let scale_idx = self.params[0].round().clamp(0.0, 11.0) as u8;
        let fold_sym = self.params[2];
        let fm_index = self.params[3];
        let fm_ratio = self.params[4];
        let fm_dec_c = exp_coeff(self.params[5], sr);
        let modal_mix = self.params[6];
        let modal_mat = self.params[7];
        let modal_dec = self.params[8];
        let lpg_mode = self.params[9].round().clamp(0.0, 2.0) as u8;
        let lpg_dec = self.params[10];
        let lpg_res = self.params[12];
        let atk = self.params[13];
        let sus = self.params[14];
        let spread = self.params[15];
        let verb_mix = self.params[16];

        let mallet_c = exp_coeff(0.0035, sr);

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ControlChange { cc, value } => {
                        if cc == 1 {
                            self.mod_wheel = value.clamp(0.0, 1.0);
                        } else if cc == 120 || cc == 123 {
                            for v in &mut self.voices {
                                v.env.release();
                            }
                        }
                    }
                    SympEventKind::ChannelPressure { pressure } => {
                        self.mod_wheel = pressure.clamp(0.0, 1.0);
                    }
                    SympEventKind::ParamSet { .. } => {}
                    _ => {}
                }
                ev_idx += 1;
            }

            let fold_amt = (self.fold_smooth.next() + self.mod_wheel * 0.35).clamp(0.0, 1.0);
            let lpg_cut = self.cutoff_smooth.next();
            let master_gain = self.gain_smooth.next();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let env_val = v.env.process(atk, (lpg_dec * 0.65).max(0.04), sus, lpg_dec * 0.85, sr);
                if !v.env.is_active() && v.lpg.energy() < 1e-4 {
                    v.active = false;
                    continue;
                }

                // Microtonal pitch lookup from 12-scale table
                let freq = microtonal_note_to_hz(v.note, self.pitch_bend_semi, scale_idx);
                let dt_c = (freq * inv_sr).clamp(1e-6, 0.44);
                let dt_m = ((freq * fm_ratio) * inv_sr).clamp(1e-6, 0.44);

                // Golden-Ratio / Complex FM Oscillator
                let mod_sig = (v.mod_phase * TAU).sin();
                let cur_fm = fm_index * (0.25 + 0.75 * v.fm_env) * v.velocity;
                let osc_raw = (v.carrier_phase * TAU + mod_sig * cur_fm).sin();
                v.carrier_phase = wrap_phase(v.carrier_phase + dt_c);
                v.mod_phase = wrap_phase(v.mod_phase + dt_m);
                v.fm_env *= 1.0 - fm_dec_c;

                // 5-Stage West Coast Wavefolder
                let folded = v.folder.process(osc_raw, fold_amt * (0.35 + 0.65 * env_val), fold_sym);

                // 6-Mode Glass & Wood Modal Resonator
                let mallet_burst = v.mallet_env * (0.7 + 0.3 * self.rng.next_bipolar());
                v.mallet_env *= 1.0 - mallet_c;
                let modal_in = folded * 0.22 + mallet_burst * 1.35;
                let mut modal_sig = 0.0_f32;
                if modal_mix > 0.001 {
                    for m in 0..6 {
                        let ratio = WOOD_MODES[m] + modal_mat * (GLASS_MODES[m] - WOOD_MODES[m]);
                        let mf = freq * ratio;
                        if mf < sr * 0.42 {
                            let md = modal_dec / (1.0 + (m as f32) * (0.55 - 0.35 * modal_mat));
                            modal_sig += v.modes[m].process_modal(modal_in, mf, md, sr) * MODAL_WEIGHTS[m];
                        }
                    }
                    modal_sig *= 0.44;
                }

                let pre_lpg = folded * (1.0 - modal_mix * 0.65) + modal_sig * modal_mix;

                // Vactrol Low-Pass Gate (LPG)
                let lpg_cv = (env_val * v.velocity).clamp(0.0, 1.0);
                let voice_out = v.lpg.process(
                    pre_lpg,
                    lpg_cv,
                    lpg_dec,
                    lpg_cut,
                    lpg_res,
                    lpg_mode,
                    sr,
                );

                let pan = v.pan * spread;
                let gl = ((1.0 - pan) * 0.5).clamp(0.0, 1.0).sqrt();
                let gr = ((1.0 + pan) * 0.5).clamp(0.0, 1.0).sqrt();
                sum_l += voice_out * gl;
                sum_r += voice_out * gr;
            }

            let dry_l = sum_l * 0.48;
            let dry_r = sum_r * 0.48;
            let (wet_l, wet_r) = self.reverb.process(dry_l, dry_r, 0.72, 0.35);

            let mix_l = (dry_l * (1.0 - verb_mix * 0.40) + wet_l * verb_mix * 0.80) * master_gain;
            let mix_r = (dry_r * (1.0 - verb_mix * 0.40) + wet_r * verb_mix * 0.80) * master_gain;

            out_l[i] = soft_limit(self.dc_l.process(mix_l));
            out_r[i] = soft_limit(self.dc_r.process(mix_r));
        }
    }
}

// ============================================================================
// Unit Tests — Param Round-Trip, 48 Presets @ 48k/96k, Determinism, Trademarks
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{vec};
    use super::*;

    const FORBIDDEN_TRADEMARKS: &[&str] = &[
        "buchla",
        "moog",
        "roland",
        "yamaha",
        "korg",
        "oberheim",
        "prophet",
        "sequential",
        "fender",
        "rhodes",
        "wurlitzer",
        "hammond",
        "steinway",
        "stradivari",
        "kontakt",
        "omnisphere",
        "serum",
        "massive",
        "diva",
        "suzan",
        "chowning",
        "nodetool",
    ];

    fn check_trademarks(text: &str, context: &str) {
        let lower = text.to_ascii_lowercase();
        for &tm in FORBIDDEN_TRADEMARKS {
            assert!(
                !lower.contains(tm),
                "Forbidden trademark '{}' found in {}: '{}'",
                tm,
                context,
                text
            );
        }
    }

    fn verify_engine<E: SympInstrument>(mut engine: E, sr: f32) {
        check_trademarks(engine.instrument_id(), "instrument_id");
        check_trademarks(engine.display_name(), "display_name");
        check_trademarks(engine.category(), "category");

        // 1. Parameter round-trip + clamping verification
        let specs = engine.param_specs();
        assert!(specs.len() >= 14, "{} must have >= 14 params", engine.display_name());
        for spec in specs {
            check_trademarks(spec.name, "param name");
            check_trademarks(spec.group, "param group");

            let mid = if spec.is_stepped {
                ((spec.min + spec.max) * 0.5).round()
            } else {
                (spec.min + spec.max) * 0.5
            };
            engine.set_param(spec.id, mid);
            let got_mid = engine.get_param(spec.id);
            assert!(
                (got_mid - mid).abs() < 1e-4,
                "{} param {} mid round-trip failed: expected {}, got {}",
                engine.display_name(),
                spec.name,
                mid,
                got_mid
            );

            engine.set_param(spec.id, spec.min - 100.0);
            assert!(
                (engine.get_param(spec.id) - spec.min).abs() < 1e-4,
                "{} param {} min clamp failed",
                engine.display_name(),
                spec.name
            );

            engine.set_param(spec.id, spec.max + 100.0);
            assert!(
                (engine.get_param(spec.id) - spec.max).abs() < 1e-4,
                "{} param {} max clamp failed",
                engine.display_name(),
                spec.name
            );
        }

        // 2. Render all presets at `sr` and verify finite, bounded (<= 1.0), audible stereo
        let pcount = engine.preset_count();
        assert!(pcount >= 12, "{} must have >= 12 presets", engine.display_name());

        let block_len = if sr > 60_000.0 { 4096 } else { 2048 };
        let mut out_l = vec![0.0_f32; block_len];
        let mut out_r = vec![0.0_f32; block_len];

        let chord = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 57,
                    velocity: 0.90,
                },
            },
            SympEvent {
                sample_offset: 16,
                kind: SympEventKind::NoteOn {
                    note: 64,
                    velocity: 0.85,
                },
            },
            SympEvent {
                sample_offset: 32,
                kind: SympEventKind::NoteOn {
                    note: 69,
                    velocity: 0.82,
                },
            },
        ];

        for p in 0..pcount {
            let meta = engine.preset_meta(p);
            check_trademarks(meta.name, "preset name");
            check_trademarks(meta.category, "preset category");

            engine.reset();
            engine.load_preset(p);
            out_l.fill(0.0);
            out_r.fill(0.0);

            engine.process(&chord, &mut out_l, &mut out_r);
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for i in 0..block_len {
                let l = out_l[i];
                let r = out_r[i];
                assert!(
                    l.is_finite() && r.is_finite(),
                    "{} preset {} produced non-finite sample at sr={}",
                    engine.display_name(),
                    meta.name,
                    sr
                );
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
            }
            // Allow slow-attack presets a second block to bloom
            if energy < 1e-3 {
                engine.process(&[], &mut out_l, &mut out_r);
                for i in 0..block_len {
                    let l = out_l[i];
                    let r = out_r[i];
                    assert!(l.is_finite() && r.is_finite());
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }

            assert!(
                peak <= 1.0,
                "{} preset {} exceeded peak 1.0 (peak={}) at sr={}",
                engine.display_name(),
                meta.name,
                peak,
                sr
            );
            assert!(
                peak > 0.005 && energy > 1e-4,
                "{} preset {} was silent (peak={}, energy={}) at sr={}",
                engine.display_name(),
                meta.name,
                peak,
                energy,
                sr
            );
        }

        // 3. Bit-determinism across reset()
        let mut l1 = vec![0.0_f32; 1024];
        let mut r1 = vec![0.0_f32; 1024];
        let mut l2 = vec![0.0_f32; 1024];
        let mut r2 = vec![0.0_f32; 1024];

        engine.reset();
        engine.load_preset(0);
        engine.process(&chord, &mut l1, &mut r1);

        engine.reset();
        engine.load_preset(0);
        engine.process(&chord, &mut l2, &mut r2);

        for i in 0..1024 {
            assert_eq!(
                l1[i].to_bits(),
                l2[i].to_bits(),
                "{} L non-deterministic at sample {}",
                engine.display_name(),
                i
            );
            assert_eq!(
                r1[i].to_bits(),
                r2[i].to_bits(),
                "{} R non-deterministic at sample {}",
                engine.display_name(),
                i
            );
        }
    }

    #[test]
    fn test_choir_48k_and_96k() {
        verify_engine(SympChoirEngine::new(48_000.0), 48_000.0);
        verify_engine(SympChoirEngine::new(96_000.0), 96_000.0);
    }

    #[test]
    fn test_dread_48k_and_96k() {
        verify_engine(SympDreadEngine::new(48_000.0), 48_000.0);
        verify_engine(SympDreadEngine::new(96_000.0), 96_000.0);
    }

    #[test]
    fn test_impact_48k_and_96k() {
        verify_engine(SympImpactEngine::new(48_000.0), 48_000.0);
        verify_engine(SympImpactEngine::new(96_000.0), 96_000.0);
    }

    #[test]
    fn test_westcoast_48k_and_96k() {
        verify_engine(SympWestCoastEngine::new(48_000.0), 48_000.0);
        verify_engine(SympWestCoastEngine::new(96_000.0), 96_000.0);
    }

    #[test]
    fn test_microtonal_tuning_tables() {
        // Verify all 12 scales produce strictly finite, positive, monotonic-or-distinct pitches
        for scale in 0..12u8 {
            let f_c4 = microtonal_note_to_hz(60, 0.0, scale);
            let f_g4 = microtonal_note_to_hz(67, 0.0, scale);
            let f_c5 = microtonal_note_to_hz(72, 0.0, scale);
            assert!(f_c4.is_finite() && f_c4 > 200.0 && f_c4 < 300.0);
            assert!(f_g4.is_finite() && f_g4 > f_c4);
            assert!(f_c5.is_finite() && f_c5 > f_g4);
        }
        // Check Bohlen-Pierce 13 steps = 3:1 tritave
        let bp_c4 = microtonal_note_to_hz(60, 0.0, 4);
        let bp_tritave = microtonal_note_to_hz(73, 0.0, 4);
        assert!((bp_tritave / bp_c4 - 3.0).abs() < 1e-3);
        // Check 19-EDO 19 steps = 2:1 octave
        let edo19_c4 = microtonal_note_to_hz(60, 0.0, 2);
        let edo19_oct = microtonal_note_to_hz(79, 0.0, 2);
        assert!((edo19_oct / edo19_c4 - 2.0).abs() < 1e-3);
    }

    #[test]
    fn test_total_preset_and_param_counts() {
        let total_presets =
            CHOIR_PRESET_COUNT + DREAD_PRESET_COUNT + IMPACT_PRESET_COUNT + WESTCOAST_PRESET_COUNT;
        assert_eq!(total_presets, 48);
        assert_eq!(CHOIR_PARAM_COUNT, 18);
        assert_eq!(DREAD_PARAM_COUNT, 16);
        assert_eq!(IMPACT_PARAM_COUNT, 16);
        assert_eq!(WESTCOAST_PARAM_COUNT, 18);
    }
}
