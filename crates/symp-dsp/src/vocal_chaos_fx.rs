// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — Physical Vocal Tract, Chaotic Gutter Synth & Nonlinear Iron Inductor FX.
//!
//! Clean-room, `#![no_std]`-compatible, zero-external-dependency, zero-allocation (RT audio path),
//! zero-trademark implementations of [`symp_model::SympInstrument`] and [`symp_model::SympEffect`]:
//!
//! 1. [`SympVocalTractEngine`] (`"org.symp.vocal_tract"`) — 24-section Kelly-Lochbaum physical
//!    vocal-tract acoustic waveguide with Rosenberg glottal pulse exciter, open-glottis aspiration
//!    noise, 12-section nasal coupling branch (3-way admittance velum junction), interactive
//!    tongue position & diameter constriction, continuous tract-length scaling (Bass -> Soprano),
//!    and smooth 5-vowel morphing.
//! 2. [`SympGutterChaosEngine`] (`"org.symp.gutter_chaos"`) — Coupled chaotic Duffing oscillator
//!    (`x'' + delta*x' - alpha*x + beta*x^3 = gamma*F(t)`) driving and driven by a 16-band
//!    resonant TPT-SVF filterbank with MIDI pitch tracking, autonomous chaotic drone mode,
//!    organic wind-driven turbulence modulation, and unconditional hyperbolic stability bounds.
//! 3. [`SympIronInductor`] (`"org.symp.fx.iron_inductor"`) — Nonlinear ferromagnetic core
//!    hysteresis saturation (Jiles-Atherton B-H loop with overflow-safe Langevin function) paired
//!    with passive RLC low-boost/dip and high-air inductor EQ, optional 2x oversampling, and
//!    analog L/R component tolerance drift.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamSpec, PresetMeta, SympEffect, SympEvent, SympEventKind, SympInstrument,
};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

// ============================================================================
// Shared Clean-Room Utilities
// ============================================================================

#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

#[inline]
fn lp_coeff_hz(fc_hz: f32, sr: f32) -> f32 {
    let fc = fc_hz.clamp(5.0, sr * 0.45);
    (-TAU * fc / sr).exp().clamp(0.0, 0.99995)
}

#[inline]
fn env_coeff_ms(ms: f32, sr: f32) -> f32 {
    let samples = (ms.max(0.5) * 0.001 * sr).max(1.0);
    1.0 - (-1.0 / samples).exp()
}

/// Lightweight 2-axis organic wind/flow modulation generator (filtered correlated drift + eddy LFO).
#[derive(Debug, Clone, Copy)]
struct OrganicWindFlow {
    rng: DetRng,
    gust_lp: f32,
    gust_lp2: f32,
    eddy_phase: f32,
}

impl OrganicWindFlow {
    const fn new(seed: u64) -> Self {
        Self {
            rng: DetRng::new(seed),
            gust_lp: 0.0,
            gust_lp2: 0.0,
            eddy_phase: 0.0,
        }
    }

    fn reset(&mut self, seed: u64) {
        self.rng = DetRng::new(seed);
        self.gust_lp = 0.0;
        self.gust_lp2 = 0.0;
        self.eddy_phase = 0.0;
    }

    /// Returns two correlated smooth modulation signals in approximately `[-1.0, 1.0]`.
    #[inline]
    fn next(&mut self, rate_hz: f32, sr: f32) -> (f32, f32) {
        let r = rate_hz.clamp(0.08, 12.0);
        let a = lp_coeff_hz(r * 0.85, sr);
        let white = self.rng.next_bipolar();
        // Gain compensation for narrow lowpass bandwidth so output stays near unit variance
        let scale = (1.0 - a * a).max(1e-5).sqrt();
        let driven = white / scale.max(0.02);
        self.gust_lp = a * self.gust_lp + (1.0 - a) * driven;
        self.gust_lp2 = a * self.gust_lp2 + (1.0 - a) * self.gust_lp;

        self.eddy_phase += (r * 0.37) / sr;
        if self.eddy_phase >= 1.0 {
            self.eddy_phase -= 1.0;
        }
        let eddy = (self.eddy_phase * TAU).sin();

        let flow_a = (self.gust_lp2 * 0.75 + eddy * 0.35).tanh();
        let flow_b = ((self.gust_lp - self.gust_lp2) * 1.4 + (self.eddy_phase * TAU * 1.618).cos() * 0.3).tanh();
        (flow_a, flow_b)
    }
}

/// Compact stereo Schroeder/allpass diffuser for vocal & chaotic spatial bloom (zero heap alloc).
const DIFF_LEN_L: usize = 512;
const DIFF_LEN_R: usize = 512;
const DIFF_MASK: usize = 511;

#[derive(Clone)]
struct MicroStereoSpace {
    buf_l: [f32; DIFF_LEN_L],
    buf_r: [f32; DIFF_LEN_R],
    idx: usize,
    lp_l: f32,
    lp_r: f32,
    delay_l: usize,
    delay_r: usize,
}

impl MicroStereoSpace {
    fn new(sr: f32) -> Self {
        let mut s = Self {
            buf_l: [0.0; DIFF_LEN_L],
            buf_r: [0.0; DIFF_LEN_R],
            idx: 0,
            lp_l: 0.0,
            lp_r: 0.0,
            delay_l: 223,
            delay_r: 281,
        };
        s.set_sample_rate(sr);
        s
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let ratio = (sr / 48_000.0).clamp(0.4, 2.0);
        self.delay_l = ((223.0 * ratio) as usize).clamp(32, DIFF_LEN_L - 8);
        self.delay_r = ((281.0 * ratio) as usize).clamp(40, DIFF_LEN_R - 8);
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, mix: f32) -> (f32, f32) {
        let m = mix.clamp(0.0, 1.0);
        if m <= 1e-4 {
            return (in_l, in_r);
        }
        let rl = self.buf_l[self.idx.wrapping_sub(self.delay_l) & DIFF_MASK];
        let rr = self.buf_r[self.idx.wrapping_sub(self.delay_r) & DIFF_MASK];

        self.lp_l = 0.68 * self.lp_l + 0.32 * rr;
        self.lp_r = 0.68 * self.lp_r + 0.32 * rl;

        let fb = 0.42 + 0.36 * m;
        self.buf_l[self.idx] = (in_l + fb * self.lp_l).clamp(-4.0, 4.0);
        self.buf_r[self.idx] = (in_r - fb * self.lp_r).clamp(-4.0, 4.0);
        self.idx = (self.idx + 1) & DIFF_MASK;

        let out_l = in_l * (1.0 - 0.35 * m) + rl * 0.55 * m;
        let out_r = in_r * (1.0 - 0.35 * m) + rr * 0.55 * m;
        (out_l, out_r)
    }
}

// ============================================================================
// 1. SYMP VocalTract — 24-Section Kelly-Lochbaum Physical Vocal-Tract Synth
// ============================================================================

pub const VOCAL_TRACT_SECTIONS: usize = 24;
pub const VOCAL_NASAL_SECTIONS: usize = 12;
const VOCAL_VELUM_INDEX: usize = 10;
const VOCAL_MAX_VOICES: usize = 6;

pub const VOCAL_TRACT_PARAM_COUNT: usize = 16;
pub const VOCAL_TRACT_PRESET_COUNT: usize = 12;

pub const VOCAL_TRACT_PARAM_SPECS: [ParamSpec; VOCAL_TRACT_PARAM_COUNT] = [
    ParamSpec::new(0, "Vowel Morph", "Tract", 0.0, 4.0, 0.0, "", false),
    ParamSpec::new(1, "Tongue Position", "Tract", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(2, "Tongue Diameter", "Tract", 0.15, 2.6, 1.55, "cm", false),
    ParamSpec::new(3, "Tract Length", "Tract", 0.68, 1.32, 1.0, "x", false),
    ParamSpec::new(4, "Velum Nasal", "Tract", 0.0, 1.0, 0.12, "", false),
    ParamSpec::new(5, "Lip Rounding", "Tract", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(6, "Glottal Tenseness", "Glottis", 0.05, 0.95, 0.62, "", false),
    ParamSpec::new(7, "Aspiration Breath", "Glottis", 0.0, 1.0, 0.14, "", false),
    ParamSpec::new(8, "Vibrato Depth", "Expr", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(9, "Vibrato Rate", "Expr", 2.0, 9.0, 5.4, "Hz", false),
    ParamSpec::new(10, "Attack", "Env", 2.0, 800.0, 35.0, "ms", false),
    ParamSpec::new(11, "Release", "Env", 10.0, 2200.0, 240.0, "ms", false),
    ParamSpec::new(12, "Portamento", "Expr", 0.0, 250.0, 18.0, "ms", false),
    ParamSpec::new(13, "Choir Detune", "Space", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(14, "Space Mix", "Space", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(15, "Master Gain", "Out", 0.0, 1.0, 0.80, "", false),
];

/// Five cardinal vowel cross-sectional diameter profiles (in cm) across 24 tract sections
/// from glottis (0) to lips (23).
const VOWEL_DIAMETERS: [[f32; VOCAL_TRACT_SECTIONS]; 5] = [
    // 0: Ah (/a/) — narrow pharynx, wide oral front
    [
        0.60, 0.65, 0.72, 0.80, 0.85, 0.82, 0.78, 0.85, 1.05, 1.35, 1.70, 2.05,
        2.30, 2.45, 2.55, 2.60, 2.62, 2.58, 2.50, 2.42, 2.35, 2.30, 2.25, 2.20,
    ],
    // 1: Ee (/e/) — medium pharynx, raised mid-front palate
    [
        0.65, 0.85, 1.15, 1.45, 1.70, 1.85, 1.90, 1.85, 1.70, 1.50, 1.28, 1.08,
        0.95, 0.90, 0.92, 1.00, 1.12, 1.25, 1.40, 1.55, 1.65, 1.72, 1.75, 1.78,
    ],
    // 2: Ii (/i/) — wide pharynx, tight palatal constriction
    [
        0.70, 1.05, 1.45, 1.85, 2.15, 2.30, 2.35, 2.25, 2.00, 1.65, 1.25, 0.90,
        0.65, 0.52, 0.48, 0.52, 0.62, 0.78, 0.98, 1.18, 1.32, 1.42, 1.48, 1.50,
    ],
    // 3: Oh (/o/) — constricted back pharynx, rounded lips
    [
        0.62, 0.75, 0.90, 0.95, 0.88, 0.78, 0.72, 0.76, 0.92, 1.20, 1.55, 1.90,
        2.15, 2.28, 2.32, 2.25, 2.10, 1.88, 1.60, 1.32, 1.08, 0.92, 0.85, 0.82,
    ],
    // 4: Oo (/u/) — wide pharynx, velar constriction, tightly rounded lips
    [
        0.68, 0.95, 1.35, 1.68, 1.85, 1.75, 1.45, 1.10, 0.82, 0.68, 0.65, 0.78,
        1.05, 1.42, 1.78, 2.02, 2.12, 2.00, 1.72, 1.35, 1.00, 0.76, 0.62, 0.55,
    ],
];

/// Anatomical 12-section nasal cavity diameters (velum to nostrils, cm).
const NASAL_DIAMETERS: [f32; VOCAL_NASAL_SECTIONS] = [
    1.10, 1.35, 1.55, 1.70, 1.75, 1.70, 1.60, 1.45, 1.30, 1.15, 0.98, 0.82,
];

#[derive(Debug, Clone, Copy)]
pub struct VocalTractPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; VOCAL_TRACT_PARAM_COUNT],
}

pub const VOCAL_TRACT_PRESETS: [VocalTractPreset; VOCAL_TRACT_PRESET_COUNT] = [
    VocalTractPreset {
        name: "Warm Soprano Ah",
        category: "Solo",
        params: [0.05, 0.45, 1.65, 0.80, 0.08, 0.22, 0.66, 0.12, 0.34, 5.6, 45.0, 280.0, 22.0, 0.14, 0.28, 0.82],
    },
    VocalTractPreset {
        name: "Deep Bass Ooh",
        category: "Solo",
        params: [3.85, 0.34, 1.45, 1.28, 0.14, 0.78, 0.58, 0.10, 0.20, 4.6, 55.0, 340.0, 25.0, 0.12, 0.26, 0.84],
    },
    VocalTractPreset {
        name: "Tuvan Throat Overtones",
        category: "World",
        params: [1.85, 0.68, 0.42, 1.12, 0.24, 0.40, 0.90, 0.08, 0.08, 4.2, 28.0, 220.0, 12.0, 0.06, 0.22, 0.80],
    },
    VocalTractPreset {
        name: "Whispering Tract",
        category: "Texture",
        params: [1.20, 0.55, 1.35, 0.94, 0.18, 0.35, 0.10, 0.92, 0.12, 5.0, 70.0, 380.0, 30.0, 0.22, 0.40, 0.88],
    },
    VocalTractPreset {
        name: "Choir Cathedral",
        category: "Choir",
        params: [0.35, 0.46, 1.85, 0.96, 0.12, 0.42, 0.54, 0.18, 0.28, 5.2, 180.0, 750.0, 40.0, 0.68, 0.65, 0.82],
    },
    VocalTractPreset {
        name: "Nasal Reedy Voice",
        category: "Lead",
        params: [1.45, 0.62, 0.92, 0.88, 0.88, 0.18, 0.82, 0.10, 0.24, 6.2, 16.0, 180.0, 10.0, 0.10, 0.18, 0.80],
    },
    VocalTractPreset {
        name: "Synthetic Opera",
        category: "Solo",
        params: [0.18, 0.42, 1.75, 0.84, 0.10, 0.30, 0.78, 0.09, 0.56, 6.0, 65.0, 380.0, 35.0, 0.22, 0.48, 0.82],
    },
    VocalTractPreset {
        name: "Vowel Morph Pad",
        category: "Pad",
        params: [2.40, 0.52, 1.30, 1.04, 0.32, 0.55, 0.44, 0.28, 0.22, 4.4, 340.0, 1200.0, 80.0, 0.58, 0.62, 0.82],
    },
    VocalTractPreset {
        name: "Baritone Chant",
        category: "Choir",
        params: [2.95, 0.38, 1.60, 1.18, 0.16, 0.62, 0.64, 0.12, 0.16, 4.8, 110.0, 520.0, 28.0, 0.42, 0.52, 0.84],
    },
    VocalTractPreset {
        name: "Breathy Alto Ee",
        category: "Solo",
        params: [1.05, 0.58, 1.18, 0.92, 0.14, 0.20, 0.38, 0.46, 0.26, 5.1, 60.0, 320.0, 20.0, 0.16, 0.32, 0.84],
    },
    VocalTractPreset {
        name: "Formant Drone",
        category: "Drone",
        params: [2.10, 0.74, 0.58, 1.22, 0.42, 0.50, 0.76, 0.15, 0.10, 3.6, 420.0, 1400.0, 95.0, 0.48, 0.55, 0.80],
    },
    VocalTractPreset {
        name: "Cybernetic Soprano",
        category: "Lead",
        params: [1.95, 0.72, 0.75, 0.72, 0.28, 0.12, 0.92, 0.06, 0.14, 7.2, 10.0, 150.0, 8.0, 0.32, 0.30, 0.78],
    },
];

#[derive(Clone)]
struct VocalVoice {
    active: bool,
    gate: bool,
    note: u8,
    age: u64,
    velocity: f32,
    env: f32,
    freq_hz: f32,
    target_freq_hz: f32,
    glottal_phase: f32,
    prev_glottal: f32,
    vib_phase: f32,
    pan_l: f32,
    pan_r: f32,
    detune_ratio: f32,
    // 24-section Kelly-Lochbaum vocal tract state
    r_wave: [f32; VOCAL_TRACT_SECTIONS],
    l_wave: [f32; VOCAL_TRACT_SECTIONS],
    diameters: [f32; VOCAL_TRACT_SECTIONS],
    // 12-section nasal coupling branch state
    nr_wave: [f32; VOCAL_NASAL_SECTIONS],
    nl_wave: [f32; VOCAL_NASAL_SECTIONS],
    // Fractional waveguide accumulator for Bass -> Soprano tract length scaling
    wg_accum: f32,
    wg_prev_out: f32,
    wg_curr_out: f32,
    lip_prev: f32,
    asp_svf: CytomicSvf,
    dc_block: SrDcBlocker,
    rng: DetRng,
    jitter_lp: f32,
}

impl VocalVoice {
    fn new(sr: f32, voice_idx: usize) -> Self {
        let pan = if VOCAL_MAX_VOICES <= 1 {
            0.0
        } else {
            (voice_idx as f32 / (VOCAL_MAX_VOICES - 1) as f32) * 2.0 - 1.0
        };
        let angle = (pan * 0.35 + 0.5) * core::f32::consts::FRAC_PI_2;
        Self {
            active: false,
            gate: false,
            note: 60,
            age: 0,
            velocity: 0.8,
            env: 0.0,
            freq_hz: 261.63,
            target_freq_hz: 261.63,
            glottal_phase: 0.0,
            prev_glottal: 0.0,
            vib_phase: (voice_idx as f32) * 0.17,
            pan_l: angle.cos(),
            pan_r: angle.sin(),
            detune_ratio: if voice_idx % 2 == 0 { 1.0 } else { -1.0 } * (0.35 + 0.18 * voice_idx as f32),
            r_wave: [0.0; VOCAL_TRACT_SECTIONS],
            l_wave: [0.0; VOCAL_TRACT_SECTIONS],
            diameters: VOWEL_DIAMETERS[0],
            nr_wave: [0.0; VOCAL_NASAL_SECTIONS],
            nl_wave: [0.0; VOCAL_NASAL_SECTIONS],
            wg_accum: 0.0,
            wg_prev_out: 0.0,
            wg_curr_out: 0.0,
            lip_prev: 0.0,
            asp_svf: CytomicSvf::new(),
            dc_block: SrDcBlocker::new(sr, 22.0),
            rng: DetRng::new(0x564F_4341_4C00 + voice_idx as u64 * 0x9E37),
            jitter_lp: 0.0,
        }
    }

    fn reset(&mut self, sr: f32) {
        self.active = false;
        self.gate = false;
        self.env = 0.0;
        self.glottal_phase = 0.0;
        self.prev_glottal = 0.0;
        self.r_wave.fill(0.0);
        self.l_wave.fill(0.0);
        self.nr_wave.fill(0.0);
        self.nl_wave.fill(0.0);
        self.wg_accum = 0.0;
        self.wg_prev_out = 0.0;
        self.wg_curr_out = 0.0;
        self.lip_prev = 0.0;
        self.asp_svf.clear();
        self.dc_block.set_sample_rate(sr, 22.0);
        self.dc_block.clear();
        self.jitter_lp = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64, legato_glide: bool) {
        let hz = midi_note_to_hz(note as f32);
        if !self.active || !legato_glide {
            self.freq_hz = hz;
        }
        self.target_freq_hz = hz;
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.gate = true;
        self.active = true;
    }

    /// Rosenberg glottal pulse flow + open-glottis modulated aspiration noise.
    #[inline]
    fn next_glottal_exciter(&mut self, freq_hz: f32, tenseness: f32, aspiration: f32, sr: f32) -> f32 {
        let dt = (freq_hz / sr).clamp(1e-5, 0.45);
        self.glottal_phase += dt;
        if self.glottal_phase >= 1.0 {
            self.glottal_phase -= 1.0;
        }

        let t = tenseness.clamp(0.05, 0.95);
        // Open quotient narrows with higher tenseness (pressed voice) and widens for breathy voice
        let oq = (0.84 - 0.44 * t).clamp(0.32, 0.88);
        let tp = oq * (0.68 - 0.14 * t);
        let te = oq;

        let p = self.glottal_phase;
        let flow = if p < tp {
            0.5 * (1.0 - (PI * p / tp.max(1e-4)).cos())
        } else if p < te {
            let u = (p - tp) / (te - tp).max(1e-4);
            (0.5 * PI * u).cos()
        } else {
            0.0
        };

        // Differentiated glottal flow produces realistic -12 dB/oct to -6 dB/oct source spectrum
        let deriv = (flow - self.prev_glottal) * (sr / 48_000.0).max(0.25) * 14.0;
        self.prev_glottal = flow;

        // Blend flow body + derivative according to tenseness
        let voice_src = (0.45 * (flow - 0.25) + (0.65 + 1.15 * t) * deriv) * (0.30 + 0.85 * t);

        // Band-limited aspiration turbulence modulated by glottal opening
        let white = self.rng.next_bipolar();
        let filt_noise = self.asp_svf.process(white, 1600.0 + 1800.0 * t, 0.85, SvfMode::Bp12, sr);
        let breath = filt_noise * aspiration * (0.38 + 0.62 * flow) * 3.2;

        (voice_src + breath).clamp(-3.5, 3.5)
    }

    /// Advances the 24-section Kelly-Lochbaum vocal tract + 12-section nasal cavity by 1 waveguide tick.
    #[inline]
    fn step_waveguide(&mut self, glottal_in: f32, velum: f32) -> f32 {
        const WALL_LOSS: f32 = 0.994;
        const R_GLOTTIS: f32 = 0.72;
        const R_LIP: f32 = -0.84;
        const R_NOSTRIL: f32 = -0.82;

        let mut next_r = [0.0_f32; VOCAL_TRACT_SECTIONS];
        let mut next_l = [0.0_f32; VOCAL_TRACT_SECTIONS];
        let mut next_nr = [0.0_f32; VOCAL_NASAL_SECTIONS];
        let mut next_nl = [0.0_f32; VOCAL_NASAL_SECTIONS];

        // Glottis boundary (section 0)
        next_r[0] = (glottal_in + R_GLOTTIS * self.l_wave[0]) * WALL_LOSS;

        // Oral/pharyngeal 2-way Kelly-Lochbaum junctions
        for i in 0..(VOCAL_TRACT_SECTIONS - 1) {
            if i == VOCAL_VELUM_INDEX - 1 {
                // Handled by exact 3-way admittance velum junction below
                continue;
            }
            let a0 = (self.diameters[i] * self.diameters[i]).max(0.02);
            let a1 = (self.diameters[i + 1] * self.diameters[i + 1]).max(0.02);
            let k = ((a0 - a1) / (a0 + a1)).clamp(-0.975, 0.975);
            let w = k * (self.r_wave[i] - self.l_wave[i + 1]);
            next_r[i + 1] = (self.r_wave[i] + w) * WALL_LOSS;
            next_l[i] = (self.l_wave[i + 1] + w) * WALL_LOSS;
        }

        // Exact 3-way admittance junction at the velum (pharynx <-> oral <-> nasal)
        let k_vel = VOCAL_VELUM_INDEX;
        let a_pharynx = (self.diameters[k_vel - 1] * self.diameters[k_vel - 1]).max(0.02);
        let a_oral = (self.diameters[k_vel] * self.diameters[k_vel]).max(0.02);
        let a_velum = (velum * velum * 1.85).clamp(0.0, 2.2);
        let a_sum = (a_pharynx + a_oral + a_velum).max(0.02);

        let pj = 2.0
            * (a_pharynx * self.r_wave[k_vel - 1]
                + a_oral * self.l_wave[k_vel]
                + a_velum * self.nl_wave[0])
            / a_sum;
        next_l[k_vel - 1] = (pj - self.r_wave[k_vel - 1]) * WALL_LOSS;
        next_r[k_vel] = (pj - self.l_wave[k_vel]) * WALL_LOSS;
        next_nr[0] = (pj - self.nl_wave[0]) * WALL_LOSS;

        // 12-section nasal cavity waveguide
        for i in 0..(VOCAL_NASAL_SECTIONS - 1) {
            let a0 = NASAL_DIAMETERS[i] * NASAL_DIAMETERS[i];
            let a1 = NASAL_DIAMETERS[i + 1] * NASAL_DIAMETERS[i + 1];
            let k = ((a0 - a1) / (a0 + a1)).clamp(-0.95, 0.95);
            let w = k * (self.nr_wave[i] - self.nl_wave[i + 1]);
            next_nr[i + 1] = (self.nr_wave[i] + w) * 0.992;
            next_nl[i] = (self.nl_wave[i + 1] + w) * 0.992;
        }

        // Lip and nostril open-end radiation boundaries (energy-normalized by opening diameter)
        let lip_end = VOCAL_TRACT_SECTIONS - 1;
        next_l[lip_end] = R_LIP * self.r_wave[lip_end] * WALL_LOSS;
        let nose_end = VOCAL_NASAL_SECTIONS - 1;
        next_nl[nose_end] = R_NOSTRIL * self.nr_wave[nose_end] * 0.992;

        let lip_rad = (1.0 + R_LIP) * self.r_wave[lip_end] * self.diameters[lip_end].max(0.65);
        let nose_rad = (1.0 + R_NOSTRIL) * self.nr_wave[nose_end] * velum * NASAL_DIAMETERS[nose_end];

        self.r_wave = next_r;
        self.l_wave = next_l;
        self.nr_wave = next_nr;
        self.nl_wave = next_nl;

        // First-order lip radiation filter (+6 dB/oct brightening at mouth opening)
        let raw_out = (lip_rad + 0.75 * nose_rad) * 11.0;
        let radiated = raw_out - 0.55 * self.lip_prev;
        self.lip_prev = raw_out;
        radiated
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn render_sample(
        &mut self,
        target_diameters: &[f32; VOCAL_TRACT_SECTIONS],
        tract_length: f32,
        velum: f32,
        tenseness: f32,
        aspiration: f32,
        vib_depth: f32,
        vib_rate: f32,
        attack_coeff: f32,
        release_coeff: f32,
        porta_coeff: f32,
        choir_detune: f32,
        pitch_bend_ratio: f32,
        breath_mod: f32,
        sr: f32,
    ) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }

        // Envelope
        if self.gate {
            self.env += attack_coeff * (1.0 - self.env);
        } else {
            self.env += release_coeff * (0.0 - self.env);
            if self.env < 1e-4 {
                self.env = 0.0;
                self.active = false;
                return (0.0, 0.0);
            }
        }

        // Smooth portamento + vibrato + subtle organic vocal jitter
        self.freq_hz += porta_coeff * (self.target_freq_hz - self.freq_hz);
        self.vib_phase += vib_rate / sr;
        if self.vib_phase >= 1.0 {
            self.vib_phase -= 1.0;
        }
        let vib = (self.vib_phase * TAU).sin() * vib_depth * 0.032; // up to ~±55 cents
        let j_a = lp_coeff_hz(14.0, sr);
        self.jitter_lp = j_a * self.jitter_lp + (1.0 - j_a) * self.rng.next_bipolar();
        let jitter = self.jitter_lp * 0.0045;
        let detune_semi = self.detune_ratio * choir_detune * 0.22;
        let detune_mul = 2.0_f32.powf(detune_semi / 12.0);
        let f0 = (self.freq_hz * pitch_bend_ratio * detune_mul * (1.0 + vib + jitter + breath_mod * 0.003))
            .clamp(32.0, sr * 0.22);

        // Smooth cross-sectional diameters (click-free vowel morphing & tongue articulation)
        let d_coeff = env_coeff_ms(8.0, sr);
        for i in 0..VOCAL_TRACT_SECTIONS {
            self.diameters[i] += d_coeff * (target_diameters[i] - self.diameters[i]);
        }

        // Glottal excitation
        let exc = self.next_glottal_exciter(f0, tenseness, aspiration, sr) * self.velocity;

        // Fractional-rate waveguide stepping for continuous Bass -> Soprano tract length scaling
        // Neutral 17.5 cm tract (tract_length == 1.0) ticks at 48 kHz -> F1 = 48000 / (4 * 24) = 500 Hz.
        let wg_rate_hz = 48_000.0 / tract_length.clamp(0.68, 1.32);
        let step_inc = (wg_rate_hz / sr).clamp(0.25, 2.5);
        self.wg_accum += step_inc;
        let mut ticks = 0;
        while self.wg_accum >= 1.0 && ticks < 4 {
            self.wg_accum -= 1.0;
            self.wg_prev_out = self.wg_curr_out;
            self.wg_curr_out = self.step_waveguide(exc, velum);
            ticks += 1;
        }
        let frac = self.wg_accum.clamp(0.0, 1.0);
        let wg_out = self.wg_prev_out + frac * (self.wg_curr_out - self.wg_prev_out);
        let clean = self.dc_block.process(wg_out) * self.env;

        (clean * self.pan_l, clean * self.pan_r)
    }
}

/// 24-section Kelly-Lochbaum Physical Vocal-Tract Synthesizer (`"org.symp.vocal_tract"`).
pub struct SympVocalTractEngine {
    sample_rate: f32,
    params: [f32; VOCAL_TRACT_PARAM_COUNT],
    smoothers: [Smoother; VOCAL_TRACT_PARAM_COUNT],
    voices: [VocalVoice; VOCAL_MAX_VOICES],
    voice_age_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    wind: OrganicWindFlow,
    space: MicroStereoSpace,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympVocalTractEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0; VOCAL_TRACT_PARAM_COUNT];
        let mut smoothers = [Smoother::new(0.0, 12.0, sr); VOCAL_TRACT_PARAM_COUNT];
        for i in 0..VOCAL_TRACT_PARAM_COUNT {
            params[i] = VOCAL_TRACT_PARAM_SPECS[i].default;
            smoothers[i] = Smoother::new(params[i], 12.0, sr);
        }
        let voices = [
            VocalVoice::new(sr, 0),
            VocalVoice::new(sr, 1),
            VocalVoice::new(sr, 2),
            VocalVoice::new(sr, 3),
            VocalVoice::new(sr, 4),
            VocalVoice::new(sr, 5),
        ];
        let mut eng = Self {
            sample_rate: sr,
            params,
            smoothers,
            voices,
            voice_age_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            wind: OrganicWindFlow::new(0x564F_435F_5749_4E44),
            space: MicroStereoSpace::new(sr),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        eng.load_preset(0);
        eng
    }

    fn compute_target_diameters(
        vowel_morph: f32,
        tongue_pos: f32,
        tongue_diam: f32,
        lip_rounding: f32,
    ) -> [f32; VOCAL_TRACT_SECTIONS] {
        let vm = vowel_morph.clamp(0.0, 4.0);
        let idx0 = (vm.floor() as usize).min(4);
        let idx1 = (idx0 + 1).min(4);
        let frac = vm - idx0 as f32;

        let mut d = [1.5_f32; VOCAL_TRACT_SECTIONS];
        for i in 0..VOCAL_TRACT_SECTIONS {
            d[i] = VOWEL_DIAMETERS[idx0][i] * (1.0 - frac) + VOWEL_DIAMETERS[idx1][i] * frac;
        }

        // Interactive tongue constriction (Gaussian blend over pharyngeal -> alveolar region [5..20])
        let center = 5.0 + tongue_pos.clamp(0.0, 1.0) * 14.5;
        let width = 3.2_f32;
        let target_td = tongue_diam.clamp(0.15, 2.6);
        for (i, diam) in d.iter_mut().enumerate().take(21).skip(3) {
            let dist = (i as f32 - center) / width;
            let influence = (-0.5 * dist * dist).exp() * 0.78;
            *diam = *diam * (1.0 - influence) + target_td * influence;
        }

        // Lip rounding constricts final 3 sections
        let lip_scale = 1.0 - 0.58 * lip_rounding.clamp(0.0, 1.0);
        d[21] *= 0.5 + 0.5 * lip_scale;
        d[22] *= 0.25 + 0.75 * lip_scale;
        d[23] *= lip_scale;

        for diam in &mut d {
            *diam = diam.clamp(0.14, 3.0);
        }
        d
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_age_counter = self.voice_age_counter.wrapping_add(1);
                let age = self.voice_age_counter;
                let legato = self.voices.iter().any(|v| v.gate);
                // Reuse inactive voice, or steal oldest voice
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
                self.voices[idx].note_on(note, velocity, age, legato && self.params[12] > 1.0);
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.gate && v.note == note {
                        v.gate = false;
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc: 1, value } => {
                self.mod_wheel = value.clamp(0.0, 1.0);
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = pressure.clamp(0.0, 1.0);
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympVocalTractEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.vocal_tract"
    }

    fn display_name(&self) -> &'static str {
        "SYMP VocalTract"
    }

    fn category(&self) -> &'static str {
        "Synth"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &VOCAL_TRACT_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < VOCAL_TRACT_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < VOCAL_TRACT_PARAM_COUNT {
            let v = VOCAL_TRACT_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smoothers[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        VOCAL_TRACT_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(VOCAL_TRACT_PRESET_COUNT - 1);
        let p = &VOCAL_TRACT_PRESETS[i];
        PresetMeta {
            index: i,
            name: p.name,
            category: p.category,
            author: "SYMP Physical Lab",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let i = index.min(VOCAL_TRACT_PRESET_COUNT - 1);
        let p = &VOCAL_TRACT_PRESETS[i];
        for k in 0..VOCAL_TRACT_PARAM_COUNT {
            let v = VOCAL_TRACT_PARAM_SPECS[k].clamp(p.params[k]);
            self.params[k] = v;
            self.smoothers[k].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8000.0);
        for s in &mut self.smoothers {
            s.set_time_ms(12.0, self.sample_rate);
        }
        for v in &mut self.voices {
            v.dc_block.set_sample_rate(self.sample_rate, 22.0);
        }
        self.space.set_sample_rate(self.sample_rate);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset(self.sample_rate);
        }
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.wind.reset(0x564F_435F_5749_4E44);
        self.space.clear();
        self.sat_l.clear();
        self.sat_r.clear();
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0;
        let sr = self.sample_rate;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let vowel_morph = self.smoothers[0].next();
            let tongue_pos = self.smoothers[1].next();
            let tongue_diam = self.smoothers[2].next();
            let tract_length = self.smoothers[3].next();
            let velum = self.smoothers[4].next();
            let lip_rounding = self.smoothers[5].next();
            let tenseness = self.smoothers[6].next();
            let aspiration = self.smoothers[7].next();
            let vib_depth = (self.smoothers[8].next() + self.mod_wheel * 0.45).clamp(0.0, 1.0);
            let vib_rate = self.smoothers[9].next();
            let attack_ms = self.smoothers[10].next();
            let release_ms = self.smoothers[11].next();
            let porta_ms = self.smoothers[12].next();
            let choir_detune = self.smoothers[13].next();
            let space_mix = self.smoothers[14].next();
            let master_gain = self.smoothers[15].next();

            let attack_coeff = env_coeff_ms(attack_ms, sr);
            let release_coeff = env_coeff_ms(release_ms, sr);
            let porta_coeff = if porta_ms <= 0.5 { 1.0 } else { env_coeff_ms(porta_ms, sr) };
            let pb_ratio = 2.0_f32.powf(self.pitch_bend_semi / 12.0);
            let (wind_a, _) = self.wind.next(0.65, sr);

            let target_diam = Self::compute_target_diameters(
                (vowel_morph + wind_a * 0.06).clamp(0.0, 4.0),
                tongue_pos,
                tongue_diam,
                lip_rounding,
            );

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            for v in &mut self.voices {
                let (vl, vr) = v.render_sample(
                    &target_diam,
                    tract_length,
                    velum,
                    tenseness,
                    aspiration,
                    vib_depth,
                    vib_rate,
                    attack_coeff,
                    release_coeff,
                    porta_coeff,
                    choir_detune,
                    pb_ratio,
                    wind_a,
                    sr,
                );
                sum_l += vl;
                sum_r += vr;
            }

            let (sp_l, sp_r) = self.space.process(sum_l * 0.58, sum_r * 0.58, space_mix);
            let driven_l = self.sat_l.process(sp_l * master_gain * 1.15);
            let driven_r = self.sat_r.process(sp_r * master_gain * 1.15);

            out_l[s] = soft_limit(driven_l);
            out_r[s] = soft_limit(driven_r);
        }
    }
}

// ============================================================================
// 2. SYMP GutterChaos — Duffing Chaotic Oscillator + 16-Band Filterbank
// ============================================================================

pub const GUTTER_BAND_COUNT: usize = 16;
pub const GUTTER_CHAOS_PARAM_COUNT: usize = 16;
pub const GUTTER_CHAOS_PRESET_COUNT: usize = 12;

pub const GUTTER_CHAOS_PARAM_SPECS: [ParamSpec; GUTTER_CHAOS_PARAM_COUNT] = [
    ParamSpec::new(0, "Coupling Gain", "Chaos", 0.05, 4.0, 1.35, "", false),
    ParamSpec::new(1, "Duffing Damping", "Chaos", 0.04, 1.5, 0.24, "", false),
    ParamSpec::new(2, "Duffing Omega", "Chaos", 0.2, 4.5, 1.45, "", false),
    ParamSpec::new(3, "Cubic Nonlinearity", "Chaos", 0.1, 3.5, 1.20, "", false),
    ParamSpec::new(4, "Filterbank Q", "Bank", 1.5, 16.0, 7.5, "", false),
    ParamSpec::new(5, "Band Spread", "Bank", 0.2, 2.5, 1.05, "", false),
    ParamSpec::new(6, "Inharmonicity", "Bank", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(7, "Spectral Tilt", "Bank", -1.0, 1.0, 0.05, "", false),
    ParamSpec::new(8, "Drone Mode", "Mode", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(9, "Wind Flow Depth", "Mod", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(10, "Wind Flow Rate", "Mod", 0.1, 8.0, 0.85, "Hz", false),
    ParamSpec::new(11, "Attack", "Env", 2.0, 1200.0, 24.0, "ms", false),
    ParamSpec::new(12, "Release", "Env", 15.0, 3000.0, 420.0, "ms", false),
    ParamSpec::new(13, "Stereo Width", "Space", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(14, "Space Mix", "Space", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(15, "Master Gain", "Out", 0.0, 1.0, 0.78, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct GutterChaosPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; GUTTER_CHAOS_PARAM_COUNT],
}

pub const GUTTER_CHAOS_PRESETS: [GutterChaosPreset; GUTTER_CHAOS_PRESET_COUNT] = [
    GutterChaosPreset {
        name: "Living Scrap Metal",
        category: "Chaos",
        params: [1.85, 0.22, 1.85, 1.55, 11.5, 1.35, 0.72, 0.22, 0.0, 0.34, 1.2, 12.0, 480.0, 0.82, 0.24, 0.78],
    },
    GutterChaosPreset {
        name: "Bowed Chaos Drone",
        category: "Drone",
        params: [1.45, 0.18, 1.15, 1.10, 9.0, 0.95, 0.24, -0.15, 1.0, 0.45, 0.45, 180.0, 900.0, 0.76, 0.42, 0.78],
    },
    GutterChaosPreset {
        name: "Sub-Harmonic Swarm",
        category: "Bass",
        params: [2.40, 0.32, 0.75, 2.10, 8.2, 0.65, 0.18, -0.58, 0.0, 0.25, 0.65, 18.0, 360.0, 0.58, 0.18, 0.82],
    },
    GutterChaosPreset {
        name: "Resonant Pipe Flutter",
        category: "Winds",
        params: [1.25, 0.20, 1.40, 0.95, 13.0, 1.00, 0.08, 0.10, 0.0, 0.52, 2.1, 35.0, 420.0, 0.68, 0.32, 0.78],
    },
    GutterChaosPreset {
        name: "Industrial Glass",
        category: "Texture",
        params: [2.10, 0.15, 2.85, 1.90, 14.5, 1.85, 0.88, 0.55, 0.0, 0.28, 1.8, 6.0, 620.0, 0.90, 0.36, 0.74],
    },
    GutterChaosPreset {
        name: "Wind-Driven Reed",
        category: "Winds",
        params: [1.18, 0.26, 1.25, 0.85, 8.5, 0.92, 0.14, 0.02, 1.0, 0.82, 0.95, 95.0, 560.0, 0.64, 0.30, 0.80],
    },
    GutterChaosPreset {
        name: "Broken Radio Static",
        category: "FX",
        params: [3.45, 0.12, 3.60, 2.95, 6.2, 2.10, 0.95, 0.38, 1.0, 0.64, 4.8, 8.0, 260.0, 0.86, 0.18, 0.72],
    },
    GutterChaosPreset {
        name: "Metallic Chime Chaos",
        category: "Perc",
        params: [1.60, 0.19, 2.35, 1.35, 15.0, 1.62, 0.64, 0.44, 0.0, 0.18, 1.1, 4.0, 1100.0, 0.84, 0.45, 0.76],
    },
    GutterChaosPreset {
        name: "Tectonic Sub Rumble",
        category: "Drone",
        params: [2.75, 0.40, 0.48, 2.40, 5.5, 0.45, 0.35, -0.82, 1.0, 0.58, 0.22, 260.0, 1200.0, 0.50, 0.35, 0.84],
    },
    GutterChaosPreset {
        name: "Electric Insect Hive",
        category: "Texture",
        params: [2.95, 0.16, 3.20, 2.50, 10.5, 1.48, 0.76, 0.48, 0.0, 0.72, 6.2, 14.0, 320.0, 0.92, 0.22, 0.74],
    },
    GutterChaosPreset {
        name: "Hollow Tube Howl",
        category: "Lead",
        params: [1.55, 0.21, 1.55, 1.25, 12.2, 1.12, 0.22, -0.08, 0.0, 0.48, 0.75, 42.0, 500.0, 0.70, 0.38, 0.78],
    },
    GutterChaosPreset {
        name: "Chaotic Brass Swell",
        category: "Brass",
        params: [1.92, 0.28, 1.32, 1.65, 7.8, 1.00, 0.12, 0.18, 0.0, 0.32, 0.60, 140.0, 440.0, 0.66, 0.28, 0.80],
    },
];

/// Inharmonic / metallic mode ratios blended against the integer harmonic series `1..=16`.
const INHARMONIC_RATIOS: [f32; GUTTER_BAND_COUNT] = [
    1.000, 1.414, 1.732, 2.236, 2.756, 3.142, 3.891, 4.472,
    5.188, 5.916, 6.708, 7.549, 8.485, 9.643, 11.18, 13.04,
];

/// Coupled Duffing Chaotic Oscillator + 16-Band Resonant Filterbank (`"org.symp.gutter_chaos"`).
pub struct SympGutterChaosEngine {
    sample_rate: f32,
    params: [f32; GUTTER_CHAOS_PARAM_COUNT],
    smoothers: [Smoother; GUTTER_CHAOS_PARAM_COUNT],
    // Pitch & gate state
    gate: bool,
    current_note: u8,
    base_freq_hz: f32,
    target_freq_hz: f32,
    velocity: f32,
    env: f32,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    // Duffing chaotic state (L/R slightly offset for organic stereo chaos)
    duff_x: f32,
    duff_dx: f32,
    duff_x_r: f32,
    duff_dx_r: f32,
    impulse_kick: f32,
    // 16-band resonant filterbank
    bands: [CytomicSvf; GUTTER_BAND_COUNT],
    bank_fb_l: f32,
    bank_fb_r: f32,
    // Organic wind modulation + output hygiene
    wind: OrganicWindFlow,
    rng: DetRng,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    space: MicroStereoSpace,
}

impl SympGutterChaosEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0; GUTTER_CHAOS_PARAM_COUNT];
        let mut smoothers = [Smoother::new(0.0, 14.0, sr); GUTTER_CHAOS_PARAM_COUNT];
        for i in 0..GUTTER_CHAOS_PARAM_COUNT {
            params[i] = GUTTER_CHAOS_PARAM_SPECS[i].default;
            smoothers[i] = Smoother::new(params[i], 14.0, sr);
        }
        let mut eng = Self {
            sample_rate: sr,
            params,
            smoothers,
            gate: false,
            current_note: 48,
            base_freq_hz: 130.81,
            target_freq_hz: 130.81,
            velocity: 0.85,
            env: 0.0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            duff_x: 0.12,
            duff_dx: 0.04,
            duff_x_r: -0.11,
            duff_dx_r: 0.05,
            impulse_kick: 0.0,
            bands: [CytomicSvf::new(); GUTTER_BAND_COUNT],
            bank_fb_l: 0.0,
            bank_fb_r: 0.0,
            wind: OrganicWindFlow::new(0x4755_5454_4552_5749),
            rng: DetRng::new(0x4755_5454_4552_524E),
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            space: MicroStereoSpace::new(sr),
        };
        eng.load_preset(0);
        eng
    }

    /// 2-substep midpoint integration of the Duffing ODE:
    /// `x'' + delta*x' - alpha*x + beta*x^3 = forcing`
    /// with smooth hyperbolic energy barrier preventing NaN/Inf at arbitrary gain.
    #[inline]
    fn step_duffing(
        x: &mut f32,
        dx: &mut f32,
        forcing: f32,
        delta: f32,
        alpha: f32,
        beta: f32,
        omega_scale: f32,
        sr: f32,
    ) -> f32 {
        // Guard against any non-finite corruption
        if !x.is_finite() || !dx.is_finite() {
            *x = 0.08;
            *dx = 0.0;
        }
        // Sample-rate-invariant substep size capped for unconditional RK2 stability
        let dt = ((omega_scale * 2200.0) / sr).clamp(0.002, 0.14) * 0.5;
        let f_clamped = forcing.clamp(-16.0, 16.0);

        for _ in 0..2 {
            // Midpoint RK2
            let x0 = *x;
            let v0 = *dx;
            let a0 = f_clamped - delta * v0 + alpha * x0 - beta * x0 * x0 * x0;

            let xm = x0 + 0.5 * dt * v0;
            let vm = v0 + 0.5 * dt * a0;
            let am = f_clamped - delta * vm + alpha * xm - beta * xm * xm * xm;

            let mut xn = x0 + dt * vm;
            let mut vn = v0 + dt * am;

            // Smooth hyperbolic stability barrier (soft-clamps state without hard-clip artifacts)
            xn = 4.2 * (xn * (1.0 / 4.2)).tanh();
            vn = 14.0 * (vn * (1.0 / 14.0)).tanh();

            *x = xn;
            *dx = vn;
        }
        *x
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                self.current_note = note;
                self.target_freq_hz = midi_note_to_hz(note as f32);
                if !self.gate {
                    self.base_freq_hz = self.target_freq_hz;
                }
                self.velocity = velocity.clamp(0.08, 1.0);
                self.gate = true;
                // Inject physical excitation impulse into Duffing oscillator on note attack
                self.impulse_kick = (self.impulse_kick + 0.85 * self.velocity).min(1.6);
            }
            SympEventKind::NoteOff { note } => {
                if self.current_note == note {
                    self.gate = false;
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc: 1, value } => {
                self.mod_wheel = value.clamp(0.0, 1.0);
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = pressure.clamp(0.0, 1.0);
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympGutterChaosEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.gutter_chaos"
    }

    fn display_name(&self) -> &'static str {
        "SYMP GutterChaos"
    }

    fn category(&self) -> &'static str {
        "Synth"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &GUTTER_CHAOS_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < GUTTER_CHAOS_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < GUTTER_CHAOS_PARAM_COUNT {
            let v = GUTTER_CHAOS_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smoothers[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        GUTTER_CHAOS_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(GUTTER_CHAOS_PRESET_COUNT - 1);
        let p = &GUTTER_CHAOS_PRESETS[i];
        PresetMeta {
            index: i,
            name: p.name,
            category: p.category,
            author: "SYMP Chaos Lab",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let i = index.min(GUTTER_CHAOS_PRESET_COUNT - 1);
        let p = &GUTTER_CHAOS_PRESETS[i];
        for k in 0..GUTTER_CHAOS_PARAM_COUNT {
            let v = GUTTER_CHAOS_PARAM_SPECS[k].clamp(p.params[k]);
            self.params[k] = v;
            self.smoothers[k].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8000.0);
        for s in &mut self.smoothers {
            s.set_time_ms(14.0, self.sample_rate);
        }
        self.dc_l.set_sample_rate(self.sample_rate, 18.0);
        self.dc_r.set_sample_rate(self.sample_rate, 18.0);
        self.space.set_sample_rate(self.sample_rate);
    }

    fn reset(&mut self) {
        self.gate = false;
        self.env = 0.0;
        self.duff_x = 0.12;
        self.duff_dx = 0.04;
        self.duff_x_r = -0.11;
        self.duff_dx_r = 0.05;
        self.impulse_kick = 0.0;
        self.bank_fb_l = 0.0;
        self.bank_fb_r = 0.0;
        for b in &mut self.bands {
            b.clear();
        }
        self.wind.reset(0x4755_5454_4552_5749);
        self.rng = DetRng::new(0x4755_5454_4552_524E);
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.space.clear();
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0;
        let sr = self.sample_rate;
        let nyq_cap = sr * 0.42;

        for s in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= s {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let coupling_gain = self.smoothers[0].next();
            let damping = self.smoothers[1].next();
            let omega = self.smoothers[2].next();
            let beta = self.smoothers[3].next();
            let bank_q = self.smoothers[4].next();
            let spread = self.smoothers[5].next();
            let inharm = self.smoothers[6].next();
            let tilt = self.smoothers[7].next();
            let drone_mode = self.params[8] >= 0.5;
            let wind_depth = self.smoothers[9].next();
            let wind_rate = self.smoothers[10].next();
            let attack_ms = self.smoothers[11].next();
            let release_ms = self.smoothers[12].next();
            let stereo_width = self.smoothers[13].next();
            let space_mix = self.smoothers[14].next();
            let master_gain = self.smoothers[15].next();

            // Envelope: active if MIDI gate is held OR Drone Mode is engaged
            let want_on = self.gate || drone_mode;
            let coeff = if want_on {
                env_coeff_ms(attack_ms, sr)
            } else {
                env_coeff_ms(release_ms, sr)
            };
            let target_env = if want_on { 1.0 } else { 0.0 };
            self.env += coeff * (target_env - self.env);

            if self.env < 1e-5 && !want_on {
                out_l[s] = 0.0;
                out_r[s] = 0.0;
                continue;
            }

            // Smooth pitch tracking
            let pitch_slew = env_coeff_ms(12.0, sr);
            self.base_freq_hz += pitch_slew * (self.target_freq_hz - self.base_freq_hz);
            let pb = 2.0_f32.powf(self.pitch_bend_semi / 12.0);

            // Organic wind-driven turbulence
            let (wind_a, wind_b) = self.wind.next(wind_rate, sr);
            let f0 = (self.base_freq_hz * pb * (1.0 + wind_a * wind_depth * 0.045)).clamp(28.0, 2200.0);

            // Decay attack impulse kick
            let kick = self.impulse_kick;
            self.impulse_kick *= 0.985;

            // Subtle micro-perturbation prevents stalling at unstable x=0 fixed point
            let thermal = self.rng.next_bipolar() * (0.018 + 0.045 * wind_depth);
            let gamma = (coupling_gain * (1.0 + self.mod_wheel * 0.55 + wind_b * wind_depth * 0.28)).clamp(0.05, 6.0);
            let alpha = 0.85 + 0.45 * (omega * 0.25);

            // Step stereo-coupled Duffing chaotic oscillators
            let xl = Self::step_duffing(
                &mut self.duff_x,
                &mut self.duff_dx,
                gamma * self.bank_fb_l + kick + thermal,
                damping,
                alpha,
                beta,
                omega,
                sr,
            );
            let xr = Self::step_duffing(
                &mut self.duff_x_r,
                &mut self.duff_dx_r,
                gamma * self.bank_fb_r + kick - thermal * 0.85,
                damping * 1.015,
                alpha,
                beta * 0.988,
                omega * 1.007,
                sr,
            );

            // Drive 16-band resonant filterbank; even bands feed L, odd bands feed R
            let mut sum_even = 0.0_f32;
            let mut sum_odd = 0.0_f32;
            let q_mod = (bank_q * (1.0 + wind_a * wind_depth * 0.22)).clamp(1.0, 17.5);
            let drive_l = xl * 0.45 + self.duff_dx * 0.08;
            let drive_r = xr * 0.45 + self.duff_dx_r * 0.08;

            for k in 0..GUTTER_BAND_COUNT {
                let harm_ratio = (k + 1) as f32;
                let ratio = harm_ratio * (1.0 - inharm) + INHARMONIC_RATIOS[k] * inharm;
                let stretched = ratio.powf(spread.clamp(0.2, 2.5));
                let fc = (f0 * stretched).clamp(32.0, nyq_cap);

                // Spectral tilt weights low vs high bands
                let norm_k = k as f32 / (GUTTER_BAND_COUNT - 1) as f32;
                let band_gain = (1.0 + tilt * (norm_k * 2.0 - 1.0) * 0.75).clamp(0.15, 1.85);

                let inp = if (k & 1) == 0 { drive_l } else { drive_r };
                let y = self.bands[k].process(inp, fc, q_mod, SvfMode::Bp12, sr) * band_gain;
                if (k & 1) == 0 {
                    sum_even += y;
                } else {
                    sum_odd += y;
                }
            }

            // Normalize filterbank feedback sums
            let norm_even = sum_even * 0.34;
            let norm_odd = sum_odd * 0.34;
            self.bank_fb_l = (0.78 * norm_even + 0.22 * norm_odd).clamp(-4.0, 4.0);
            self.bank_fb_r = (0.78 * norm_odd + 0.22 * norm_even).clamp(-4.0, 4.0);

            // Stereo width M/S matrix + DC block + space + ADAA1 saturation + soft limiter
            let mid = 0.5 * (norm_even + norm_odd);
            let side = 0.5 * (norm_even - norm_odd) * stereo_width;
            let vel_scale = if drone_mode && !self.gate { 0.85 } else { self.velocity };
            let dry_l = self.dc_l.process(mid + side) * self.env * vel_scale;
            let dry_r = self.dc_r.process(mid - side) * self.env * vel_scale;

            let (sp_l, sp_r) = self.space.process(dry_l, dry_r, space_mix);
            let y_l = self.sat_l.process(sp_l * master_gain * 1.45);
            let y_r = self.sat_r.process(sp_r * master_gain * 1.45);

            out_l[s] = soft_limit(y_l);
            out_r[s] = soft_limit(y_r);
        }
    }
}

// ============================================================================
// 3. SYMP IronInductor — Ferromagnetic Hysteresis Core & Passive RLC EQ FX
// ============================================================================

pub const IRON_INDUCTOR_PARAM_COUNT: usize = 14;
pub const IRON_INDUCTOR_PRESET_COUNT: usize = 12;

pub const IRON_INDUCTOR_PARAM_SPECS: [ParamSpec; IRON_INDUCTOR_PARAM_COUNT] = [
    ParamSpec::new(0, "Core Drive", "Core", 0.0, 24.0, 6.5, "dB", false),
    ParamSpec::new(1, "Hysteresis Width", "Core", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(2, "Core Saturation", "Core", 0.1, 1.0, 0.55, "", false),
    ParamSpec::new(3, "Flux Bias", "Core", -0.5, 0.5, 0.08, "", false),
    ParamSpec::new(4, "Eddy Core Damp", "Core", 2500.0, 20000.0, 13500.0, "Hz", false),
    ParamSpec::new(5, "Low Freq", "PassiveEQ", 30.0, 160.0, 60.0, "Hz", false),
    ParamSpec::new(6, "Low Boost", "PassiveEQ", 0.0, 10.0, 2.5, "dB", false),
    ParamSpec::new(7, "Low Tight Dip", "PassiveEQ", 0.0, 6.0, 1.2, "dB", false),
    ParamSpec::new(8, "High Air Freq", "PassiveEQ", 3000.0, 16000.0, 8000.0, "Hz", false),
    ParamSpec::new(9, "High Air Gain", "PassiveEQ", -6.0, 10.0, 1.8, "dB", false),
    ParamSpec::new(10, "Oversample 2x", "Mode", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(11, "Stereo Drift", "Analog", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(12, "Dry/Wet Mix", "Out", 0.0, 1.0, 1.0, "", false),
    ParamSpec::new(13, "Output Trim", "Out", -12.0, 6.0, -1.0, "dB", false),
];

#[derive(Debug, Clone, Copy)]
pub struct IronInductorPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; IRON_INDUCTOR_PARAM_COUNT],
}

pub const IRON_INDUCTOR_PRESETS: [IronInductorPreset; IRON_INDUCTOR_PRESET_COUNT] = [
    IronInductorPreset {
        name: "Console Iron Bus",
        category: "Bus",
        params: [6.0, 0.40, 0.52, 0.08, 14500.0, 60.0, 2.2, 1.0, 8500.0, 1.6, 1.0, 0.35, 1.0, -1.5],
    },
    IronInductorPreset {
        name: "Vintage Tube Transformer",
        category: "Color",
        params: [10.5, 0.58, 0.68, 0.16, 11200.0, 75.0, 3.4, 1.6, 6800.0, 2.4, 1.0, 0.48, 1.0, -3.0],
    },
    IronInductorPreset {
        name: "Passive Air & Sub",
        category: "EQ",
        params: [3.5, 0.25, 0.35, 0.04, 17500.0, 50.0, 5.8, 3.2, 11500.0, 5.2, 1.0, 0.24, 1.0, -2.0],
    },
    IronInductorPreset {
        name: "Hot Core Saturation",
        category: "Drive",
        params: [18.0, 0.76, 0.88, 0.22, 9200.0, 80.0, 2.8, 0.8, 5500.0, 1.2, 1.0, 0.42, 0.92, -5.5],
    },
    IronInductorPreset {
        name: "Tape Head Preamp",
        category: "Color",
        params: [12.0, 0.82, 0.72, -0.10, 10400.0, 90.0, 3.8, 1.4, 7200.0, -1.2, 1.0, 0.52, 1.0, -3.5],
    },
    IronInductorPreset {
        name: "Clean Master Glue",
        category: "Master",
        params: [2.5, 0.22, 0.28, 0.03, 19000.0, 45.0, 1.4, 0.6, 12000.0, 1.2, 1.0, 0.18, 1.0, -0.5],
    },
    IronInductorPreset {
        name: "Heavy Nickel Crunch",
        category: "Drive",
        params: [21.5, 0.65, 0.95, 0.30, 8200.0, 100.0, 4.0, 1.8, 4800.0, 2.8, 1.0, 0.55, 0.85, -6.5],
    },
    IronInductorPreset {
        name: "Sub Weight Sculpt",
        category: "EQ",
        params: [5.5, 0.38, 0.48, 0.06, 13000.0, 38.0, 7.5, 3.8, 9500.0, 0.5, 1.0, 0.28, 1.0, -2.5],
    },
    IronInductorPreset {
        name: "Broadcast Limiter Iron",
        category: "Bus",
        params: [14.5, 0.52, 0.82, 0.02, 12200.0, 65.0, 2.0, 1.2, 7800.0, 2.0, 1.0, 0.20, 1.0, -4.5],
    },
    IronInductorPreset {
        name: "Silky Vocal Transformer",
        category: "Color",
        params: [7.5, 0.44, 0.50, 0.12, 15800.0, 110.0, 1.8, 1.4, 10500.0, 4.2, 1.0, 0.30, 1.0, -2.0],
    },
    IronInductorPreset {
        name: "Drum Bus Punch",
        category: "Bus",
        params: [13.0, 0.60, 0.78, 0.14, 13200.0, 58.0, 4.8, 2.6, 6200.0, 3.2, 1.0, 0.40, 0.88, -3.5],
    },
    IronInductorPreset {
        name: "Lo-Fi Overdriven Coil",
        category: "Drive",
        params: [22.0, 0.92, 0.96, -0.32, 4600.0, 120.0, 5.2, 0.5, 3800.0, -3.5, 0.0, 0.85, 0.95, -6.0],
    },
];

/// Overflow-safe Langevin function `L(z) = coth(z) - 1/z` for ferromagnetic magnetization.
#[inline]
fn langevin(z: f32) -> f32 {
    let az = z.abs();
    if az < 1e-3 {
        z * (1.0 / 3.0) - z * z * z * (1.0 / 45.0)
    } else if az > 25.0 {
        z.signum() * (1.0 - 1.0 / az)
    } else {
        let e = (-2.0 * az).exp();
        let coth = (1.0 + e) / (1.0 - e).max(1e-6);
        z.signum() * (coth - 1.0 / az)
    }
}

/// Derivative of Langevin function `L'(z) = 1/z^2 - csch^2(z)`, strictly bounded in `(0, 1/3]`.
#[inline]
fn langevin_deriv(z: f32) -> f32 {
    let az = z.abs();
    if az < 1e-2 {
        (1.0 / 3.0) - (z * z) * (1.0 / 15.0)
    } else if az > 20.0 {
        1.0 / (az * az)
    } else {
        let e = (-2.0 * az).exp();
        let denom = (1.0 - e).max(1e-6);
        let csch = 2.0 * (-az).exp() / denom;
        (1.0 / (az * az) - csch * csch).clamp(0.0, 1.0 / 3.0)
    }
}

#[derive(Clone, Copy)]
struct IronChannelState {
    // Jiles-Atherton hysteresis state
    h_prev: f32,
    m_state: f32,
    // 2x oversampling state
    os_prev_in: f32,
    os_prev_out: f32,
    // Eddy-current core HF damping LP
    eddy_lp: f32,
    // Passive RLC EQ filters
    low_boost_lp: f32,
    low_dip_lp: f32,
    high_air_svf: CytomicSvf,
    dc_block: SrDcBlocker,
    adaa: Adaa1Tanh,
}

impl IronChannelState {
    fn new(sr: f32) -> Self {
        Self {
            h_prev: 0.0,
            m_state: 0.0,
            os_prev_in: 0.0,
            os_prev_out: 0.0,
            eddy_lp: 0.0,
            low_boost_lp: 0.0,
            low_dip_lp: 0.0,
            high_air_svf: CytomicSvf::new(),
            dc_block: SrDcBlocker::new(sr, 12.0),
            adaa: Adaa1Tanh::new(),
        }
    }

    fn clear(&mut self, sr: f32) {
        self.h_prev = 0.0;
        self.m_state = 0.0;
        self.os_prev_in = 0.0;
        self.os_prev_out = 0.0;
        self.eddy_lp = 0.0;
        self.low_boost_lp = 0.0;
        self.low_dip_lp = 0.0;
        self.high_air_svf.clear();
        self.dc_block.set_sample_rate(sr, 12.0);
        self.dc_block.clear();
        self.adaa.clear();
    }

    /// Single-step Jiles-Atherton ferromagnetic B-H hysteresis core pass.
    #[inline]
    fn step_hysteresis_core(
        &mut self,
        h_in: f32,
        hyst_width: f32,
        sat_amount: f32,
        bias: f32,
        eddy_a: f32,
    ) -> f32 {
        let h = (h_in + bias * 0.45).clamp(-12.0, 12.0);
        let dh = h - self.h_prev;
        let dir = if dh >= 0.0 { 1.0 } else { -1.0 };

        // Jiles-Atherton physical parameters mapped from user controls
        let ms = (1.6 - 0.85 * sat_amount).clamp(0.55, 1.8); // Saturation magnetization
        let a_shape = (0.45 + 0.55 * (1.0 - sat_amount)).clamp(0.22, 1.1);
        let alpha = 0.08 + 0.14 * hyst_width; // Inter-domain coupling
        let k_pin = (0.06 + 0.85 * hyst_width).max(0.05); // Coercivity / pinning loss
        let c_rev = (0.42 - 0.30 * hyst_width).clamp(0.08, 0.50); // Reversible wall motion

        let he = h + alpha * self.m_state;
        let z = he / a_shape;
        let m_an = ms * langevin(z);
        let dm_an_dh = (ms / a_shape) * langevin_deriv(z);

        let diff = m_an - self.m_state;
        // Irreversible domain-wall pinning susceptibility (clamped to prevent numerical overshoot)
        let denom = (k_pin * dir - alpha * diff).abs().max(0.12);
        let dm_irr_dh = if (diff * dh) > 0.0 {
            (diff / denom).clamp(-2.5, 2.5)
        } else {
            0.0
        };

        let dm_dh = (1.0 - c_rev) * dm_irr_dh + c_rev * dm_an_dh;
        let dm = (dm_dh * dh).clamp(-ms * 0.5, ms * 0.5);
        self.m_state = (self.m_state + dm).clamp(-ms, ms);
        self.h_prev = h;

        // Magnetic flux density B = mu_0 * (H_leakage + M) with eddy-current HF damping
        let flux = self.m_state + 0.18 * (h - bias * 0.45);
        self.eddy_lp = eddy_a * self.eddy_lp + (1.0 - eddy_a) * flux;
        let core_out = self.eddy_lp;

        // ADAA1 tanh stage provides smooth transformer ceiling at extreme drive
        self.adaa.process(core_out * (1.15 + 0.45 * sat_amount))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn process_sample(
        &mut self,
        x: f32,
        drive_lin: f32,
        hyst_width: f32,
        sat_amount: f32,
        bias: f32,
        eddy_hz: f32,
        low_freq: f32,
        low_boost_lin: f32,
        low_dip_lin: f32,
        high_freq: f32,
        high_gain_lin: f32,
        oversample_2x: bool,
        sr: f32,
    ) -> f32 {
        // 1. Passive RLC Low-Boost / Tight-Dip & High-Air EQ (pre-transformer for authentic iron load)
        let a_low_boost = lp_coeff_hz(low_freq, sr);
        let a_low_dip = lp_coeff_hz(low_freq * 1.85, sr);
        self.low_boost_lp = a_low_boost * self.low_boost_lp + (1.0 - a_low_boost) * x;
        self.low_dip_lp = a_low_dip * self.low_dip_lp + (1.0 - a_low_dip) * x;

        let low_band = self.low_boost_lp;
        let mud_band = self.low_dip_lp - self.low_boost_lp;
        let mut shaped = x + low_band * (low_boost_lin - 1.0) - mud_band * (1.0 - 1.0 / low_dip_lin.max(1.0));

        // Passive inductor high-air bell/shelf
        let air_hp = self.high_air_svf.process(shaped, high_freq, 0.72, SvfMode::Hp12, sr);
        shaped += air_hp * (high_gain_lin - 1.0);

        // 2. Nonlinear Ferromagnetic Core Hysteresis (1x or 2x oversampled)
        let h_target = shaped * drive_lin;
        let core_y = if oversample_2x {
            let eddy_a = lp_coeff_hz(eddy_hz, sr * 2.0);
            let h_mid = 0.5 * (self.os_prev_in + h_target);
            self.os_prev_in = h_target;
            let y0 = self.step_hysteresis_core(h_mid, hyst_width, sat_amount, bias, eddy_a);
            let y1 = self.step_hysteresis_core(h_target, hyst_width, sat_amount, bias, eddy_a);
            // 3-tap halfband-like averaging downsample filter `[0.25, 0.5, 0.25]`
            let down = 0.25 * self.os_prev_out + 0.5 * y0 + 0.25 * y1;
            self.os_prev_out = y1;
            down
        } else {
            let eddy_a = lp_coeff_hz(eddy_hz, sr);
            self.os_prev_in = h_target;
            let y = self.step_hysteresis_core(h_target, hyst_width, sat_amount, bias, eddy_a);
            self.os_prev_out = y;
            y
        };

        // 3. Remove any flux-bias DC offset cleanly
        self.dc_block.process(core_y)
    }
}

/// Nonlinear Ferromagnetic Core Hysteresis & Passive Inductor EQ (`"org.symp.fx.iron_inductor"`).
pub struct SympIronInductor {
    sample_rate: f32,
    params: [f32; IRON_INDUCTOR_PARAM_COUNT],
    smoothers: [Smoother; IRON_INDUCTOR_PARAM_COUNT],
    ch_l: IronChannelState,
    ch_r: IronChannelState,
}

impl SympIronInductor {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0; IRON_INDUCTOR_PARAM_COUNT];
        let mut smoothers = [Smoother::new(0.0, 10.0, sr); IRON_INDUCTOR_PARAM_COUNT];
        for i in 0..IRON_INDUCTOR_PARAM_COUNT {
            params[i] = IRON_INDUCTOR_PARAM_SPECS[i].default;
            smoothers[i] = Smoother::new(params[i], 10.0, sr);
        }
        let mut fx = Self {
            sample_rate: sr,
            params,
            smoothers,
            ch_l: IronChannelState::new(sr),
            ch_r: IronChannelState::new(sr),
        };
        fx.load_preset(0);
        fx
    }
}

impl SympEffect for SympIronInductor {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.iron_inductor"
    }

    fn display_name(&self) -> &'static str {
        "SYMP IronInductor"
    }

    fn category(&self) -> &'static str {
        "Filter"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &IRON_INDUCTOR_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < IRON_INDUCTOR_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < IRON_INDUCTOR_PARAM_COUNT {
            let v = IRON_INDUCTOR_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            self.smoothers[idx].set_target(v);
        }
    }

    fn preset_count(&self) -> usize {
        IRON_INDUCTOR_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(IRON_INDUCTOR_PRESET_COUNT - 1);
        let p = &IRON_INDUCTOR_PRESETS[i];
        PresetMeta {
            index: i,
            name: p.name,
            category: p.category,
            author: "SYMP Analog Lab",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let i = index.min(IRON_INDUCTOR_PRESET_COUNT - 1);
        let p = &IRON_INDUCTOR_PRESETS[i];
        for k in 0..IRON_INDUCTOR_PARAM_COUNT {
            let v = IRON_INDUCTOR_PARAM_SPECS[k].clamp(p.params[k]);
            self.params[k] = v;
            self.smoothers[k].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8000.0);
        for s in &mut self.smoothers {
            s.set_time_ms(10.0, self.sample_rate);
        }
        self.ch_l.dc_block.set_sample_rate(self.sample_rate, 12.0);
        self.ch_r.dc_block.set_sample_rate(self.sample_rate, 12.0);
    }

    fn reset(&mut self) {
        self.ch_l.clear(self.sample_rate);
        self.ch_r.clear(self.sample_rate);
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len());
        let sr = self.sample_rate;
        let os_2x = self.params[10] >= 0.5;

        for i in 0..n {
            let drive_db = self.smoothers[0].next();
            let hyst = self.smoothers[1].next();
            let sat = self.smoothers[2].next();
            let bias = self.smoothers[3].next();
            let eddy_hz = self.smoothers[4].next();
            let low_freq = self.smoothers[5].next();
            let low_boost_db = self.smoothers[6].next();
            let low_dip_db = self.smoothers[7].next();
            let high_freq = self.smoothers[8].next();
            let high_gain_db = self.smoothers[9].next();
            let drift = self.smoothers[11].next();
            let mix = self.smoothers[12].next();
            let out_trim_db = self.smoothers[13].next();

            let drive_lin = db_to_lin(drive_db);
            let low_boost_lin = db_to_lin(low_boost_db);
            let low_dip_lin = db_to_lin(low_dip_db);
            let high_gain_lin = db_to_lin(high_gain_db);
            let out_trim_lin = db_to_lin(out_trim_db);

            // Analog stereo L/R component tolerance drift (±3.5% inductor/core mismatch)
            let d = drift * 0.035;

            let in_l = l[i];
            let in_r = r[i];

            let wet_l = self.ch_l.process_sample(
                in_l,
                drive_lin * (1.0 + d * 0.6),
                (hyst * (1.0 - d)).clamp(0.0, 1.0),
                (sat * (1.0 + d * 0.5)).clamp(0.1, 1.0),
                bias,
                eddy_hz * (1.0 + d),
                low_freq * (1.0 - d),
                low_boost_lin,
                low_dip_lin,
                high_freq * (1.0 + d),
                high_gain_lin,
                os_2x,
                sr,
            );
            let wet_r = self.ch_r.process_sample(
                in_r,
                drive_lin * (1.0 - d * 0.6),
                (hyst * (1.0 + d)).clamp(0.0, 1.0),
                (sat * (1.0 - d * 0.5)).clamp(0.1, 1.0),
                bias * (1.0 - d * 2.0),
                eddy_hz * (1.0 - d),
                low_freq * (1.0 + d),
                low_boost_lin,
                low_dip_lin,
                high_freq * (1.0 - d),
                high_gain_lin,
                os_2x,
                sr,
            );

            let y_l = (in_l * (1.0 - mix) + wet_l * mix) * out_trim_lin;
            let y_r = (in_r * (1.0 - mix) + wet_r * mix) * out_trim_lin;

            l[i] = soft_limit(y_l);
            r[i] = soft_limit(y_r);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::assert_zero_allocs;

    #[test]
    fn engines_implement_send() {
        fn assert_send<T: Send>() {}
        assert_send::<SympVocalTractEngine>();
        assert_send::<SympGutterChaosEngine>();
        assert_send::<SympIronInductor>();
    }

    #[test]
    fn vocal_tract_all_12_presets_finite_audible_zero_alloc() {
        let mut eng = SympVocalTractEngine::new(48_000.0);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.88,
            },
        }];

        assert_eq!(eng.preset_count(), 12);
        for idx in 0..eng.preset_count() {
            let meta = eng.preset_meta(idx);
            let mut energy = 0.0_f32;
            let mut peak = 0.0_f32;

            assert_zero_allocs(meta.name, || {
                eng.reset();
                eng.load_preset(idx);
                for blk in 0..40 {
                    let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                    eng.process(evs, &mut out_l, &mut out_r);
                    for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                        assert!(
                            l.is_finite() && r.is_finite(),
                            "VocalTract preset '{}' produced non-finite output",
                            meta.name
                        );
                        peak = peak.max(l.abs()).max(r.abs());
                        energy += l * l + r * r;
                    }
                }
            });

            let rms = (energy / (40.0 * 128.0)).sqrt();
            assert!(
                rms > 1e-3,
                "VocalTract preset '{}' silent: rms={rms}",
                meta.name
            );
            assert!(
                peak <= 1.0,
                "VocalTract preset '{}' exceeded limiter: peak={peak}",
                meta.name
            );
        }
    }

    #[test]
    fn gutter_chaos_all_12_presets_finite_audible_zero_alloc() {
        let mut eng = SympGutterChaosEngine::new(48_000.0);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 48,
                velocity: 0.9,
            },
        }];

        assert_eq!(eng.preset_count(), 12);
        for idx in 0..eng.preset_count() {
            let meta = eng.preset_meta(idx);
            let mut energy = 0.0_f32;
            let mut peak = 0.0_f32;

            assert_zero_allocs(meta.name, || {
                eng.reset();
                eng.load_preset(idx);
                for blk in 0..48 {
                    let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                    eng.process(evs, &mut out_l, &mut out_r);
                    for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                        assert!(
                            l.is_finite() && r.is_finite(),
                            "GutterChaos preset '{}' produced non-finite output",
                            meta.name
                        );
                        peak = peak.max(l.abs()).max(r.abs());
                        energy += l * l + r * r;
                    }
                }
            });

            let rms = (energy / (48.0 * 128.0)).sqrt();
            assert!(
                rms > 1e-3,
                "GutterChaos preset '{}' silent: rms={rms}",
                meta.name
            );
            assert!(
                peak <= 1.0,
                "GutterChaos preset '{}' exceeded limiter: peak={peak}",
                meta.name
            );
        }
    }

    #[test]
    fn gutter_chaos_max_gain_stability_never_explodes() {
        let mut eng = SympGutterChaosEngine::new(48_000.0);
        // Push every chaotic instability knob to its absolute extreme
        eng.set_param(0, 4.0); // max Coupling Gain
        eng.set_param(1, 0.04); // min Duffing Damping
        eng.set_param(2, 4.5); // max Duffing Omega
        eng.set_param(3, 3.5); // max Cubic Nonlinearity
        eng.set_param(4, 16.0); // max Filterbank Q
        eng.set_param(8, 1.0); // Drone Mode ON
        eng.set_param(15, 1.0); // max Master Gain

        let mut out_l = [0.0_f32; 128];
        let mut out_r = [0.0_f32; 128];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 1.0,
            },
        }];

        assert_zero_allocs("gutter_chaos_extreme_stability", || {
            for blk in 0..200 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                eng.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite(),
                        "GutterChaos exploded at block {blk}: l={l}, r={r}"
                    );
                    assert!(
                        l.abs() <= 1.0 && r.abs() <= 1.0,
                        "GutterChaos exceeded unit ceiling at block {blk}: l={l}, r={r}"
                    );
                }
            }
        });
    }

    #[test]
    fn iron_inductor_all_12_presets_finite_stereo_zero_alloc() {
        let mut fx = SympIronInductor::new(48_000.0);
        let mut buf_l = [0.0_f32; 128];
        let mut buf_r = [0.0_f32; 128];

        assert_eq!(fx.preset_count(), 12);
        for idx in 0..fx.preset_count() {
            let meta = fx.preset_meta(idx);
            let mut energy = 0.0_f32;
            let mut peak = 0.0_f32;

            assert_zero_allocs(meta.name, || {
                fx.reset();
                fx.load_preset(idx);
                for blk in 0..16 {
                    for s in 0..128 {
                        let t = (blk * 128 + s) as f32 / 48_000.0;
                        let sig = 0.45 * (TAU * 110.0 * t).sin() + 0.25 * (TAU * 440.0 * t).sin();
                        buf_l[s] = sig;
                        buf_r[s] = sig;
                    }
                    fx.process_stereo(&mut buf_l, &mut buf_r);
                    for (&l, &r) in buf_l.iter().zip(buf_r.iter()) {
                        assert!(
                            l.is_finite() && r.is_finite(),
                            "IronInductor preset '{}' produced non-finite output",
                            meta.name
                        );
                        peak = peak.max(l.abs()).max(r.abs());
                        energy += l * l + r * r;
                    }
                }
            });

            let rms = (energy / (16.0 * 256.0)).sqrt();
            assert!(
                rms > 0.02,
                "IronInductor preset '{}' too quiet: rms={rms}",
                meta.name
            );
            assert!(
                peak <= 1.0,
                "IronInductor preset '{}' exceeded ceiling: peak={peak}",
                meta.name
            );
        }
    }

    #[test]
    fn parameter_roundtrip_all_three_engines() {
        let mut vocal = SympVocalTractEngine::new(48_000.0);
        for spec in vocal.param_specs() {
            let v = spec.clamp(spec.min + (spec.max - spec.min) * 0.41);
            vocal.set_param(spec.id, v);
            assert!((vocal.get_param(spec.id) - v).abs() <= 1e-4);
        }

        let mut gutter = SympGutterChaosEngine::new(48_000.0);
        for spec in gutter.param_specs() {
            let v = spec.clamp(spec.min + (spec.max - spec.min) * 0.63);
            gutter.set_param(spec.id, v);
            assert!((gutter.get_param(spec.id) - v).abs() <= 1e-4);
        }

        let mut iron = SympIronInductor::new(48_000.0);
        for spec in iron.param_specs() {
            let v = spec.clamp(spec.min + (spec.max - spec.min) * 0.52);
            iron.set_param(spec.id, v);
            assert!((iron.get_param(spec.id) - v).abs() <= 1e-4);
        }
    }
}
