// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP V3 — Unsampled Physical Piano & Plucked World Strings Engines.
//!
//! Clean-room `#![no_std]` physical modeling synthesis with zero audio-thread heap
//! allocations, zero external dependencies, and bit-deterministic PRNG state:
//!
//! 1. `SympUnsampledGrandEngine` — Zero-Sample Concert & Felt Piano (16 voices):
//!    - 3-string unison waveguides per voice (asymmetric trichord detuning & passive
//!      Weinreich bridge coupling for authentic bloom and two-stage prompt/aftersound decay).
//!    - Nonlinear felt hammer-string interaction (Hunt-Crossley / Stulov hysteretic felt law
//!      `F = K * delta^p * (1 + alpha * delta_dot)` with velocity-dependent contact stiffness
//!      and strike-position comb shaping).
//!    - 4-stage cascaded allpass stiffness dispersion filter per string with register-scaled
//!      inharmonicity coefficient `B(note)` and Railsback pitch-compensated delay lines.
//!    - Continuous `CC64` damper mechanics (natural undamped top octave above MIDI 88),
//!      12-string open-string sympathetic resonance bank + active bridge sympathetic coupling,
//!      16-mode stereo spruce soundboard modal resonator bank, and mechanical hammer-thump /
//!      damper-release / pedal action noise.
//!    - 8 curated presets: Concert Grand 9ft, Intimate Felt Piano, Studio Upright,
//!      Honky-Tonk Detuned, Baroque Harp-Piano, Cinematic Dark Grand, Bright Pop Grand,
//!      Prepared Metallic Piano.
//!
//! 2. `SympPipaPluckEngine` — Physical Plucked World & Acoustic Strings (12 voices):
//!    - Extended Karplus-Strong dual-course fractional waveguides with pick-position
//!      feedforward comb excitation and pick-hardness low-pass shaping.
//!    - Nonlinear bridge-buzz / jawari termination (`Adaa1Tanh`-smoothed passive barrier)
//!      for authentic Chinese Pipa fret-bridge snap and Indian Sitar jawari shimmer.
//!    - Fret-slide pitch bend on attack + continuous pitch bend, mod-wheel vibrato, and
//!      optional Pipa *lun-zhi* tremolo re-plucking.
//!    - 12-mode scalable wooden soundbox modal body + sympathetic drone/open-string bus.
//!    - 8 curated presets: Electric Pipa Concert, Traditional Pipa Tremolo, Concert Harp,
//!      Nylon Classical Guitar, Steel Acoustic Folk, Japanese Koto, Sitar Jawari, Baritone Oud.

use alloc::{boxed::Box, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::body_ir::{
    grand_piano_ir_48k, BodyIrConvolver, PitchSyncResidualShaper, ResidualShaperParams,
};
use crate::primitives::{Adaa1Tanh, PlateReverb, SrDcBlocker};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;
use crate::waveguide::{Allpass1, FracDelayLine, LossFilter, MAX_DELAY};

/// Calibrated physics & residual-shaping parameters for [`SympUnsampledGrandEngine`].
///
/// Exposed for closed-loop acoustic calibration via `moan-vibe-forge` without
/// heap allocations on the audio thread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrandV3Calibration {
    /// Multiplier for nonlinear hammer felt stiffness `K`.
    pub hammer_stiffness_scale: f32,
    /// Additive offset for Hunt-Crossley felt hysteresis exponent `p`.
    pub hammer_exponent_offset: f32,
    /// Multiplier for felt internal hysteresis damping.
    pub hammer_damping_scale: f32,
    /// Multiplier for hammer strike position ratio along the string.
    pub strike_position_scale: f32,
    /// Multiplier for wire stiffness inharmonicity `B`.
    pub inharmonicity_scale: f32,
    /// Multiplier for string high-frequency sustain brightness.
    pub brightness_scale: f32,
    /// Velocity brightness floor at *pp* (`0.40..=0.95`), blooming to `1.0` at *ff*.
    pub vel_bright_floor: f32,
    /// Base hammer stiffness multiplier at *pp*.
    pub vel_stiff_floor: f32,
    /// Velocity-driven hammer stiffness slope for *pp*-to-*ff* harmonic bloom.
    pub vel_stiff_slope: f32,
    /// Sustain action residual floor in dB relative to fundamental RMS (`<= -45.0 dB`).
    pub residual_sustain_db: f32,
    /// Hammer strike thump transient gain.
    pub thump_gain: f32,
    /// Damper release noise transient gain.
    pub damper_noise_gain: f32,
    /// Pitch-tracking low-pass ceiling for hammer/damper action transients (`Hz`).
    pub residual_ceiling_hz: f32,
    /// Boxed dual L/R deconvolved soundboard IR blend (`0.0..=1.0`).
    pub body_ir_mix: f32,
}

impl GrandV3Calibration {
    /// Return the committed, M1/M3-calibrated Concert Grand Piano physics profile.
    pub const fn concert_grand() -> Self {
        Self {
            hammer_stiffness_scale: 1.05,
            hammer_exponent_offset: 0.0,
            hammer_damping_scale: 0.92,
            strike_position_scale: 0.98,
            inharmonicity_scale: 1.0,
            brightness_scale: 0.94,
            vel_bright_floor: 0.58,
            vel_stiff_floor: 0.55,
            vel_stiff_slope: 1.0,
            residual_sustain_db: -48.0,
            thump_gain: 0.095,
            damper_noise_gain: 0.065,
            residual_ceiling_hz: 1800.0,
            body_ir_mix: 0.28,
        }
    }

    #[inline]
    pub fn residual_params(&self) -> ResidualShaperParams {
        ResidualShaperParams {
            sustain_floor_db: self.residual_sustain_db.clamp(-60.0, -45.0),
            transient_gain: self.thump_gain.clamp(0.0, 0.5),
            k_max: 5.0,
            ceiling_hz: self.residual_ceiling_hz.clamp(200.0, 4200.0),
            mod_depth: 0.12,
            q: 0.78,
        }
    }
}

impl Default for GrandV3Calibration {
    fn default() -> Self {
        Self::concert_grand()
    }
}

// ============================================================================
// Shared Sample-Rate-Invariant DSP Helpers (Zero-Allocation in `process()`)
// ============================================================================

/// Sample-rate-invariant exponential decay per sample: `exp(-1 / (tau_s * fs))`.
#[inline]
fn sr_decay(tau_s: f32, fs: f32) -> f32 {
    (-1.0 / (tau_s.max(1e-5) * fs.max(8000.0))).exp()
}

/// Sample-rate-invariant 1-pole low-pass pole: `a = exp(-2 * pi * fc / fs)`.
#[inline]
fn lp_pole(fc_hz: f32, fs: f32) -> f32 {
    let f = fc_hz.clamp(5.0, fs * 0.45);
    (-TAU * f / fs.max(8000.0)).exp().clamp(0.0, 0.9999)
}

/// Equal-power stereo pan gains for `pan` in `[-1.0, 1.0]`.
#[inline]
fn pan_gains(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    let angle = (p + 1.0) * 0.25 * PI;
    (angle.cos(), angle.sin())
}

// ============================================================================
// 1. SympUnsampledGrandEngine — Zero-Sample Concert & Felt Piano (16 Voices)
// ============================================================================

const UNSAMPLED_VOICES: usize = 16;
const GRAND_SB_MODES: usize = 16;
const SYMP_OPEN_STRINGS: usize = 12;
const DISP_STAGES: usize = 4;

/// 16-mode stereo spruce concert soundboard table: `(freq_hz, q, gain, pan)`.
const GRAND_SOUNDBOARD_MODES: [(f32, f32, f32, f32); GRAND_SB_MODES] = [
    (86.0, 11.5, 0.96, -0.38),
    (122.0, 13.5, 1.04, 0.34),
    (168.0, 13.0, 0.90, -0.44),
    (229.0, 12.0, 0.92, 0.42),
    (306.0, 11.5, 0.84, -0.26),
    (398.0, 11.0, 0.78, 0.28),
    (524.0, 10.5, 0.74, -0.50),
    (672.0, 10.0, 0.68, 0.48),
    (855.0, 9.5, 0.62, -0.32),
    (1105.0, 9.0, 0.56, 0.36),
    (1420.0, 8.5, 0.50, -0.40),
    (1810.0, 8.5, 0.44, 0.38),
    (2270.0, 8.0, 0.38, -0.26),
    (2820.0, 8.0, 0.31, 0.28),
    (3490.0, 7.5, 0.24, -0.20),
    (4320.0, 7.0, 0.17, 0.20),
];

/// 12 chromatic open-string sympathetic resonators (C3..B3) excited when sustain pedal is pressed.
const SYMP_OPEN_NOTES: [u8; SYMP_OPEN_STRINGS] = [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59];

#[derive(Clone)]
struct UnsampledSoundboard {
    sample_rate: f32,
    b0: [f32; GRAND_SB_MODES],
    c1: [f32; GRAND_SB_MODES],
    c2: [f32; GRAND_SB_MODES],
    y1: [f32; GRAND_SB_MODES],
    y2: [f32; GRAND_SB_MODES],
    pan_l: [f32; GRAND_SB_MODES],
    pan_r: [f32; GRAND_SB_MODES],
}

impl UnsampledSoundboard {
    fn new(sample_rate: f32) -> Self {
        let mut sb = Self {
            sample_rate: sample_rate.max(8000.0),
            b0: [0.0; GRAND_SB_MODES],
            c1: [0.0; GRAND_SB_MODES],
            c2: [0.0; GRAND_SB_MODES],
            y1: [0.0; GRAND_SB_MODES],
            y2: [0.0; GRAND_SB_MODES],
            pan_l: [0.0; GRAND_SB_MODES],
            pan_r: [0.0; GRAND_SB_MODES],
        };
        sb.configure(sample_rate);
        sb
    }

    fn configure(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        let nyq = self.sample_rate * 0.44;
        for (i, &(f_raw, q, gain, pan)) in GRAND_SOUNDBOARD_MODES.iter().enumerate() {
            let f = f_raw.clamp(38.0, nyq);
            let w0 = TAU * f / self.sample_rate;
            let bw = f / q.max(3.0);
            let r = (-PI * bw / self.sample_rate).exp().clamp(0.45, 0.9985);
            self.b0[i] = (1.0 - r) * gain * 0.17;
            self.c1[i] = 2.0 * r * w0.cos();
            self.c2[i] = -(r * r);
            let (gl, gr) = pan_gains(pan);
            self.pan_l[i] = gl;
            self.pan_r[i] = gr;
        }
    }

    fn clear(&mut self) {
        self.y1.fill(0.0);
        self.y2.fill(0.0);
    }

    #[inline]
    fn process(&mut self, x: f32) -> (f32, f32) {
        let mut l = 0.0_f32;
        let mut r = 0.0_f32;
        for i in 0..GRAND_SB_MODES {
            let y = self.b0[i] * x + self.c1[i] * self.y1[i] + self.c2[i] * self.y2[i];
            self.y2[i] = self.y1[i];
            self.y1[i] = y;
            l += y * self.pan_l[i];
            r += y * self.pan_r[i];
        }
        (l, r)
    }
}

/// Dedicated 12-string open-string sympathetic resonator bank excited when `CC64` pedal lifts dampers.
#[derive(Clone)]
struct SympatheticStringBank {
    delays: Vec<FracDelayLine>,
    losses: [LossFilter; SYMP_OPEN_STRINGS],
    dcs: [SrDcBlocker; SYMP_OPEN_STRINGS],
}

impl SympatheticStringBank {
    #[inline(never)]
    fn push_delay(delays: &mut Vec<FracDelayLine>) {
        delays.push(FracDelayLine::new());
    }

    #[inline(never)]
    fn new(sample_rate: f32) -> Self {
        let fs = sample_rate.max(8000.0);
        let mut delays = Vec::with_capacity(SYMP_OPEN_STRINGS);
        for _ in 0..SYMP_OPEN_STRINGS {
            Self::push_delay(&mut delays);
        }
        Self {
            delays,
            losses: [LossFilter::new(); SYMP_OPEN_STRINGS],
            dcs: core::array::from_fn(|_| SrDcBlocker::new(fs, 20.0)),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        for dc in &mut self.dcs {
            dc.set_sample_rate(fs, 20.0);
        }
    }

    fn clear(&mut self) {
        for i in 0..SYMP_OPEN_STRINGS {
            self.delays[i].clear();
            self.losses[i].clear();
            self.dcs[i].clear();
        }
    }

    #[inline]
    fn process(&mut self, bridge_in: f32, pedal: f32, amount: f32, fs: f32) -> (f32, f32) {
        let drive = bridge_in * amount * pedal * 0.045;
        let damp = (1.0 - pedal).clamp(0.0, 1.0);
        let bright = (0.76 - 0.52 * damp).clamp(0.16, 0.88);
        let loss_delay = LossFilter::phase_delay_samples(bright);

        let mut out_l = 0.0_f32;
        let mut out_r = 0.0_f32;
        for i in 0..SYMP_OPEN_STRINGS {
            let hz = midi_note_to_hz(SYMP_OPEN_NOTES[i] as f32);
            let d = (fs / hz - loss_delay).clamp(2.0, (MAX_DELAY - 8) as f32);
            let raw = self.delays[i].read(d);
            // Undamped open strings ring for ~4.2 s; damped strings vanish in ~35 ms
            let tau = 4.2 * (1.0 - damp) + 0.035 * damp;
            let gain = (-1.0 / (tau * hz)).exp().clamp(0.80, 0.9990);
            let fb = self.dcs[i].process(self.losses[i].process(raw, bright, gain));
            self.delays[i].push((fb + drive).clamp(-1.5, 1.5));

            let pan = (i as f32 / (SYMP_OPEN_STRINGS - 1) as f32) * 1.2 - 0.6;
            let (gl, gr) = pan_gains(pan);
            out_l += raw * gl;
            out_r += raw * gr;
        }
        (out_l * 0.22, out_r * 0.22)
    }
}

/// Curated parameter set for `SympUnsampledGrandEngine`.
#[derive(Debug, Clone, Copy)]
pub struct UnsampledGrandPreset {
    /// Nonlinear felt hammer stiffness `K` (`0.25..=2.4`).
    pub hammer_stiffness: f32,
    /// Felt hysteresis exponent `p` (`2.1..=3.2`, soft felt ↔ concert lacquer).
    pub hammer_exponent: f32,
    /// Felt internal hysteresis damping (`0.05..=0.75`).
    pub hammer_damping: f32,
    /// Strike position along string (`0.06..=0.28`, `1/8 = 0.125` classic grand).
    pub strike_position: f32,
    /// Trichord unison detuning in cents (`0.0..=14.0`).
    pub unison_detune_cents: f32,
    /// Passive bridge coupling across the 3 unison strings (`0.0..=0.04`).
    pub unison_coupling: f32,
    /// Piano wire stiffness inharmonicity scaling `B` (`0.04..=0.95`).
    pub inharmonicity_b: f32,
    /// String high-frequency brightness (`0.22..=0.97`).
    pub string_brightness: f32,
    /// Sustain-pedal open-string & bridge sympathetic resonance (`0.0..=0.9`).
    pub sympathetic_amount: f32,
    /// 16-mode spruce soundboard blend (`0.0..=1.0`).
    pub soundboard_mix: f32,
    /// Mechanical hammer-thump & damper-release action noise (`0.0..=0.8`).
    pub action_noise: f32,
    /// Stereo perspective width (`0.0..=1.0`).
    pub stereo_width: f32,
    /// Plate reverb size (`0.2..=0.95`).
    pub reverb_size: f32,
    /// Plate reverb damping (`0.1..=0.9`).
    pub reverb_damp: f32,
    /// Plate reverb wet mix (`0.0..=0.8`).
    pub reverb_mix: f32,
    /// Metallic preparation / tack ring modulation blend (`0.0..=1.0`).
    pub prep_metallic: f32,
    /// Master output level (`0.0..=1.0`).
    pub master_gain: f32,
}

impl UnsampledGrandPreset {
    /// 0. Concert Grand 9ft — Balanced concert lacquer felt, rich trichord bloom & hall space.
    pub fn concert_grand_9ft() -> Self {
        Self {
            hammer_stiffness: 1.12,
            hammer_exponent: 2.65,
            hammer_damping: 0.18,
            strike_position: 0.125,
            unison_detune_cents: 0.90,
            unison_coupling: 0.018,
            inharmonicity_b: 0.34,
            string_brightness: 0.87,
            sympathetic_amount: 0.32,
            soundboard_mix: 0.44,
            action_noise: 0.16,
            stereo_width: 0.74,
            reverb_size: 0.74,
            reverb_damp: 0.38,
            reverb_mix: 0.28,
            prep_metallic: 0.0,
            master_gain: 0.88,
        }
    }

    /// 1. Intimate Felt Piano — Soft muffler felt, close mechanical thump, warm muted harmonics.
    pub fn intimate_felt_piano() -> Self {
        Self {
            hammer_stiffness: 0.42,
            hammer_exponent: 2.20,
            hammer_damping: 0.52,
            strike_position: 0.165,
            unison_detune_cents: 1.35,
            unison_coupling: 0.014,
            inharmonicity_b: 0.26,
            string_brightness: 0.54,
            sympathetic_amount: 0.26,
            soundboard_mix: 0.56,
            action_noise: 0.48,
            stereo_width: 0.56,
            reverb_size: 0.48,
            reverb_damp: 0.72,
            reverb_mix: 0.20,
            prep_metallic: 0.0,
            master_gain: 0.94,
        }
    }

    /// 2. Studio Upright — Shorter scale inharmonicity, tighter wooden boxiness & crisp attack.
    pub fn studio_upright() -> Self {
        Self {
            hammer_stiffness: 0.96,
            hammer_exponent: 2.55,
            hammer_damping: 0.24,
            strike_position: 0.140,
            unison_detune_cents: 1.65,
            unison_coupling: 0.020,
            inharmonicity_b: 0.52,
            string_brightness: 0.78,
            sympathetic_amount: 0.22,
            soundboard_mix: 0.58,
            action_noise: 0.32,
            stereo_width: 0.46,
            reverb_size: 0.40,
            reverb_damp: 0.54,
            reverb_mix: 0.15,
            prep_metallic: 0.0,
            master_gain: 0.90,
        }
    }

    /// 3. Honky-Tonk Detuned — Wide trichord beating, hardened hammers & saloon upright twang.
    pub fn honky_tonk_detuned() -> Self {
        Self {
            hammer_stiffness: 1.55,
            hammer_exponent: 2.85,
            hammer_damping: 0.12,
            strike_position: 0.110,
            unison_detune_cents: 9.50,
            unison_coupling: 0.010,
            inharmonicity_b: 0.64,
            string_brightness: 0.91,
            sympathetic_amount: 0.18,
            soundboard_mix: 0.48,
            action_noise: 0.36,
            stereo_width: 0.62,
            reverb_size: 0.36,
            reverb_damp: 0.48,
            reverb_mix: 0.14,
            prep_metallic: 0.08,
            master_gain: 0.86,
        }
    }

    /// 4. Baroque Harp-Piano — Crisp quill-like transient, low dispersion, bright singing upper partials.
    pub fn baroque_harp_piano() -> Self {
        Self {
            hammer_stiffness: 1.72,
            hammer_exponent: 2.95,
            hammer_damping: 0.09,
            strike_position: 0.092,
            unison_detune_cents: 0.55,
            unison_coupling: 0.012,
            inharmonicity_b: 0.16,
            string_brightness: 0.94,
            sympathetic_amount: 0.28,
            soundboard_mix: 0.52,
            action_noise: 0.28,
            stereo_width: 0.64,
            reverb_size: 0.62,
            reverb_damp: 0.34,
            reverb_mix: 0.26,
            prep_metallic: 0.12,
            master_gain: 0.86,
        }
    }

    /// 5. Cinematic Dark Grand — Deep sympathetic swell, warm felt, expansive scoring-stage space.
    pub fn cinematic_dark_grand() -> Self {
        Self {
            hammer_stiffness: 0.64,
            hammer_exponent: 2.35,
            hammer_damping: 0.38,
            strike_position: 0.155,
            unison_detune_cents: 1.20,
            unison_coupling: 0.024,
            inharmonicity_b: 0.30,
            string_brightness: 0.64,
            sympathetic_amount: 0.54,
            soundboard_mix: 0.58,
            action_noise: 0.34,
            stereo_width: 0.86,
            reverb_size: 0.88,
            reverb_damp: 0.56,
            reverb_mix: 0.46,
            prep_metallic: 0.0,
            master_gain: 0.92,
        }
    }

    /// 6. Bright Pop Grand — Lacquered concert hammers, tight punchy attack, shimmering treble cut.
    pub fn bright_pop_grand() -> Self {
        Self {
            hammer_stiffness: 1.62,
            hammer_exponent: 2.90,
            hammer_damping: 0.11,
            strike_position: 0.105,
            unison_detune_cents: 0.72,
            unison_coupling: 0.016,
            inharmonicity_b: 0.38,
            string_brightness: 0.96,
            sympathetic_amount: 0.20,
            soundboard_mix: 0.34,
            action_noise: 0.14,
            stereo_width: 0.78,
            reverb_size: 0.54,
            reverb_damp: 0.30,
            reverb_mix: 0.22,
            prep_metallic: 0.0,
            master_gain: 0.86,
        }
    }

    /// 7. Prepared Metallic Piano — Bolted/tacked strings with strong inharmonicity & metallic zing.
    pub fn prepared_metallic_piano() -> Self {
        Self {
            hammer_stiffness: 2.05,
            hammer_exponent: 3.10,
            hammer_damping: 0.07,
            strike_position: 0.078,
            unison_detune_cents: 2.80,
            unison_coupling: 0.028,
            inharmonicity_b: 0.86,
            string_brightness: 0.96,
            sympathetic_amount: 0.44,
            soundboard_mix: 0.40,
            action_noise: 0.38,
            stereo_width: 0.82,
            reverb_size: 0.70,
            reverb_damp: 0.28,
            reverb_mix: 0.30,
            prep_metallic: 0.78,
            master_gain: 0.82,
        }
    }
}

#[derive(Clone)]
struct UnsampledVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    // Nonlinear felt hammer ODE state
    hammer_active: bool,
    hammer_y: f32,
    hammer_v: f32,
    hammer_prev_delta: f32,
    hammer_mass: f32,
    hammer_k: f32,
    // Strike-position feedforward comb delay
    strike_comb: FracDelayLine,
    // Mechanical action noise envelopes (hammer strike + damper release)
    thump_env: f32,
    damper_noise_env: f32,
    // 3-string unison waveguides + loss + 4-stage cascaded allpass dispersion + DC blockers
    strings: [FracDelayLine; 3],
    losses: [LossFilter; 3],
    disps: [[Allpass1; DISP_STAGES]; 3],
    dcs: [SrDcBlocker; 3],
    // Metallic preparation soft-shaper
    prep_sat: Adaa1Tanh,
    energy_env: f32,
}

impl UnsampledVoice {
    fn new(sample_rate: f32) -> Self {
        let fs = sample_rate.max(8000.0);
        Self {
            active: false,
            held: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            hammer_active: false,
            hammer_y: 0.0,
            hammer_v: 0.0,
            hammer_prev_delta: 0.0,
            hammer_mass: 1.0,
            hammer_k: 1.0,
            strike_comb: FracDelayLine::new(),
            thump_env: 0.0,
            damper_noise_env: 0.0,
            strings: core::array::from_fn(|_| FracDelayLine::new()),
            losses: [LossFilter::new(); 3],
            disps: [[Allpass1::new(); DISP_STAGES]; 3],
            dcs: core::array::from_fn(|_| SrDcBlocker::new(fs, 15.0)),
            prep_sat: Adaa1Tanh::new(),
            energy_env: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        for dc in &mut self.dcs {
            dc.set_sample_rate(fs, 15.0);
        }
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.hammer_active = false;
        self.hammer_y = 0.0;
        self.hammer_v = 0.0;
        self.hammer_prev_delta = 0.0;
        self.strike_comb.clear();
        self.thump_env = 0.0;
        self.damper_noise_env = 0.0;
        for s in 0..3 {
            self.strings[s].clear();
            self.losses[s].clear();
            for ap in &mut self.disps[s] {
                ap.clear();
            }
            self.dcs[s].clear();
        }
        self.prep_sat.clear();
        self.energy_env = 0.0;
    }

    fn note_on(
        &mut self,
        note: u8,
        velocity: f32,
        age: u64,
        preset: &UnsampledGrandPreset,
        cal: &GrandV3Calibration,
    ) {
        let vel = velocity.clamp(0.04, 1.0);
        self.active = true;
        self.held = true;
        self.note = note;
        self.velocity = vel;
        self.age = age;

        // Register-scaled hammer mass & velocity-dependent contact stiffness (pp-to-ff bloom)
        let reg = ((note as f32 - 21.0) / 87.0).clamp(0.0, 1.0);
        self.hammer_mass = (1.42 - 0.92 * reg).clamp(0.32, 1.50);
        let vel_stiff = (cal.vel_stiff_floor + cal.vel_stiff_slope * vel).clamp(0.25, 2.20);
        self.hammer_k =
            (preset.hammer_stiffness * cal.hammer_stiffness_scale) * (0.76 + 1.22 * reg) * vel_stiff;
        self.hammer_y = 0.001;
        self.hammer_v = 0.30 + 1.55 * vel.powf(1.22);
        self.hammer_prev_delta = 0.0;
        self.hammer_active = true;

        self.thump_env = vel;
        self.damper_noise_env = 0.0;
        self.energy_env = vel;
        self.strike_comb.clear();
    }

    fn trigger_damper_release(&mut self) {
        if self.active && self.held {
            self.held = false;
            // Top octave above MIDI 88 has no dampers on a concert grand
            if self.note <= 88 {
                self.damper_noise_env = (self.energy_env * 1.4 + 0.12).clamp(0.08, 0.65);
            }
        }
    }
}

/// Zero-sample physical modeling Concert & Felt Grand Piano (`SympInstrument` + `Send`).
pub struct SympUnsampledGrandEngine {
    sample_rate: f32,
    preset: UnsampledGrandPreset,
    voices: Vec<UnsampledVoice>,
    voice_counter: u64,
    sustain_pedal: f32,
    sustain_smooth: Smoother,
    pitch_bend_semi: f32,
    sympathetic_bus: f32,
    symp_lp: f32,
    pedal_thump_env: f32,
    action_phase: f32,
    fund_lp: f32,
    residual_shaper: PitchSyncResidualShaper,
    calibration: GrandV3Calibration,
    rng: DetRng,
    symp_bank: Box<SympatheticStringBank>,
    soundboard: UnsampledSoundboard,
    body_ir_l: Box<BodyIrConvolver>,
    body_ir_r: Box<BodyIrConvolver>,
    plate: Box<PlateReverb>,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
}

impl SympUnsampledGrandEngine {
    #[inline(never)]
    fn push_voice(voices: &mut Vec<UnsampledVoice>, fs: f32) {
        voices.push(UnsampledVoice::new(fs));
    }

    #[inline(never)]
    fn alloc_symp_bank(fs: f32) -> Box<SympatheticStringBank> {
        Box::new(SympatheticStringBank::new(fs))
    }

    #[inline(never)]
    fn alloc_grand_body_ir(fs: f32) -> Box<BodyIrConvolver> {
        Box::new(BodyIrConvolver::with_ir_48k(grand_piano_ir_48k(), fs))
    }

    #[inline(never)]
    fn alloc_plate(fs: f32) -> Box<PlateReverb> {
        Box::new(PlateReverb::new(fs))
    }

    pub fn new(sample_rate: f32, preset: UnsampledGrandPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let mut voices = Vec::with_capacity(UNSAMPLED_VOICES);
        for _ in 0..UNSAMPLED_VOICES {
            Self::push_voice(&mut voices, fs);
        }
        Self {
            sample_rate: fs,
            preset,
            voices,
            voice_counter: 0,
            sustain_pedal: 0.0,
            sustain_smooth: Smoother::new(0.0, 10.0, fs),
            pitch_bend_semi: 0.0,
            sympathetic_bus: 0.0,
            symp_lp: 0.0,
            pedal_thump_env: 0.0,
            action_phase: 0.0,
            fund_lp: 0.0,
            residual_shaper: PitchSyncResidualShaper::new(fs),
            calibration: GrandV3Calibration::concert_grand(),
            rng: DetRng::new(0x554E_5341_4D50_4C01),
            symp_bank: Self::alloc_symp_bank(fs),
            soundboard: UnsampledSoundboard::new(fs),
            body_ir_l: Self::alloc_grand_body_ir(fs),
            body_ir_r: Self::alloc_grand_body_ir(fs),
            plate: Self::alloc_plate(fs),
            out_dc_l: SrDcBlocker::new(fs, 14.0),
            out_dc_r: SrDcBlocker::new(fs, 14.0),
        }
    }

    pub fn default_at(sample_rate: f32) -> Self {
        Self::new(sample_rate, UnsampledGrandPreset::concert_grand_9ft())
    }

    pub fn set_preset(&mut self, preset: UnsampledGrandPreset) {
        self.preset = preset;
    }

    #[inline]
    pub fn calibration(&self) -> &GrandV3Calibration {
        &self.calibration
    }

    #[inline]
    pub fn set_calibration(&mut self, cal: GrandV3Calibration) {
        self.calibration = cal;
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        for v in &mut self.voices {
            v.set_sample_rate(fs);
        }
        self.sustain_smooth.set_time_ms(10.0, fs);
        self.symp_bank.set_sample_rate(fs);
        self.soundboard.configure(fs);
        self.body_ir_l.load_ir_48k(grand_piano_ir_48k(), fs);
        self.body_ir_r.load_ir_48k(grand_piano_ir_48k(), fs);
        self.residual_shaper.set_sample_rate(fs);
        self.plate.set_sample_rate(fs);
        self.out_dc_l.set_sample_rate(fs, 14.0);
        self.out_dc_r.set_sample_rate(fs, 14.0);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.sustain_pedal = 0.0;
        self.sustain_smooth.reset(0.0);
        self.pitch_bend_semi = 0.0;
        self.sympathetic_bus = 0.0;
        self.symp_lp = 0.0;
        self.pedal_thump_env = 0.0;
        self.action_phase = 0.0;
        self.fund_lp = 0.0;
        self.residual_shaper.clear();
        self.symp_bank.clear();
        self.soundboard.clear();
        self.body_ir_l.clear();
        self.body_ir_r.clear();
        self.plate.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0001 {
                    self.release_note(note);
                    return;
                }
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let age = self.voice_counter;
                let mut slot = 0usize;
                let mut best_score = f32::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    let score = if v.note == note {
                        -1.0
                    } else {
                        v.energy_env + (v.age as f32) * 1e-9
                    };
                    if score < best_score {
                        best_score = score;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age, &self.preset, &self.calibration);
            }
            SympEventKind::NoteOff { note } => {
                self.release_note(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                if cc == 64 {
                    let prev = self.sustain_pedal;
                    let next = value.clamp(0.0, 1.0);
                    if (next - prev).abs() > 0.25 {
                        self.pedal_thump_env = (next - prev).abs().clamp(0.2, 0.8);
                    }
                    self.sustain_pedal = next;
                    self.sustain_smooth.set_target(next);
                }
            }
            _ => {}
        }
    }

    fn release_note(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.trigger_damper_release();
            }
        }
    }

    /// Zero-allocation, sample-accurate polyphonic grand piano rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let fs = self.sample_rate;
        let thump_decay = sr_decay(0.010, fs);
        let damper_noise_decay = sr_decay(0.022, fs);
        let pedal_thump_decay = sr_decay(0.032, fs);
        let env_decay = sr_decay(0.035, fs);
        let symp_pole = lp_pole(2400.0, fs);
        let res_params = self.calibration.residual_params();
        let cal = self.calibration;
        // 2x sub-stepped Hunt-Crossley/Stulov felt hammer integration
        let dt_sub = (48_000.0 / (2.0 * fs)) * 0.040;
        let sr_impulse_scale = (48_000.0 / fs).clamp(0.25, 2.0);
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let pedal = self.sustain_smooth.next().clamp(0.0, 1.0);
            let symp_in = self.symp_lp * self.preset.sympathetic_amount * (0.10 + 0.90 * pedal);
            let mut bridge_sum = 0.0_f32;
            let mut dry_l = 0.0_f32;
            let mut dry_r = 0.0_f32;
            let mut max_action_env = 0.0_f32;
            let mut dom_f0 = 220.0_f32;
            let mut dom_energy = 0.0_f32;

            // Subtle damper-bar lift/drop thump envelope when CC64 moves
            self.pedal_thump_env *= pedal_thump_decay;
            let white = self.rng.next_bipolar();

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let reg = ((v.note as f32 - 21.0) / 87.0).clamp(0.0, 1.0);
                let inharm_b = (self.preset.inharmonicity_b * cal.inharmonicity_scale).clamp(0.02, 1.20);
                // Subtle Railsback stretch at extreme bass & treble
                let railsback_cents = if reg > 0.65 {
                    (reg - 0.65) * (reg - 0.65) * 28.0 * inharm_b
                } else if reg < 0.25 {
                    -(0.25 - reg) * (0.25 - reg) * 18.0 * inharm_b
                } else {
                    0.0
                };
                let midi_f = v.note as f32 + self.pitch_bend_semi + railsback_cents * 0.01;

                // Asymmetric 3-string trichord detuning (cents -> semitones)
                let dt_semi = self.preset.unison_detune_cents * 0.01;
                let freqs = [
                    midi_note_to_hz(midi_f - dt_semi * 0.55),
                    midi_note_to_hz(midi_f),
                    midi_note_to_hz(midi_f + dt_semi * 0.65),
                ];

                if v.energy_env > dom_energy {
                    dom_energy = v.energy_env;
                    dom_f0 = freqs[1];
                }

                // Pitch-scaled inharmonicity B -> 4-stage cascaded allpass dispersion coeff
                let b_pitch = 0.12 + 0.72 * reg * reg + 0.16 * (1.0 - reg) * (1.0 - reg);
                let disp_c = (inharm_b * b_pitch * 0.52).clamp(0.015, 0.56);
                let disp_delay = (DISP_STAGES as f32) * Allpass1::phase_delay_samples(disp_c);

                // Damper mechanics: top octave above MIDI 88 is naturally undamped
                let has_damper = v.note <= 88;
                let damper = if v.held || !has_damper {
                    0.0
                } else {
                    (1.0 - pedal).clamp(0.0, 1.0)
                };

                // Velocity-dependent brightness & damper HF absorption (pp-to-ff bloom)
                let floor_b = cal.vel_bright_floor.clamp(0.35, 0.98);
                let vel_bright = floor_b + (1.0 - floor_b) * v.velocity;
                let base_bright = (self.preset.string_brightness * cal.brightness_scale * vel_bright
                    - 0.20 * reg)
                    .clamp(0.18, 0.97);
                let bright = (base_bright * (1.0 - 0.58 * damper)).clamp(0.10, 0.97);
                let loss_delay = LossFilter::phase_delay_samples(bright);

                // Sample-rate-invariant RT60 per register
                let tau_ring = (8.2 - 5.8 * reg).clamp(1.1, 9.0);
                let tau_eff = tau_ring * (1.0 - damper) + 0.050 * damper;

                let mut raw = [0.0_f32; 3];
                let mut gains = [0.0_f32; 3];
                for s in 0..3 {
                    // Slight per-string decay spread for organic Weinreich aftersound
                    let tau_s = tau_eff * (1.0 + 0.045 * (s as f32 - 1.0));
                    gains[s] = (-1.0 / (tau_s * freqs[s].max(24.0))).exp().clamp(0.84, 0.9994);
                    let delay_len =
                        (fs / freqs[s] - disp_delay - loss_delay).clamp(2.0, (MAX_DELAY - 8) as f32);
                    raw[s] = v.strings[s].read(delay_len);
                }

                // Nonlinear felt hammer-string interaction: F = K * delta^p * (1 + alpha * delta_dot)
                let mut hammer_force = 0.0_f32;
                if v.hammer_active {
                    let y_string = (raw[0] + raw[1] + raw[2]) * (1.0 / 3.0);
                    let p_exp = (self.preset.hammer_exponent + cal.hammer_exponent_offset).clamp(1.9, 3.5);
                    let h_damp_coeff = (self.preset.hammer_damping * cal.hammer_damping_scale).clamp(0.02, 1.0);
                    for _ in 0..2 {
                        let delta = (v.hammer_y - y_string).max(0.0);
                        let delta_dot = (delta - v.hammer_prev_delta) / dt_sub.max(1e-4);
                        v.hammer_prev_delta = delta;
                        if delta > 0.0 {
                            let h_damp = (1.0 + h_damp_coeff * delta_dot).clamp(0.15, 2.6);
                            let f_hc = (v.hammer_k * delta.powf(p_exp) * h_damp).min(2.4);
                            hammer_force += f_hc * 0.5;
                            v.hammer_v -= (f_hc / v.hammer_mass) * dt_sub;
                        }
                        v.hammer_y += v.hammer_v * dt_sub;
                        if v.hammer_y < y_string && v.hammer_v < 0.0 {
                            v.hammer_active = false;
                            break;
                        }
                    }
                }

                // Strike-position feedforward comb shapes excitation harmonics (1/8th length notch)
                let strike_pos = (self.preset.strike_position * cal.strike_position_scale).clamp(0.05, 0.30);
                let comb_d = ((fs / freqs[1].max(24.0)) * strike_pos)
                    .clamp(1.5, (MAX_DELAY - 8) as f32);
                v.strike_comb.push(hammer_force);
                let comb_force = hammer_force - 0.62 * v.strike_comb.read(comb_d);

                // Mechanical hammer-thump + damper-release envelopes (transient impulse only)
                v.thump_env *= thump_decay;
                v.damper_noise_env *= damper_noise_decay;
                max_action_env = max_action_env.max(
                    v.thump_env + v.damper_noise_env * (cal.damper_noise_gain / cal.thump_gain.max(1e-3)),
                );

                // Optional metallic preparation / tack buzz
                let exc_base = comb_force * 0.25 * sr_impulse_scale
                    + symp_in * (1.0 - damper) * 0.022;
                let exc = if self.preset.prep_metallic > 1e-4 {
                    let m = self.preset.prep_metallic.clamp(0.0, 1.0);
                    let raw_sum = (raw[0] + raw[1] + raw[2]) * 0.3333;
                    let zing = v.prep_sat.process(raw_sum * (1.0 + 4.5 * m)) - raw_sum;
                    exc_base + zing * m * 0.06
                } else {
                    exc_base
                };

                // Feedback filtering: Loss -> 4-stage Allpass dispersion -> DC blocker
                let mut fb = [0.0_f32; 3];
                for s in 0..3 {
                    let mut y = v.losses[s].process(raw[s], bright, gains[s]);
                    for ap in &mut v.disps[s] {
                        y = ap.process(y, disp_c);
                    }
                    fb[s] = v.dcs[s].process(y);
                }

                // Passive 3-string bridge coupling matrix: sum of weights = (1 - 2c) + c + c = 1
                let cpl = self.preset.unison_coupling.clamp(0.0, 0.04);
                let diag = 1.0 - 2.0 * cpl;
                let exc_scales = [1.0, 0.98, 0.95];
                for s in 0..3 {
                    let o1 = (s + 1) % 3;
                    let o2 = (s + 2) % 3;
                    let next_s = (diag * fb[s] + cpl * (fb[o1] + fb[o2]) + exc * exc_scales[s])
                        .clamp(-2.0, 2.0);
                    v.strings[s].push(next_s);
                }

                // Smoothly blend 3rd string in above bass (authentic bichord bass -> trichord mid/treble)
                let tri_w = ((v.note as f32 - 36.0) / 14.0).clamp(0.25, 1.0);
                let norm = 1.0 / (2.0 + tri_w);
                let voice_sig = (raw[0] + raw[1] + raw[2] * tri_w) * norm;

                v.energy_env = v.energy_env * env_decay + voice_sig.abs() * (1.0 - env_decay);
                if !v.hammer_active
                    && !v.held
                    && v.energy_env < 2e-5
                    && v.thump_env < 1e-5
                    && v.damper_noise_env < 1e-5
                {
                    v.active = false;
                }

                bridge_sum += voice_sig;

                // Player-perspective stereo panning (bass left -> treble right)
                let key_pan =
                    ((v.note as f32 - 60.0) / 42.0).clamp(-1.0, 1.0) * self.preset.stereo_width;
                let (gl, gr) = pan_gains(key_pan);
                dry_l += voice_sig * gl;
                dry_r += voice_sig * gr;
            }

            // Transient-only hammer thump & damper-release action noise via PitchSyncResidualShaper
            // (strict sustain floor <= -45 dB below fundamental)
            self.action_phase += TAU * dom_f0 / fs;
            if self.action_phase >= TAU {
                self.action_phase -= TAU;
            }
            let fund_pole = lp_pole((dom_f0 * 1.35).clamp(40.0, fs * 0.40), fs);
            self.fund_lp = (1.0 - fund_pole) * bridge_sum + fund_pole * self.fund_lp;
            let fund_rms = self.fund_lp.abs() * 1.1;

            let total_action_env = (max_action_env + self.pedal_thump_env * 0.5).clamp(0.0, 2.0);
            let action_res = if self.preset.action_noise > 1e-4 && total_action_env > 1e-5 {
                let depth = (self.preset.action_noise * total_action_env.min(1.0)).clamp(0.0, 1.0);
                self.residual_shaper.process(
                    white,
                    dom_f0,
                    self.action_phase,
                    fund_rms,
                    total_action_env,
                    depth,
                    &res_params,
                    fs,
                )
            } else {
                0.0
            };

            let dry_l_act = dry_l + action_res * 0.7071;
            let dry_r_act = dry_r + action_res * 0.7071;

            // Shared bridge sympathetic bus + dedicated 12-string open-string sympathetic bank
            self.sympathetic_bus = bridge_sum * 0.28 + action_res * 0.5;
            self.symp_lp = (1.0 - symp_pole) * self.sympathetic_bus + symp_pole * self.symp_lp;
            let (symp_l, symp_r) = self.symp_bank.process(
                self.symp_lp,
                pedal,
                self.preset.sympathetic_amount,
                fs,
            );

            // Boxed dual L/R deconvolved concert grand soundboard IR + 16-mode spruce soundboard
            let (sb_l, sb_r) = self.soundboard.process(bridge_sum + action_res * 0.5);
            let ir_l = self.body_ir_l.process_sample(dry_l_act);
            let ir_r = self.body_ir_r.process_sample(dry_r_act);
            let sbm = self.preset.soundboard_mix.clamp(0.0, 1.0);
            let ir_w = cal.body_ir_mix.clamp(0.0, 1.0);
            let board_l = ir_l * ir_w * 0.74 + sb_l * 1.42 * (1.0 - 0.55 * ir_w);
            let board_r = ir_r * ir_w * 0.74 + sb_r * 1.42 * (1.0 - 0.55 * ir_w);
            let mix_l = dry_l_act * (1.0 - 0.34 * sbm) + board_l * sbm + symp_l;
            let mix_r = dry_r_act * (1.0 - 0.34 * sbm) + board_r * sbm + symp_r;

            // Concert / Studio Plate Reverb
            let (pl, pr) =
                self.plate
                    .process(mix_l, mix_r, self.preset.reverb_size, self.preset.reverb_damp);
            let pm = self.preset.reverb_mix.clamp(0.0, 1.0);
            let l = (mix_l * (1.0 - 0.30 * pm) + pl * pm) * self.preset.master_gain * 0.68;
            let r = (mix_r * (1.0 - 0.30 * pm) + pr * pm) * self.preset.master_gain * 0.68;

            out_l[i] = soft_limit(self.out_dc_l.process(l));
            out_r[i] = soft_limit(self.out_dc_r.process(r));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

pub const UNSAMPLED_GRAND_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Hammer Stiffness", "Hammer", 0.25, 2.40, 1.12, "", false),
    ParamSpec::new(1, "Felt Exponent", "Hammer", 2.10, 3.20, 2.65, "", false),
    ParamSpec::new(2, "Hammer Damping", "Hammer", 0.05, 0.75, 0.18, "", false),
    ParamSpec::new(3, "Strike Position", "Hammer", 0.06, 0.28, 0.125, "", false),
    ParamSpec::new(4, "Unison Detune", "Strings", 0.0, 14.0, 0.90, "ct", false),
    ParamSpec::new(5, "Unison Coupling", "Strings", 0.0, 0.04, 0.018, "", false),
    ParamSpec::new(6, "Inharmonicity B", "Strings", 0.04, 0.95, 0.34, "", false),
    ParamSpec::new(7, "Brightness", "Strings", 0.22, 0.97, 0.87, "", false),
    ParamSpec::new(8, "Sympathetic Reso", "Body", 0.0, 0.90, 0.32, "", false),
    ParamSpec::new(9, "Soundboard Mix", "Body", 0.0, 1.0, 0.44, "", false),
    ParamSpec::new(10, "Action Noise", "Action", 0.0, 0.80, 0.16, "", false),
    ParamSpec::new(11, "Prepared Metal", "Strings", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(12, "Stereo Width", "Space", 0.0, 1.0, 0.74, "", false),
    ParamSpec::new(13, "Reverb Size", "Space", 0.20, 0.95, 0.74, "", false),
    ParamSpec::new(14, "Reverb Mix", "Space", 0.0, 0.80, 0.28, "", false),
    ParamSpec::new(15, "Master", "Out", 0.0, 1.0, 0.88, "", false),
];

pub const UNSAMPLED_GRAND_PRESETS: &[(&str, &str)] = &[
    ("Concert Grand 9ft", "Acoustic Piano"),
    ("Intimate Felt Piano", "Felt Piano"),
    ("Studio Upright", "Upright Piano"),
    ("Honky-Tonk Detuned", "Vintage Piano"),
    ("Baroque Harp-Piano", "Historical Keys"),
    ("Cinematic Dark Grand", "Cinematic Piano"),
    ("Bright Pop Grand", "Pop Piano"),
    ("Prepared Metallic Piano", "Prepared Piano"),
];

impl SympInstrument for SympUnsampledGrandEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.unsampled_grand"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Unsampled Grand"
    }
    fn category(&self) -> &'static str {
        "Keys"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        UNSAMPLED_GRAND_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.hammer_stiffness,
            1 => self.preset.hammer_exponent,
            2 => self.preset.hammer_damping,
            3 => self.preset.strike_position,
            4 => self.preset.unison_detune_cents,
            5 => self.preset.unison_coupling,
            6 => self.preset.inharmonicity_b,
            7 => self.preset.string_brightness,
            8 => self.preset.sympathetic_amount,
            9 => self.preset.soundboard_mix,
            10 => self.preset.action_noise,
            11 => self.preset.prep_metallic,
            12 => self.preset.stereo_width,
            13 => self.preset.reverb_size,
            14 => self.preset.reverb_mix,
            15 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = UNSAMPLED_GRAND_PARAM_SPECS.get(id as usize) else {
            return;
        };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.hammer_stiffness = v,
            1 => self.preset.hammer_exponent = v,
            2 => self.preset.hammer_damping = v,
            3 => self.preset.strike_position = v,
            4 => self.preset.unison_detune_cents = v,
            5 => self.preset.unison_coupling = v,
            6 => self.preset.inharmonicity_b = v,
            7 => self.preset.string_brightness = v,
            8 => self.preset.sympathetic_amount = v,
            9 => self.preset.soundboard_mix = v,
            10 => self.preset.action_noise = v,
            11 => self.preset.prep_metallic = v,
            12 => self.preset.stereo_width = v,
            13 => self.preset.reverb_size = v,
            14 => self.preset.reverb_mix = v,
            15 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        UNSAMPLED_GRAND_PRESETS.len()
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(UNSAMPLED_GRAND_PRESETS.len() - 1);
        let (name, category) = UNSAMPLED_GRAND_PRESETS[idx];
        PresetMeta {
            index: idx,
            name,
            category,
            author: "SYMP Factory",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let p = match index.min(UNSAMPLED_GRAND_PRESETS.len() - 1) {
            0 => UnsampledGrandPreset::concert_grand_9ft(),
            1 => UnsampledGrandPreset::intimate_felt_piano(),
            2 => UnsampledGrandPreset::studio_upright(),
            3 => UnsampledGrandPreset::honky_tonk_detuned(),
            4 => UnsampledGrandPreset::baroque_harp_piano(),
            5 => UnsampledGrandPreset::cinematic_dark_grand(),
            6 => UnsampledGrandPreset::bright_pop_grand(),
            _ => UnsampledGrandPreset::prepared_metallic_piano(),
        };
        self.set_preset(p);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        SympUnsampledGrandEngine::set_sample_rate(self, sr);
    }

    fn reset(&mut self) {
        SympUnsampledGrandEngine::reset(self);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympUnsampledGrandEngine::process(self, events, out_l, out_r);
    }
}

// ============================================================================
// 2. SympPipaPluckEngine — Physical Plucked World & Acoustic Strings (12 Voices)
// ============================================================================

const PIPA_VOICES: usize = 12;
const SOUNDBOX_MODES: usize = 12;

/// 12-mode wooden soundbox modal resonator table (scaled by `body_size`): `(freq_hz, q, gain, pan)`.
const WOOD_SOUNDBOX_TABLE: [(f32, f32, f32, f32); SOUNDBOX_MODES] = [
    (118.0, 10.5, 0.92, -0.30),
    (186.0, 12.0, 1.05, 0.28),
    (272.0, 11.5, 0.96, -0.40),
    (385.0, 10.5, 0.88, 0.36),
    (528.0, 10.0, 0.82, -0.25),
    (715.0, 9.5, 0.76, 0.32),
    (960.0, 9.0, 0.70, -0.44),
    (1285.0, 8.5, 0.62, 0.42),
    (1710.0, 8.0, 0.52, -0.32),
    (2260.0, 7.5, 0.44, 0.30),
    (2980.0, 7.0, 0.34, -0.22),
    (3840.0, 6.5, 0.24, 0.22),
];

#[derive(Clone)]
struct WoodSoundbox {
    sample_rate: f32,
    size: f32,
    b0: [f32; SOUNDBOX_MODES],
    c1: [f32; SOUNDBOX_MODES],
    c2: [f32; SOUNDBOX_MODES],
    y1: [f32; SOUNDBOX_MODES],
    y2: [f32; SOUNDBOX_MODES],
    pan_l: [f32; SOUNDBOX_MODES],
    pan_r: [f32; SOUNDBOX_MODES],
}

impl WoodSoundbox {
    fn new(sample_rate: f32, size: f32) -> Self {
        let mut sb = Self {
            sample_rate: sample_rate.max(8000.0),
            size: size.clamp(0.4, 2.0),
            b0: [0.0; SOUNDBOX_MODES],
            c1: [0.0; SOUNDBOX_MODES],
            c2: [0.0; SOUNDBOX_MODES],
            y1: [0.0; SOUNDBOX_MODES],
            y2: [0.0; SOUNDBOX_MODES],
            pan_l: [0.0; SOUNDBOX_MODES],
            pan_r: [0.0; SOUNDBOX_MODES],
        };
        sb.configure(sample_rate, size);
        sb
    }

    fn configure(&mut self, sample_rate: f32, size: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.size = size.clamp(0.4, 2.0);
        let nyq = self.sample_rate * 0.44;
        // Larger body_size lowers modal frequencies (baritone oud / concert harp vs. crisp pipa)
        let f_scale = 1.0 / self.size;
        for (i, &(f_raw, q, gain, pan)) in WOOD_SOUNDBOX_TABLE.iter().enumerate() {
            let f = (f_raw * f_scale).clamp(42.0, nyq);
            let w0 = TAU * f / self.sample_rate;
            let bw = f / q.max(3.0);
            let r = (-PI * bw / self.sample_rate).exp().clamp(0.45, 0.9982);
            self.b0[i] = (1.0 - r) * gain * 0.22;
            self.c1[i] = 2.0 * r * w0.cos();
            self.c2[i] = -(r * r);
            let (gl, gr) = pan_gains(pan);
            self.pan_l[i] = gl;
            self.pan_r[i] = gr;
        }
    }

    fn clear(&mut self) {
        self.y1.fill(0.0);
        self.y2.fill(0.0);
    }

    #[inline]
    fn process(&mut self, x: f32) -> (f32, f32) {
        let mut l = 0.0_f32;
        let mut r = 0.0_f32;
        for i in 0..SOUNDBOX_MODES {
            let y = self.b0[i] * x + self.c1[i] * self.y1[i] + self.c2[i] * self.y2[i];
            self.y2[i] = self.y1[i];
            self.y1[i] = y;
            l += y * self.pan_l[i];
            r += y * self.pan_r[i];
        }
        (l, r)
    }
}

/// Curated parameter set for `SympPipaPluckEngine`.
#[derive(Debug, Clone, Copy)]
pub struct PipaPluckPreset {
    /// Pick position along the string (`0.05..=0.46`, low = nasal bridge twang, high = warm neck).
    pub pick_position: f32,
    /// Pick stiffness / plectrum hardness (`0.15..=1.0`, fingernail/plectrum vs. flesh).
    pub pick_hardness: f32,
    /// Nonlinear bridge-buzz / jawari barrier intensity (`0.0..=1.0`).
    pub bridge_buzz: f32,
    /// Fret-slide attack pitch scoop in semitones (`-2.0..=2.0`, e.g. `-0.45` upward scoop).
    pub fret_slide_semi: f32,
    /// Fret-slide time constant in milliseconds (`4.0..=180.0`).
    pub fret_slide_ms: f32,
    /// String high-frequency sustain brightness (`0.25..=0.96`).
    pub string_brightness: f32,
    /// Natural sustain RT60 in seconds (`0.5..=7.5`).
    pub decay_seconds: f32,
    /// Stiffness dispersion coefficient (`0.0..=0.55`).
    pub dispersion: f32,
    /// Double-course / paired-string detune in cents (`0.0..=18.0`).
    pub course_detune_cents: f32,
    /// Secondary course / sympathetic string mix (`0.0..=1.0`).
    pub course_mix: f32,
    /// Pipa *lun-zhi* tremolo re-pluck rate in Hz (`4.0..=18.0`).
    pub tremolo_rate_hz: f32,
    /// Pipa *lun-zhi* tremolo depth (`0.0..=1.0`, `0.0` = single pluck).
    pub tremolo_depth: f32,
    /// Wooden soundbox size scaling (`0.55..=1.65`, small pear pipa ↔ large harp/oud).
    pub body_size: f32,
    /// Wooden soundbox modal body blend (`0.0..=1.0`).
    pub body_mix: f32,
    /// Sympathetic open-string bridge coupling (`0.0..=0.8`).
    pub sympathetic: f32,
    /// Stereo plate reverb mix (`0.0..=0.75`).
    pub reverb_mix: f32,
    /// Stereo plate reverb size (`0.2..=0.92`).
    pub reverb_size: f32,
    /// Master output level (`0.0..=1.0`).
    pub master_gain: f32,
}

impl PipaPluckPreset {
    /// 0. Electric Pipa Concert — Crisp bridge snap, subtle fret scoop, electric-acoustic clarity.
    pub fn electric_pipa_concert() -> Self {
        Self {
            pick_position: 0.11,
            pick_hardness: 0.88,
            bridge_buzz: 0.42,
            fret_slide_semi: -0.35,
            fret_slide_ms: 28.0,
            string_brightness: 0.88,
            decay_seconds: 2.8,
            dispersion: 0.18,
            course_detune_cents: 1.8,
            course_mix: 0.28,
            tremolo_rate_hz: 11.5,
            tremolo_depth: 0.0,
            body_size: 0.78,
            body_mix: 0.42,
            sympathetic: 0.24,
            reverb_mix: 0.24,
            reverb_size: 0.62,
            master_gain: 0.88,
        }
    }

    /// 1. Traditional Pipa Tremolo — Classic *lun-zhi* rapid re-plucking with fret-bridge buzz.
    pub fn traditional_pipa_tremolo() -> Self {
        Self {
            pick_position: 0.10,
            pick_hardness: 0.92,
            bridge_buzz: 0.54,
            fret_slide_semi: -0.25,
            fret_slide_ms: 22.0,
            string_brightness: 0.86,
            decay_seconds: 2.2,
            dispersion: 0.22,
            course_detune_cents: 2.2,
            course_mix: 0.24,
            tremolo_rate_hz: 12.8,
            tremolo_depth: 0.72,
            body_size: 0.74,
            body_mix: 0.56,
            sympathetic: 0.20,
            reverb_mix: 0.26,
            reverb_size: 0.58,
            master_gain: 0.86,
        }
    }

    /// 2. Concert Harp — Pure finger pluck near mid-string, lush long decay & sympathetic bloom.
    pub fn concert_harp() -> Self {
        Self {
            pick_position: 0.36,
            pick_hardness: 0.42,
            bridge_buzz: 0.0,
            fret_slide_semi: 0.0,
            fret_slide_ms: 10.0,
            string_brightness: 0.84,
            decay_seconds: 6.2,
            dispersion: 0.08,
            course_detune_cents: 0.6,
            course_mix: 0.18,
            tremolo_rate_hz: 8.0,
            tremolo_depth: 0.0,
            body_size: 1.38,
            body_mix: 0.54,
            sympathetic: 0.48,
            reverb_mix: 0.38,
            reverb_size: 0.78,
            master_gain: 0.90,
        }
    }

    /// 3. Nylon Classical Guitar — Warm gut/nylon fingerstyle, round cedar soundbox.
    pub fn nylon_classical_guitar() -> Self {
        Self {
            pick_position: 0.30,
            pick_hardness: 0.48,
            bridge_buzz: 0.04,
            fret_slide_semi: -0.08,
            fret_slide_ms: 14.0,
            string_brightness: 0.72,
            decay_seconds: 3.4,
            dispersion: 0.06,
            course_detune_cents: 0.4,
            course_mix: 0.08,
            tremolo_rate_hz: 8.0,
            tremolo_depth: 0.0,
            body_size: 1.18,
            body_mix: 0.62,
            sympathetic: 0.14,
            reverb_mix: 0.26,
            reverb_size: 0.56,
            master_gain: 0.92,
        }
    }

    /// 4. Steel Acoustic Folk — Crisp plectrum snap, bright bronze-wound shimmer & dreadnought body.
    pub fn steel_acoustic_folk() -> Self {
        Self {
            pick_position: 0.19,
            pick_hardness: 0.84,
            bridge_buzz: 0.08,
            fret_slide_semi: -0.10,
            fret_slide_ms: 12.0,
            string_brightness: 0.92,
            decay_seconds: 4.1,
            dispersion: 0.20,
            course_detune_cents: 1.1,
            course_mix: 0.16,
            tremolo_rate_hz: 8.0,
            tremolo_depth: 0.0,
            body_size: 1.24,
            body_mix: 0.54,
            sympathetic: 0.22,
            reverb_mix: 0.22,
            reverb_size: 0.54,
            master_gain: 0.88,
        }
    }

    /// 5. Japanese Koto — Ivory *tsume* pick near bridge, expressive pitch bend, paulownia body.
    pub fn japanese_koto() -> Self {
        Self {
            pick_position: 0.13,
            pick_hardness: 0.86,
            bridge_buzz: 0.24,
            fret_slide_semi: -0.65,
            fret_slide_ms: 48.0,
            string_brightness: 0.86,
            decay_seconds: 3.8,
            dispersion: 0.14,
            course_detune_cents: 1.4,
            course_mix: 0.22,
            tremolo_rate_hz: 9.0,
            tremolo_depth: 0.0,
            body_size: 1.08,
            body_mix: 0.58,
            sympathetic: 0.34,
            reverb_mix: 0.32,
            reverb_size: 0.70,
            master_gain: 0.88,
        }
    }

    /// 6. Sitar Jawari — Strong curved-bridge jawari buzz, sympathetic *taraf* shimmer & meend glide.
    pub fn sitar_jawari() -> Self {
        Self {
            pick_position: 0.09,
            pick_hardness: 0.90,
            bridge_buzz: 0.88,
            fret_slide_semi: -0.85,
            fret_slide_ms: 72.0,
            string_brightness: 0.92,
            decay_seconds: 4.8,
            dispersion: 0.26,
            course_detune_cents: 4.2,
            course_mix: 0.52,
            tremolo_rate_hz: 8.0,
            tremolo_depth: 0.0,
            body_size: 1.12,
            body_mix: 0.50,
            sympathetic: 0.64,
            reverb_mix: 0.34,
            reverb_size: 0.74,
            master_gain: 0.84,
        }
    }

    /// 7. Baritone Oud — Fretless paired double courses, warm pear bowl resonance, subtle slide.
    pub fn baritone_oud() -> Self {
        Self {
            pick_position: 0.24,
            pick_hardness: 0.64,
            bridge_buzz: 0.12,
            fret_slide_semi: -0.40,
            fret_slide_ms: 42.0,
            string_brightness: 0.68,
            decay_seconds: 2.9,
            dispersion: 0.10,
            course_detune_cents: 5.5,
            course_mix: 0.74,
            tremolo_rate_hz: 9.5,
            tremolo_depth: 0.0,
            body_size: 1.46,
            body_mix: 0.66,
            sympathetic: 0.22,
            reverb_mix: 0.28,
            reverb_size: 0.62,
            master_gain: 0.90,
        }
    }
}

#[derive(Clone)]
struct PipaVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    // Pluck excitation burst + pick-position comb + hardness lowpass
    pluck_samples_left: usize,
    pluck_total_samples: usize,
    pluck_lp: f32,
    pick_comb: FracDelayLine,
    // Fret-slide pitch bend trajectory (decays smoothly to 0.0)
    slide_semi: f32,
    // Optional lun-zhi tremolo re-pluck phase
    trem_phase: f32,
    // Dual-course waveguides (primary + paired/sympathetic course)
    str_a: FracDelayLine,
    str_b: FracDelayLine,
    loss_a: LossFilter,
    loss_b: LossFilter,
    disp_a1: Allpass1,
    disp_a2: Allpass1,
    disp_b1: Allpass1,
    dc_a: SrDcBlocker,
    dc_b: SrDcBlocker,
    // Anti-aliased bridge-buzz / jawari nonlinearity
    buzz_sat: Adaa1Tanh,
    energy_env: f32,
}

impl PipaVoice {
    fn new(sample_rate: f32) -> Self {
        let fs = sample_rate.max(8000.0);
        Self {
            active: false,
            held: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            pluck_samples_left: 0,
            pluck_total_samples: 1,
            pluck_lp: 0.0,
            pick_comb: FracDelayLine::new(),
            slide_semi: 0.0,
            trem_phase: 0.0,
            str_a: FracDelayLine::new(),
            str_b: FracDelayLine::new(),
            loss_a: LossFilter::new(),
            loss_b: LossFilter::new(),
            disp_a1: Allpass1::new(),
            disp_a2: Allpass1::new(),
            disp_b1: Allpass1::new(),
            dc_a: SrDcBlocker::new(fs, 18.0),
            dc_b: SrDcBlocker::new(fs, 18.0),
            buzz_sat: Adaa1Tanh::new(),
            energy_env: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.dc_a.set_sample_rate(fs, 18.0);
        self.dc_b.set_sample_rate(fs, 18.0);
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.pluck_samples_left = 0;
        self.pluck_total_samples = 1;
        self.pluck_lp = 0.0;
        self.pick_comb.clear();
        self.slide_semi = 0.0;
        self.trem_phase = 0.0;
        self.str_a.clear();
        self.str_b.clear();
        self.loss_a.clear();
        self.loss_b.clear();
        self.disp_a1.clear();
        self.disp_a2.clear();
        self.disp_b1.clear();
        self.dc_a.clear();
        self.dc_b.clear();
        self.buzz_sat.clear();
        self.energy_env = 0.0;
    }

    fn trigger_pluck(&mut self, fs: f32, hz: f32, preset: &PipaPluckPreset, strength: f32) {
        // Pluck burst duration ~ 0.65..1.15 cycles (clamped to 18..180 samples at 48 kHz)
        let cycle = (fs / hz.max(30.0)).clamp(16.0, 240.0);
        let dur_scale = 1.10 - 0.45 * preset.pick_hardness.clamp(0.0, 1.0);
        let burst = ((cycle * dur_scale) as usize).clamp(12, 220);
        self.pluck_samples_left = burst;
        self.pluck_total_samples = burst;
        self.energy_env = self.energy_env.max(strength);
    }

    fn note_on(
        &mut self,
        note: u8,
        velocity: f32,
        age: u64,
        fs: f32,
        preset: &PipaPluckPreset,
    ) {
        let vel = velocity.clamp(0.05, 1.0);
        self.active = true;
        self.held = true;
        self.note = note;
        self.velocity = vel;
        self.age = age;
        self.slide_semi = preset.fret_slide_semi.clamp(-2.0, 2.0);
        self.trem_phase = 0.0;
        self.pluck_lp = 0.0;
        self.pick_comb.clear();

        let hz = midi_note_to_hz(note as f32);
        self.trigger_pluck(fs, hz, preset, vel);
    }
}

/// Physical Plucked World & Acoustic Strings Engine (`SympInstrument` + `Send`).
pub struct SympPipaPluckEngine {
    sample_rate: f32,
    preset: PipaPluckPreset,
    voices: Vec<PipaVoice>,
    voice_counter: u64,
    sustain_pedal: f32,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    vib_phase: f32,
    symp_bus: f32,
    symp_lp: f32,
    rng: DetRng,
    soundbox: WoodSoundbox,
    plate: Box<PlateReverb>,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
}

impl SympPipaPluckEngine {
    pub fn new(sample_rate: f32, preset: PipaPluckPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let mut voices = Vec::with_capacity(PIPA_VOICES);
        for _ in 0..PIPA_VOICES {
            voices.push(PipaVoice::new(fs));
        }
        Self {
            sample_rate: fs,
            preset,
            voices,
            voice_counter: 0,
            sustain_pedal: 0.0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            vib_phase: 0.0,
            symp_bus: 0.0,
            symp_lp: 0.0,
            rng: DetRng::new(0x5049_5041_504C_5502),
            soundbox: WoodSoundbox::new(fs, preset.body_size),
            plate: Box::new(PlateReverb::new(fs)),
            out_dc_l: SrDcBlocker::new(fs, 16.0),
            out_dc_r: SrDcBlocker::new(fs, 16.0),
        }
    }

    pub fn default_at(sample_rate: f32) -> Self {
        Self::new(sample_rate, PipaPluckPreset::electric_pipa_concert())
    }

    pub fn set_preset(&mut self, preset: PipaPluckPreset) {
        let size_changed = (self.preset.body_size - preset.body_size).abs() > 1e-4;
        self.preset = preset;
        if size_changed {
            self.soundbox.configure(self.sample_rate, preset.body_size);
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        for v in &mut self.voices {
            v.set_sample_rate(fs);
        }
        self.soundbox.configure(fs, self.preset.body_size);
        self.plate.set_sample_rate(fs);
        self.out_dc_l.set_sample_rate(fs, 16.0);
        self.out_dc_r.set_sample_rate(fs, 16.0);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.sustain_pedal = 0.0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.vib_phase = 0.0;
        self.symp_bus = 0.0;
        self.symp_lp = 0.0;
        self.soundbox.clear();
        self.plate.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0001 {
                    self.release_note(note);
                    return;
                }
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let age = self.voice_counter;
                let mut slot = 0usize;
                let mut best_score = f32::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    let score = if v.note == note {
                        -1.0
                    } else {
                        v.energy_env + (v.age as f32) * 1e-9
                    };
                    if score < best_score {
                        best_score = score;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age, self.sample_rate, &self.preset);
            }
            SympEventKind::NoteOff { note } => {
                self.release_note(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc, value } => match cc {
                1 => self.mod_wheel = value.clamp(0.0, 1.0),
                64 => self.sustain_pedal = value.clamp(0.0, 1.0),
                _ => {}
            },
            _ => {}
        }
    }

    fn release_note(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.held = false;
            }
        }
    }

    /// Zero-allocation, sample-accurate polyphonic plucked world strings rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let fs = self.sample_rate;
        let env_decay = sr_decay(0.030, fs);
        let slide_decay = sr_decay((self.preset.fret_slide_ms * 0.001).max(0.004), fs);
        let symp_pole = lp_pole(2800.0, fs);
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            // Mod-wheel expressive vibrato (5.4 Hz)
            self.vib_phase += 5.4 / fs;
            if self.vib_phase >= 1.0 {
                self.vib_phase -= 1.0;
            }
            let vib_semi = (self.vib_phase * TAU).sin() * self.mod_wheel * 0.42;

            let symp_in = self.symp_lp * self.preset.sympathetic * (0.25 + 0.75 * self.sustain_pedal);
            let mut body_sum = 0.0_f32;
            let mut dry_l = 0.0_f32;
            let mut dry_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                // Smooth fret-slide pitch bend on attack
                v.slide_semi *= slide_decay;
                let midi_f = v.note as f32 + self.pitch_bend_semi + v.slide_semi + vib_semi;
                let hz_a = midi_note_to_hz(midi_f).clamp(26.0, fs * 0.36);
                let detune_semi = self.preset.course_detune_cents * 0.01;
                let hz_b = midi_note_to_hz(midi_f + detune_semi).clamp(26.0, fs * 0.36);

                // Optional Pipa *lun-zhi* tremolo re-plucking while note is held
                if v.held && self.preset.tremolo_depth > 0.02 {
                    v.trem_phase += self.preset.tremolo_rate_hz.clamp(4.0, 18.0) / fs;
                    if v.trem_phase >= 1.0 {
                        v.trem_phase -= 1.0;
                        v.trigger_pluck(
                            fs,
                            hz_a,
                            &self.preset,
                            v.velocity * self.preset.tremolo_depth * 0.65,
                        );
                    }
                }

                // Pick-position comb-filtered excitation burst
                let mut exc = 0.0_f32;
                if v.pluck_samples_left > 0 {
                    let prog =
                        1.0 - (v.pluck_samples_left as f32 / v.pluck_total_samples.max(1) as f32);
                    let win = (PI * prog).sin();
                    let raw_n = self.rng.next_bipolar() * win * v.velocity;
                    // Pick hardness controls excitation lowpass cutoff (1.2 kHz .. 14 kHz)
                    let pick_fc = 1200.0
                        * (14_000.0 / 1200.0_f32)
                            .powf((self.preset.pick_hardness * (0.65 + 0.35 * v.velocity)).clamp(0.0, 1.0));
                    let p_lp = lp_pole(pick_fc, fs);
                    v.pluck_lp = (1.0 - p_lp) * raw_n + p_lp * v.pluck_lp;
                    v.pick_comb.push(v.pluck_lp);
                    let comb_d = ((fs / hz_a) * self.preset.pick_position.clamp(0.05, 0.46))
                        .clamp(1.5, (MAX_DELAY - 8) as f32);
                    exc = (v.pluck_lp - 0.85 * v.pick_comb.read(comb_d)) * 0.82;
                    v.pluck_samples_left -= 1;
                }

                // String dispersion & damping
                let disp_c = self.preset.dispersion.clamp(0.0, 0.52);
                let disp_delay_a = 2.0 * Allpass1::phase_delay_samples(disp_c);
                let disp_delay_b = Allpass1::phase_delay_samples(disp_c * 0.7);

                let damped = !v.held && self.sustain_pedal < 0.5;
                let bright = if damped {
                    (self.preset.string_brightness * 0.55).clamp(0.14, 0.85)
                } else {
                    self.preset.string_brightness.clamp(0.22, 0.96)
                };
                let loss_delay = LossFilter::phase_delay_samples(bright);

                let tau = if damped {
                    (self.preset.decay_seconds * 0.14).clamp(0.06, 0.65)
                } else {
                    self.preset.decay_seconds.clamp(0.4, 8.0)
                };
                let gain_a = (-1.0 / (tau * hz_a)).exp().clamp(0.84, 0.9993);
                let gain_b = (-1.0 / (tau * 1.08 * hz_b)).exp().clamp(0.84, 0.9993);

                let delay_a = (fs / hz_a - disp_delay_a - loss_delay).clamp(2.0, (MAX_DELAY - 8) as f32);
                let delay_b = (fs / hz_b - disp_delay_b - loss_delay).clamp(2.0, (MAX_DELAY - 8) as f32);

                let raw_a = v.str_a.read(delay_a);
                let raw_b = v.str_b.read(delay_b);

                // Nonlinear bridge-buzz / jawari termination (passive, ADAA1-smoothed)
                let buzz = self.preset.bridge_buzz.clamp(0.0, 1.0);
                let buzzed_a = if buzz > 1e-4 {
                    // Asymmetric jawari barrier: upper excursion grazing curved bridge transfers energy to upper harmonics
                    let thresh = 0.24 - 0.17 * buzz;
                    let excess = (raw_a - thresh).max(0.0);
                    let clip = v.buzz_sat.process(excess * (3.0 + 7.5 * buzz)) * (0.20 * buzz);
                    // Subtracting excess-proportional term keeps |buzzed_a| bounded & passive
                    raw_a - clip + 0.08 * buzz * v.buzz_sat.process(raw_a * raw_a * 4.0)
                } else {
                    raw_a
                };

                let fb_a = v.dc_a.process(
                    v.disp_a2
                        .process(v.disp_a1.process(v.loss_a.process(buzzed_a, bright, gain_a), disp_c), disp_c),
                );
                let fb_b = v.dc_b.process(
                    v.disp_b1
                        .process(v.loss_b.process(raw_b, bright, gain_b), disp_c * 0.7),
                );

                // Subtle passive coupling between primary and secondary course
                let cpl = 0.015 * self.preset.course_mix.clamp(0.0, 1.0);
                let next_a = ((1.0 - cpl) * fb_a + cpl * fb_b + exc + symp_in * 0.018).clamp(-1.8, 1.8);
                let next_b = ((1.0 - cpl) * fb_b + cpl * fb_a + exc * 0.78 + symp_in * 0.024)
                    .clamp(-1.8, 1.8);
                v.str_a.push(next_a);
                v.str_b.push(next_b);

                let cm = self.preset.course_mix.clamp(0.0, 1.0);
                let voice_sig = (buzzed_a + raw_b * cm) / (1.0 + cm);

                v.energy_env = v.energy_env * env_decay + voice_sig.abs() * (1.0 - env_decay);
                if v.pluck_samples_left == 0 && !v.held && v.energy_env < 2e-5 {
                    v.active = false;
                }

                body_sum += voice_sig;

                let pan = ((v.note as f32 - 60.0) / 36.0).clamp(-0.65, 0.65);
                let (gl, gr) = pan_gains(pan);
                dry_l += voice_sig * gl;
                dry_r += voice_sig * gr;
            }

            // Shared sympathetic bridge bus
            self.symp_bus = body_sum * 0.28;
            self.symp_lp = (1.0 - symp_pole) * self.symp_bus + symp_pole * self.symp_lp;

            // 12-mode wooden soundbox modal body
            let (sb_l, sb_r) = self.soundbox.process(body_sum);
            let bm = self.preset.body_mix.clamp(0.0, 1.0);
            let mix_l = dry_l * (1.0 - 0.38 * bm) + sb_l * bm * 1.45;
            let mix_r = dry_r * (1.0 - 0.38 * bm) + sb_r * bm * 1.45;

            // Plate reverb
            let (pl, pr) = self.plate.process(mix_l, mix_r, self.preset.reverb_size, 0.42);
            let rm = self.preset.reverb_mix.clamp(0.0, 1.0);
            let l = (mix_l * (1.0 - 0.30 * rm) + pl * rm) * self.preset.master_gain * 0.78;
            let r = (mix_r * (1.0 - 0.30 * rm) + pr * rm) * self.preset.master_gain * 0.78;

            out_l[i] = soft_limit(self.out_dc_l.process(l));
            out_r[i] = soft_limit(self.out_dc_r.process(r));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

pub const PIPA_PLUCK_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Pick Position", "Pluck", 0.05, 0.46, 0.11, "", false),
    ParamSpec::new(1, "Pick Hardness", "Pluck", 0.15, 1.0, 0.88, "", false),
    ParamSpec::new(2, "Bridge Buzz", "Bridge", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(3, "Fret Slide", "Fret", -2.0, 2.0, -0.35, "st", false),
    ParamSpec::new(4, "Slide Time", "Fret", 4.0, 180.0, 28.0, "ms", false),
    ParamSpec::new(5, "Brightness", "String", 0.25, 0.96, 0.88, "", false),
    ParamSpec::new(6, "Decay", "String", 0.5, 7.5, 2.8, "s", false),
    ParamSpec::new(7, "Dispersion", "String", 0.0, 0.55, 0.18, "", false),
    ParamSpec::new(8, "Course Detune", "Course", 0.0, 18.0, 1.8, "ct", false),
    ParamSpec::new(9, "Course Mix", "Course", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(10, "Tremolo Rate", "Pluck", 4.0, 18.0, 11.5, "Hz", false),
    ParamSpec::new(11, "Tremolo Depth", "Pluck", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(12, "Body Size", "Body", 0.55, 1.65, 0.78, "", false),
    ParamSpec::new(13, "Body Mix", "Body", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(14, "Sympathetic", "Body", 0.0, 0.80, 0.24, "", false),
    ParamSpec::new(15, "Reverb Mix", "Space", 0.0, 0.75, 0.24, "", false),
    ParamSpec::new(16, "Master", "Out", 0.0, 1.0, 0.88, "", false),
];

pub const PIPA_PLUCK_PRESETS: &[(&str, &str)] = &[
    ("Electric Pipa Concert", "World Pluck"),
    ("Traditional Pipa Tremolo", "World Pluck"),
    ("Concert Harp", "Orchestral Harp"),
    ("Nylon Classical Guitar", "Classical Guitar"),
    ("Steel Acoustic Folk", "Acoustic Guitar"),
    ("Japanese Koto", "World Pluck"),
    ("Sitar Jawari", "World Pluck"),
    ("Baritone Oud", "World Pluck"),
];

impl SympInstrument for SympPipaPluckEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.pipa_pluck"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Pipa & World Pluck"
    }
    fn category(&self) -> &'static str {
        "World"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        PIPA_PLUCK_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.pick_position,
            1 => self.preset.pick_hardness,
            2 => self.preset.bridge_buzz,
            3 => self.preset.fret_slide_semi,
            4 => self.preset.fret_slide_ms,
            5 => self.preset.string_brightness,
            6 => self.preset.decay_seconds,
            7 => self.preset.dispersion,
            8 => self.preset.course_detune_cents,
            9 => self.preset.course_mix,
            10 => self.preset.tremolo_rate_hz,
            11 => self.preset.tremolo_depth,
            12 => self.preset.body_size,
            13 => self.preset.body_mix,
            14 => self.preset.sympathetic,
            15 => self.preset.reverb_mix,
            16 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = PIPA_PLUCK_PARAM_SPECS.get(id as usize) else {
            return;
        };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.pick_position = v,
            1 => self.preset.pick_hardness = v,
            2 => self.preset.bridge_buzz = v,
            3 => self.preset.fret_slide_semi = v,
            4 => self.preset.fret_slide_ms = v,
            5 => self.preset.string_brightness = v,
            6 => self.preset.decay_seconds = v,
            7 => self.preset.dispersion = v,
            8 => self.preset.course_detune_cents = v,
            9 => self.preset.course_mix = v,
            10 => self.preset.tremolo_rate_hz = v,
            11 => self.preset.tremolo_depth = v,
            12 => {
                self.preset.body_size = v;
                self.soundbox.configure(self.sample_rate, v);
            }
            13 => self.preset.body_mix = v,
            14 => self.preset.sympathetic = v,
            15 => self.preset.reverb_mix = v,
            16 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        PIPA_PLUCK_PRESETS.len()
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(PIPA_PLUCK_PRESETS.len() - 1);
        let (name, category) = PIPA_PLUCK_PRESETS[idx];
        PresetMeta {
            index: idx,
            name,
            category,
            author: "SYMP Factory",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let p = match index.min(PIPA_PLUCK_PRESETS.len() - 1) {
            0 => PipaPluckPreset::electric_pipa_concert(),
            1 => PipaPluckPreset::traditional_pipa_tremolo(),
            2 => PipaPluckPreset::concert_harp(),
            3 => PipaPluckPreset::nylon_classical_guitar(),
            4 => PipaPluckPreset::steel_acoustic_folk(),
            5 => PipaPluckPreset::japanese_koto(),
            6 => PipaPluckPreset::sitar_jawari(),
            _ => PipaPluckPreset::baritone_oud(),
        };
        self.set_preset(p);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        SympPipaPluckEngine::set_sample_rate(self, sr);
    }

    fn reset(&mut self) {
        SympPipaPluckEngine::reset(self);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympPipaPluckEngine::process(self, events, out_l, out_r);
    }
}

// ============================================================================
// Unit Tests — `#![no_std]` Contracts, All 16 Presets, Sustain & 0-Alloc RT
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn engines_implement_send_and_symp_instrument() {
        assert_send::<SympUnsampledGrandEngine>();
        assert_send::<SympPipaPluckEngine>();

        let grand = SympUnsampledGrandEngine::default_at(48_000.0);
        let pipa = SympPipaPluckEngine::default_at(48_000.0);
        assert_eq!(grand.preset_count(), 8);
        assert_eq!(pipa.preset_count(), 8);
        assert!(!grand.param_specs().is_empty());
        assert!(!pipa.param_specs().is_empty());
    }

    #[test]
    fn all_16_presets_produce_finite_stereo_output() {
        let mut grand = SympUnsampledGrandEngine::default_at(48_000.0);
        let mut pipa = SympPipaPluckEngine::default_at(48_000.0);
        let mut out_l = [0.0_f32; 128];
        let mut out_r = [0.0_f32; 128];

        let chord = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 48,
                    velocity: 0.85,
                },
            },
            SympEvent {
                sample_offset: 16,
                kind: SympEventKind::NoteOn {
                    note: 60,
                    velocity: 0.82,
                },
            },
            SympEvent {
                sample_offset: 32,
                kind: SympEventKind::NoteOn {
                    note: 67,
                    velocity: 0.78,
                },
            },
        ];

        for idx in 0..grand.preset_count() {
            grand.reset();
            grand.load_preset(idx);
            let meta = grand.preset_meta(idx);
            let mut peak_l = 0.0_f32;
            let mut peak_r = 0.0_f32;
            for blk in 0..48 {
                let evs: &[SympEvent] = if blk == 0 { &chord } else { &[] };
                grand.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite(),
                        "Grand preset '{}' produced non-finite sample",
                        meta.name
                    );
                    assert!(
                        l.abs() <= 1.01 && r.abs() <= 1.01,
                        "Grand preset '{}' exceeded limiter bounds",
                        meta.name
                    );
                    peak_l = peak_l.max(l.abs());
                    peak_r = peak_r.max(r.abs());
                }
            }
            assert!(
                peak_l > 0.01 && peak_r > 0.01,
                "Grand preset '{}' was silent (L={peak_l}, R={peak_r})",
                meta.name
            );
        }

        for idx in 0..pipa.preset_count() {
            pipa.reset();
            pipa.load_preset(idx);
            let meta = pipa.preset_meta(idx);
            let mut peak_l = 0.0_f32;
            let mut peak_r = 0.0_f32;
            for blk in 0..48 {
                let evs: &[SympEvent] = if blk == 0 { &chord } else { &[] };
                pipa.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite(),
                        "Pipa preset '{}' produced non-finite sample",
                        meta.name
                    );
                    assert!(
                        l.abs() <= 1.01 && r.abs() <= 1.01,
                        "Pipa preset '{}' exceeded limiter bounds",
                        meta.name
                    );
                    peak_l = peak_l.max(l.abs());
                    peak_r = peak_r.max(r.abs());
                }
            }
            assert!(
                peak_l > 0.01 && peak_r > 0.01,
                "Pipa preset '{}' was silent (L={peak_l}, R={peak_r})",
                meta.name
            );
        }
    }

    #[test]
    fn unsampled_grand_sustain_pedal_sympathetic_resonance() {
        let mut out_l = [0.0_f32; 128];
        let mut out_r = [0.0_f32; 128];

        let mut run_tail_energy = |pedal_down: bool| -> f32 {
            let mut grand = SympUnsampledGrandEngine::default_at(48_000.0);
            grand.set_param(8, 0.70); // high sympathetic resonance
            let mut tail_energy = 0.0_f32;
            for blk in 0..160 {
                let evs_arr: [SympEvent; 2];
                let evs: &[SympEvent] = if blk == 0 {
                    evs_arr = [
                        SympEvent {
                            sample_offset: 0,
                            kind: SympEventKind::ControlChange {
                                cc: 64,
                                value: if pedal_down { 1.0 } else { 0.0 },
                            },
                        },
                        SympEvent {
                            sample_offset: 4,
                            kind: SympEventKind::NoteOn {
                                note: 60,
                                velocity: 0.90,
                            },
                        },
                    ];
                    &evs_arr
                } else if blk == 12 {
                    evs_arr = [
                        SympEvent {
                            sample_offset: 0,
                            kind: SympEventKind::NoteOff { note: 60 },
                        },
                        SympEvent {
                            sample_offset: 0,
                            kind: SympEventKind::NoteOff { note: 60 },
                        },
                    ];
                    &evs_arr[..1]
                } else {
                    &[]
                };
                grand.process(evs, &mut out_l, &mut out_r);
                // Measure tail energy well after NoteOff (blocks 60..160)
                if blk >= 60 {
                    for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                        tail_energy += l * l + r * r;
                    }
                }
            }
            tail_energy
        };

        let damped_tail = run_tail_energy(false);
        let sustained_tail = run_tail_energy(true);
        assert!(
            sustained_tail > damped_tail * 4.0,
            "Sustain pedal CC64 + sympathetic bank should sustain significantly longer \
             (sustained={sustained_tail}, damped={damped_tail})"
        );
    }

    #[test]
    fn zero_heap_allocations_in_process_for_both_engines() {
        let mut grand = SympUnsampledGrandEngine::default_at(48_000.0);
        let mut pipa = SympPipaPluckEngine::default_at(48_000.0);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        let evs = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::ControlChange { cc: 64, value: 1.0 },
            },
            SympEvent {
                sample_offset: 4,
                kind: SympEventKind::NoteOn {
                    note: 64,
                    velocity: 0.88,
                },
            },
            SympEvent {
                sample_offset: 16,
                kind: SympEventKind::PitchBend { semitones: 1.5 },
            },
        ];

        crate::tests::assert_zero_allocs("SympUnsampledGrandEngine::process", || {
            for blk in 0..40 {
                let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
                grand.process(e, &mut out_l, &mut out_r);
            }
        });

        crate::tests::assert_zero_allocs("SympPipaPluckEngine::process", || {
            for blk in 0..40 {
                let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
                pipa.process(e, &mut out_l, &mut out_r);
            }
        });
    }

    #[test]
    fn grand_and_pipa_sustain_noise_floor_le_minus_45_db_and_pp_ff_bloom() {
        fn fft_mag_db_floor(samples: &[f32], f0_hz: f32, fs: f32) -> f32 {
            let n = 2048usize;
            let mut re = alloc::vec![0.0_f32; n];
            let mut im = alloc::vec![0.0_f32; n];
            for i in 0..n {
                let w = 0.5 * (1.0 - (TAU * i as f32 / (n - 1) as f32).cos());
                re[i] = samples[i] * w;
            }
            let mut j = 0usize;
            for i in 1..n {
                let mut bit = n >> 1;
                while j & bit != 0 {
                    j ^= bit;
                    bit >>= 1;
                }
                j ^= bit;
                if i < j {
                    re.swap(i, j);
                }
            }
            let mut len = 2usize;
            while len <= n {
                let half = len >> 1;
                let ang = -TAU / len as f32;
                let (wlen_i, wlen_r) = ang.sin_cos();
                let mut i = 0usize;
                while i < n {
                    let (mut wr, mut wi) = (1.0_f32, 0.0_f32);
                    for k in 0..half {
                        let e = i + k;
                        let o = e + half;
                        let tr = wr * re[o] - wi * im[o];
                        let ti = wr * im[o] + wi * re[o];
                        re[o] = re[e] - tr;
                        im[o] = im[e] - ti;
                        re[e] += tr;
                        im[e] += ti;
                        let nwr = wr * wlen_r - wi * wlen_i;
                        wi = wr * wlen_i + wi * wlen_r;
                        wr = nwr;
                    }
                    i += len;
                }
                len <<= 1;
            }
            let bin_hz = fs / n as f32;
            let lo_b = ((0.80 * f0_hz / bin_hz) as usize).max(1);
            let hi_b = ((1.20 * f0_hz / bin_hz) as usize).min(n / 2);
            let mut f0_pk = 1e-12_f32;
            for b in lo_b..=hi_b {
                let m = (re[b] * re[b] + im[b] * im[b]).sqrt();
                if m > f0_pk {
                    f0_pk = m;
                }
            }
            let mut res_e = 0.0_f32;
            let mut res_cnt = 0usize;
            for b in 1..=(n / 2) {
                let f = b as f32 * bin_hz;
                if f < 0.5 * f0_hz || f > 16_000.0 {
                    continue;
                }
                let k_near = (f / f0_hz).round().max(1.0);
                if (f - k_near * f0_hz).abs() > 0.30 * f0_hz {
                    let m = (re[b] * re[b] + im[b] * im[b]).sqrt();
                    res_e += m * m;
                    res_cnt += 1;
                }
            }
            let res_rms = (res_e / res_cnt.max(1) as f32).sqrt();
            20.0 * (res_rms / f0_pk).max(1e-6).log10()
        }

        let fs = 48_000.0_f32;
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.86,
            },
        }];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let mut sustain = alloc::vec![0.0_f32; 2048];

        let grand_floor_db = {
            let mut grand = SympUnsampledGrandEngine::default_at(fs);
            grand.set_param(14, 0.0); // Reverb Mix = 0 for dry harmonic-comb sustain check
            let mut s_pos = 0usize;
            for blk in 0..240 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                grand.process(evs, &mut out_l, &mut out_r);
                if blk >= 208 && s_pos < 2048 {
                    sustain[s_pos..s_pos + 64].copy_from_slice(&out_l);
                    s_pos += 64;
                }
            }
            fft_mag_db_floor(&sustain, 261.6256, fs)
        };
        assert!(
            grand_floor_db <= -45.0,
            "Grand Piano sustain floor too loud: {grand_floor_db:.2} dB (> -45 dB)"
        );

        // Verify SympPipaPluckEngine also produces <= -45 dB sustain floor (zero broadband hiss)
        let pipa_floor_db = {
            let mut pipa = SympPipaPluckEngine::default_at(fs);
            pipa.set_param(15, 0.0); // Reverb Mix = 0
            let mut p_pos = 0usize;
            for blk in 0..240 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                pipa.process(evs, &mut out_l, &mut out_r);
                if blk >= 208 && p_pos < 2048 {
                    sustain[p_pos..p_pos + 64].copy_from_slice(&out_l);
                    p_pos += 64;
                }
            }
            fft_mag_db_floor(&sustain, 261.6256, fs)
        };
        assert!(
            pipa_floor_db <= -45.0,
            "Pipa Pluck sustain floor too loud: {pipa_floor_db:.2} dB (> -45 dB)"
        );

        // Verify pp-to-ff harmonic brightness bloom on Concert Grand Piano
        let mut measure_zcr = |vel: f32| -> f32 {
            let mut g = SympUnsampledGrandEngine::default_at(fs);
            g.set_param(14, 0.0);
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 60,
                    velocity: vel,
                },
            }];
            let mut prev = 0.0_f32;
            let mut zcr = 0usize;
            for blk in 0..60 {
                let e: &[SympEvent] = if blk == 0 { &ev } else { &[] };
                g.process(e, &mut out_l, &mut out_r);
                for &s in &out_l {
                    if (prev <= 0.0 && s > 0.0) || (prev >= 0.0 && s < 0.0) {
                        zcr += 1;
                    }
                    prev = s;
                }
            }
            zcr as f32
        };
        let zcr_pp = measure_zcr(0.25);
        let zcr_ff = measure_zcr(0.95);
        assert!(
            zcr_ff > zcr_pp,
            "Expected Concert Grand ff ZCR ({zcr_ff}) > pp ZCR ({zcr_pp})"
        );
    }
}
