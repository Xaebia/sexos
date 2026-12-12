// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — Bowed Strings V3: Nonlinear Hysteretic Stick-Slip Physical-Modeling
//! Engine (`SympBowedV3Engine`).
//!
//! Clean-room physical modeling synthesis of bowed string instruments:
//!   - **True Nonlinear Hysteretic Stick-Slip Bow Model** (McIntyre-Schumacher-Woodhouse /
//!     Friedlander hyperbolic friction with closed-form quadratic slip solver, hysteretic
//!     stick/slip state memory, pitch- & position-dependent Schelleng bow-force window,
//!     finite bow-hair compliance, rosin turbulence noise, and bow-change / spiccato /
//!     pizzicato articulation physics).
//!   - **Fractional-Delay Dispersive Waveguide String** (dual-segment bridge/nut waveguide
//!     with 4-point cubic Lagrange fractional interpolation, cascaded allpass stiffness
//!     dispersion with exact angular phase-delay compensation, sample-rate-invariant
//!     frequency-dependent damping, anti-blowup DC blocker + ADAA1 soft limiter, and
//!     4 sympathetic open-string comb resonators).
//!   - **16-Mode Acoustic Body Filterbank + Chamber Space** (16 parallel 2-pole modal
//!     resonances calibrated per instrument — Helmholtz air mode `A0`, center bout `CBR`,
//!     main wood modes `B1-`/`B1+`, and bridge hill — plus lightweight stereo early-reflection
//!     and 4-channel Householder FDN chamber radiation).
//!   - **Expressive Player Coupling Engine** (continuous CC11/Expression coupled to bow
//!     velocity, Schelleng bow force, brightness, and vibrato bloom; interval-scaled legato
//!     portamento; string-crossing transient and fingerboard micro-intonation settle).
//!
//! Hard real-time & numerical invariants:
//!   - `#![no_std]` compatible (uses `crate::no_std_math::{F64Ext, FloatExt}`).
//!   - Strict zero heap allocations in `process()`, `set_param()`, `load_preset()`,
//!     `set_sample_rate()`, and `reset()`.
//!   - Sample-rate invariant across 44.1 / 48 / 96 kHz, bit-deterministic, finite output
//!     strictly bounded to `[-1.0, 1.0]`.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamId, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument,
};

use crate::body_ir::{
    bowed_acoustic_profile, bowed_body_ir_48k, BodyIrConvolver, PitchSyncResidualShaper,
    ResidualShaperParams, DDSP_ATTACK_KNOTS,
};
use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

const ATTACK_WINDOW_S: f32 = 0.080;

#[inline]
fn eval_curve_16(curve: &[f32; DDSP_ATTACK_KNOTS], t_norm: f32) -> f32 {
    let pos = t_norm.clamp(0.0, 1.0) * ((DDSP_ATTACK_KNOTS - 1) as f32);
    let idx = (pos as usize).min(DDSP_ATTACK_KNOTS - 2);
    let frac = pos - (idx as f32);
    curve[idx] + frac * (curve[idx + 1] - curve[idx])
}

/// Calibrated physics & residual-shaping parameters for [`SympBowedV3Engine`].
///
/// Exposed for closed-loop acoustic calibration via `moan-vibe-forge` without
/// heap allocations on the audio thread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BowedV3Calibration {
    /// Multiplier for the M1/M2 `[0, 80 ms]` startup pitch-glide curve.
    pub startup_glide_scale: f32,
    /// Multiplier for the `[0, 80 ms]` subharmonic startup scratch depth.
    pub startup_subharm_depth: f32,
    /// Nonlinear *pp*-to-*ff* bow-pressure harmonic bloom factor.
    pub bow_pressure_bloom: f32,
    /// Sustain rosin residual floor in dB relative to fundamental RMS (`<= -35.0 dB`).
    pub rosin_sustain_db: f32,
    /// Transient rosin burst gain during bow capture, reversals, spiccato, and string crossings.
    pub rosin_transient_gain: f32,
    /// Pitch-tracking harmonic ceiling multiplier (`cutoff <= min(k_max * f0, ceiling_hz)`).
    pub rosin_k_max: f32,
    /// Absolute sustain low-pass ceiling for rosin turbulence in Hz.
    pub rosin_ceiling_hz: f32,
    /// Pitch-synchronous AM modulation depth for rosin turbulence.
    pub rosin_mod_depth: f32,
    /// Deconvolved body IR blend weight (`0.0..=1.0`).
    pub body_ir_mix: f32,
    /// Legacy 16-mode parallel modal body blend alongside the deconvolved IR.
    pub modal_body_mix: f32,
    /// Multiplier for bridge compliance low-pass cutoff (`Hz`).
    pub bridge_bright_scale: f32,
    /// Multiplier for string damping control.
    pub string_damp_scale: f32,
    /// Bow-hair ribbon compliance low-pass cutoff at *mf* (`Hz`).
    pub hair_compliance_hz: f32,
}

impl BowedV3Calibration {
    /// Return the committed, M1/M3-calibrated physics profile for `inst`.
    pub const fn for_instrument(inst: BowedInstrument) -> Self {
        match inst {
            BowedInstrument::Violin => Self {
                startup_glide_scale: 1.0,
                startup_subharm_depth: 1.0,
                bow_pressure_bloom: 1.158,
                rosin_sustain_db: -44.5,
                rosin_transient_gain: 0.0421,
                rosin_k_max: 6.5,
                rosin_ceiling_hz: 4500.0,
                rosin_mod_depth: 0.22,
                body_ir_mix: 0.24,
                modal_body_mix: 0.88,
                bridge_bright_scale: 0.62,
                string_damp_scale: 1.2124,
                hair_compliance_hz: 6600.0,
            },
            BowedInstrument::Viola => Self {
                startup_glide_scale: 1.0,
                startup_subharm_depth: 1.0,
                bow_pressure_bloom: 1.08,
                rosin_sustain_db: -39.5,
                rosin_transient_gain: 0.072,
                rosin_k_max: 6.2,
                rosin_ceiling_hz: 3600.0,
                rosin_mod_depth: 0.32,
                body_ir_mix: 0.45,
                modal_body_mix: 0.48,
                bridge_bright_scale: 1.12,
                string_damp_scale: 0.92,
                hair_compliance_hz: 4800.0,
            },
            BowedInstrument::Cello => Self {
                startup_glide_scale: 1.0,
                startup_subharm_depth: 0.65,
                bow_pressure_bloom: 1.32,
                rosin_sustain_db: -42.0,
                rosin_transient_gain: 0.064,
                rosin_k_max: 6.0,
                rosin_ceiling_hz: 2100.0,
                rosin_mod_depth: 0.30,
                body_ir_mix: 0.38,
                modal_body_mix: 0.86,
                bridge_bright_scale: 0.80,
                string_damp_scale: 1.09,
                hair_compliance_hz: 4000.0,
            },
            BowedInstrument::Contrabass => Self {
                startup_glide_scale: 1.0,
                startup_subharm_depth: 0.55,
                bow_pressure_bloom: 1.05,
                rosin_sustain_db: -40.5,
                rosin_transient_gain: 0.065,
                rosin_k_max: 6.0,
                rosin_ceiling_hz: 2100.0,
                rosin_mod_depth: 0.34,
                body_ir_mix: 0.44,
                modal_body_mix: 0.52,
                bridge_bright_scale: 1.12,
                string_damp_scale: 0.94,
                hair_compliance_hz: 3400.0,
            },
        }
    }

    #[inline]
    pub fn residual_params(&self) -> ResidualShaperParams {
        ResidualShaperParams {
            sustain_floor_db: self.rosin_sustain_db.clamp(-60.0, -35.0),
            transient_gain: self.rosin_transient_gain.clamp(0.0, 0.5),
            k_max: self.rosin_k_max.clamp(2.0, 12.0),
            ceiling_hz: self.rosin_ceiling_hz.clamp(200.0, 4600.0),
            mod_depth: self.rosin_mod_depth.clamp(0.0, 0.75),
            q: 0.78,
        }
    }
}

impl Default for BowedV3Calibration {
    fn default() -> Self {
        Self::for_instrument(BowedInstrument::Violin)
    }
}

const MAX_STRING_DELAY: usize = 4096; // Supports down to ~23.4 Hz at 96 kHz (Contrabass C1/E1)
const STRING_MASK: usize = MAX_STRING_DELAY - 1;

const SYMP_DELAY_LEN: usize = 2048;
const SYMP_MASK: usize = SYMP_DELAY_LEN - 1;

const BODY_MODES: usize = 16;
const BODY_LANES: usize = BODY_MODES / 4; // 4 lanes x 4 modes

const CHAMBER_ER_LEN: usize = 2048;
const CHAMBER_ER_MASK: usize = CHAMBER_ER_LEN - 1;
const CHAMBER_FDN_CH: usize = 4;
const CHAMBER_FDN_LEN: usize = 2048;
const CHAMBER_FDN_MASK: usize = CHAMBER_FDN_LEN - 1;

// ============================================================================
// Sample-Rate-Invariant DSP Helpers
// ============================================================================

#[inline]
fn sr_decay(tau_s: f32, fs: f32) -> f32 {
    (-1.0 / (tau_s.max(1e-5) * fs.max(8000.0))).exp()
}

#[inline]
fn lp_pole(fc_hz: f32, fs: f32) -> f32 {
    let f = fc_hz.clamp(5.0, fs * 0.45);
    (-TAU * f / fs.max(8000.0)).exp().clamp(0.0, 0.99995)
}

/// Exact phase delay in samples of a 1-pole lowpass `y[n] = (1-a)*x[n] + a*y[n-1]` at `omega`.
#[inline]
fn lp_phase_delay(a: f32, omega: f32) -> f32 {
    if omega < 1e-4 {
        a / (1.0 - a).max(1e-4)
    } else {
        let (s, c) = omega.sin_cos();
        (a * s).atan2(1.0 - a * c) / omega
    }
}

/// Exact phase delay in samples of a 1st-order allpass `y[n] = a*(x[n] - y[n-1]) + x[n-1]` at `omega`.
#[inline]
fn ap1_phase_delay(a: f32, omega: f32) -> f32 {
    if omega < 1e-4 {
        (1.0 - a) / (1.0 + a).max(1e-4)
    } else {
        let (s, c) = omega.sin_cos();
        let p_num = s.atan2(a + c);
        let p_den = (a * s).atan2(1.0 + a * c);
        ((p_num - p_den) / omega).max(0.0)
    }
}

// ============================================================================
// Instrument Family, Articulation, & Calibrated Modal Tables
// ============================================================================

/// Bowed string instrument family.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BowedInstrument {
    Violin = 0,
    Viola = 1,
    Cello = 2,
    Contrabass = 3,
}

impl BowedInstrument {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Violin,
            1 => Self::Viola,
            2 => Self::Cello,
            _ => Self::Contrabass,
        }
    }

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }

    /// Playable pitch range in Hz `(min_hz, max_hz)`.
    #[inline]
    pub const fn pitch_range_hz(self) -> (f32, f32) {
        match self {
            Self::Violin => (185.0, 3520.0),
            Self::Viola => (125.0, 2200.0),
            Self::Cello => (60.0, 1200.0),
            Self::Contrabass => (32.0, 520.0),
        }
    }

    /// Four open-string fundamental frequencies in Hz (for sympathetic strings & string-crossing detection).
    #[inline]
    pub const fn open_strings_hz(self) -> [f32; 4] {
        match self {
            Self::Violin => [196.00, 293.66, 440.00, 659.25], // G3, D4, A4, E5
            Self::Viola => [130.81, 196.00, 293.66, 440.00],  // C3, G3, D4, A4
            Self::Cello => [65.41, 98.00, 146.83, 220.00],    // C2, G2, D3, A3
            Self::Contrabass => [41.20, 55.00, 73.42, 98.00], // E1, A1, D2, G2
        }
    }

    /// Open-string MIDI notes for string-crossing detection.
    #[inline]
    pub const fn open_strings_midi(self) -> [u8; 4] {
        match self {
            Self::Violin => [55, 62, 69, 76],
            Self::Viola => [48, 55, 62, 69],
            Self::Cello => [36, 43, 50, 57],
            Self::Contrabass => [28, 33, 38, 43],
        }
    }

    /// Map a MIDI note to its most likely string index `0..=3`.
    #[inline]
    pub fn string_for_note(self, note: u8) -> usize {
        let open = self.open_strings_midi();
        if note < open[1] {
            0
        } else if note < open[2] {
            1
        } else if note < open[3] {
            2
        } else {
            3
        }
    }

    /// Characteristic rosin turbulence bandpass center frequency (Hz).
    #[inline]
    pub const fn rosin_center_hz(self) -> f32 {
        match self {
            Self::Violin => 2850.0,
            Self::Viola => 2250.0,
            Self::Cello => 1650.0,
            Self::Contrabass => 1150.0,
        }
    }

    /// Nominal bridge compliance lowpass cutoff (Hz).
    #[inline]
    pub const fn bridge_cutoff_hz(self) -> f32 {
        match self {
            Self::Violin => 5800.0,
            Self::Viola => 4600.0,
            Self::Cello => 3400.0,
            Self::Contrabass => 2200.0,
        }
    }

    /// Nominal string loss filter base cutoff (Hz).
    #[inline]
    pub const fn string_bright_hz(self) -> f32 {
        match self {
            Self::Violin => 7600.0,
            Self::Viola => 6100.0,
            Self::Cello => 4600.0,
            Self::Contrabass => 3000.0,
        }
    }

    /// 16 parallel modal body resonances `(freq_hz, q, gain)` calibrated to acoustic
    /// bridge-admittance measurements: A0 (Helmholtz air), CBR, B1-, B1+, mid-corpus
    /// formants, bridge hill, and upper plate radiation.
    #[inline]
    pub const fn body_modes(self) -> &'static [(f32, f32, f32); BODY_MODES] {
        match self {
            Self::Violin => &VIOLIN_BODY_MODES,
            Self::Viola => &VIOLA_BODY_MODES,
            Self::Cello => &CELLO_BODY_MODES,
            Self::Contrabass => &CONTRABASS_BODY_MODES,
        }
    }
}

/// Bowing / plucking articulation mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BowedArticulation {
    Legato = 0,
    Spiccato = 1,
    Pizzicato = 2,
}

impl BowedArticulation {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Legato,
            1 => Self::Spiccato,
            _ => Self::Pizzicato,
        }
    }

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

// 16 calibrated parallel modes per instrument: (freq_hz, Q, signed_gain)
const VIOLIN_BODY_MODES: [(f32, f32, f32); BODY_MODES] = [
    // Signature air & main wood modes: A0, CBR, B1-, B1+
    (278.0, 18.0, 1.30),
    (405.0, 14.0, -0.58),
    (466.0, 20.0, 1.25),
    (538.0, 18.0, 1.38),
    // Mid-corpus warmth & nasal projection
    (695.0, 14.0, 0.78),
    (842.0, 13.0, -0.52),
    (1060.0, 12.0, 0.72),
    (1295.0, 11.0, 0.64),
    (1580.0, 11.0, -0.48),
    (1895.0, 10.0, 0.60),
    // Bridge hill (2.25 - 3.2 kHz)
    (2280.0, 9.0, 0.86),
    (2565.0, 8.5, 0.94),
    (2860.0, 8.5, -0.68),
    (3160.0, 9.0, 0.72),
    // Upper spruce radiation sheen
    (3860.0, 8.0, 0.42),
    (4980.0, 7.5, -0.28),
];

const VIOLA_BODY_MODES: [(f32, f32, f32); BODY_MODES] = [
    // A0, CBR, B1-, B1+
    (228.0, 17.0, 1.35),
    (332.0, 13.5, -0.55),
    (378.0, 19.0, 1.28),
    (442.0, 17.0, 1.32),
    // Mid-corpus rich alto formant
    (565.0, 13.0, 0.82),
    (688.0, 12.0, -0.54),
    (862.0, 11.5, 0.76),
    (1055.0, 11.0, 0.66),
    (1285.0, 10.5, -0.46),
    (1545.0, 10.0, 0.58),
    // Viola bridge hill (1.85 - 2.7 kHz)
    (1865.0, 9.0, 0.82),
    (2125.0, 8.5, 0.88),
    (2385.0, 8.5, -0.62),
    (2680.0, 9.0, 0.65),
    // Upper plate sheen
    (3260.0, 8.0, 0.38),
    (4180.0, 7.5, -0.24),
];

const CELLO_BODY_MODES: [(f32, f32, f32); BODY_MODES] = [
    // A0, CBR, B1-, B1+
    (100.0, 16.0, 1.42),
    (142.0, 13.0, -0.58),
    (172.0, 18.0, 1.36),
    (212.0, 16.5, 1.32),
    // Deep woody chest & baritone formants
    (282.0, 13.0, 0.88),
    (358.0, 12.0, -0.54),
    (448.0, 11.5, 0.80),
    (562.0, 11.0, 0.72),
    (698.0, 10.5, -0.48),
    (855.0, 10.0, 0.64),
    // Cello bridge hill (1.05 - 1.85 kHz)
    (1055.0, 9.0, 0.84),
    (1285.0, 8.5, 0.90),
    (1525.0, 8.5, -0.60),
    (1825.0, 9.0, 0.64),
    // Upper plate presence
    (2360.0, 8.0, 0.36),
    (3120.0, 7.5, -0.22),
];

const CONTRABASS_BODY_MODES: [(f32, f32, f32); BODY_MODES] = [
    // A0, CBR, B1-, B1+
    (62.0, 14.0, 1.48),
    (86.0, 12.0, -0.56),
    (104.0, 16.0, 1.38),
    (128.0, 15.0, 1.30),
    // Sub-woody resonance & warm growl body
    (168.0, 12.0, 0.90),
    (216.0, 11.5, -0.52),
    (276.0, 11.0, 0.82),
    (348.0, 10.5, 0.74),
    (432.0, 10.0, -0.46),
    (542.0, 9.5, 0.66),
    // Contrabass bridge hill (680 - 1250 Hz)
    (685.0, 8.5, 0.82),
    (845.0, 8.5, 0.86),
    (1025.0, 8.0, -0.56),
    (1245.0, 8.5, 0.60),
    // Upper body articulation
    (1620.0, 7.5, 0.34),
    (2180.0, 7.0, -0.20),
];

// ============================================================================
// 1. Nonlinear Hysteretic Stick-Slip Bow Model (McIntyre-Schumacher-Woodhouse)
// ============================================================================

#[derive(Clone)]
struct HystereticBow {
    is_sticking: bool,
    stick_blend: f32,
    hair_compliance_lp: f32,
    rosin_svf: CytomicSvf,
    prev_bow_vel: f32,
    last_friction_force: f32,
}

impl HystereticBow {
    fn new() -> Self {
        Self {
            is_sticking: true,
            stick_blend: 1.0,
            hair_compliance_lp: 0.0,
            rosin_svf: CytomicSvf::new(),
            prev_bow_vel: 0.0,
            last_friction_force: 0.0,
        }
    }

    fn clear(&mut self) {
        self.is_sticking = true;
        self.stick_blend = 1.0;
        self.hair_compliance_lp = 0.0;
        self.rosin_svf.clear();
        self.prev_bow_vel = 0.0;
        self.last_friction_force = 0.0;
    }

    /// Solve the coupled nonlinear hysteretic Friedlander / Woodhouse stick-slip
    /// friction junction.
    ///
    /// Returns `v_delta` (the transverse velocity wave injected equally into both
    /// bridge-going and nut-going string segments). Continuous broadband sustain noise
    /// is eliminated here; transient micro-asperities are driven only on capture/accel,
    /// while bridge rosin turbulence is shaped via `PitchSyncResidualShaper`.
    #[inline]
    fn excite(
        &mut self,
        v_incoming: f32,
        bow_vel: f32,
        bow_force_norm: f32,
        beta: f32,
        freq_hz: f32,
        rosin_amount: f32,
        rosin_center_hz: f32,
        transient_drive: f32,
        hair_compliance_hz: f32,
        fs: f32,
        rng: &mut DetRng,
    ) -> f32 {
        // Band-passed rosin micro-asperity noise (strictly transient/accel gated)
        let white = rng.next_bipolar();
        let rosin_bp = self
            .rosin_svf
            .process(white, rosin_center_hz, 1.35, SvfMode::Bp12, fs);

        let bow_accel = ((bow_vel - self.prev_bow_vel) * (fs / 48_000.0)).abs();
        self.prev_bow_vel = bow_vel;

        let bow_speed = bow_vel.abs();
        let force_clamped = bow_force_norm.clamp(0.0, 1.0);

        if bow_speed < 1e-4 && force_clamped < 1e-3 {
            let rel = sr_decay(0.008, fs);
            self.hair_compliance_lp *= rel;
            self.last_friction_force *= rel;
            self.is_sticking = false;
            return 0.0;
        }

        // Pitch- & position-dependent Schelleng bow-force window:
        // In Helmholtz motion the corner velocity jump scales as v_b / beta.
        // Keeping f_s comfortably above v_b (for crisp stick capture) and below
        // v_b / beta (so the returning Helmholtz corner cleanly triggers slip)
        // guarantees authentic, immediate Helmholtz oscillation across all pitches & beta.
        let beta_c = beta.clamp(0.05, 0.34);
        let f_opt = (0.04 + bow_speed) * (0.34 / beta_c).clamp(1.15, 5.2);
        let pitch_trim = (freq_hz / 440.0).clamp(0.2, 4.0).powf(0.06);
        let f_norm = f_opt * pitch_trim * (0.45 + 1.10 * force_clamped);

        // Rosin micro-asperities perturb bow capture/reversals without broadband sustain hiss
        let rosin_vel_mod = rosin_bp
            * rosin_amount
            * (0.0012 * (0.08 + bow_speed) + 0.016 * transient_drive + 0.85 * bow_accel);
        let v_b = bow_vel + rosin_vel_mod;

        // Static and dynamic friction force limits normalized by 2*Z0
        let mu_s = 0.92 + 0.08 * rosin_amount;
        let mu_d = 0.24 + 0.08 * (1.0 - force_clamped);
        let f_s = f_norm * mu_s;
        let f_d = f_norm * mu_d;
        // Stribeck characteristic slip velocity
        let v0 = 0.06 + 0.05 * (1.0 - force_clamped);

        let dv_stick = v_b - v_incoming;
        let a = dv_stick.abs();
        let s = if dv_stick >= 0.0 { 1.0_f32 } else { -1.0_f32 };

        // Exact McIntyre-Schumacher-Woodhouse hyperbolic stick-slip quadratic with hysteresis:
        // Slip equation: u^2 + (v0 - (a - f_d)) * u + (f_s - a) * v0 = 0
        // where u = |v_b - v| > 0 is the sliding velocity magnitude.
        let b_quad = v0 - (a - f_d);
        let c_quad = (f_s - a) * v0;
        let disc = b_quad * b_quad - 4.0 * c_quad;

        let raw_delta = if self.is_sticking {
            if a <= f_s {
                // Remains stuck: string velocity matches bow velocity
                dv_stick
            } else {
                // Breakaway into slip regime
                self.is_sticking = false;
                let u = 0.5 * (-b_quad + disc.max(0.0).sqrt());
                s * (a - u).clamp(0.0, f_s)
            }
        } else {
            // Currently slipping: check Friedlander hysteresis re-capture
            if a > f_s {
                let u = 0.5 * (-b_quad + disc.max(0.0).sqrt());
                s * (a - u).clamp(0.0, f_s)
            } else if b_quad < 0.0 && disc > 0.0 {
                // Hysteretic continuation of slip (upper root keeps u > 0)
                let u = 0.5 * (-b_quad + disc.sqrt());
                if u > 0.004 {
                    s * (a - u).clamp(0.0, f_s)
                } else {
                    self.is_sticking = true;
                    dv_stick
                }
            } else {
                // Re-capture into stick regime
                self.is_sticking = true;
                dv_stick
            }
        };

        // Smooth thermal stick-blend telemetry
        let target_stick = if self.is_sticking { 1.0 } else { 0.0 };
        let stick_pole = lp_pole(1800.0, fs);
        self.stick_blend = (1.0 - stick_pole) * target_stick + stick_pole * self.stick_blend;

        // Finite bow-hair width compliance LP (sample-rate-invariant, blooms with bow force)
        let hair_pole = lp_pole(hair_compliance_hz.clamp(2200.0, 9500.0), fs);
        self.hair_compliance_lp =
            (1.0 - hair_pole) * raw_delta + hair_pole * self.hair_compliance_lp;
        let v_delta = self.hair_compliance_lp;
        self.last_friction_force = v_delta;

        v_delta
    }
}

// ============================================================================
// 2. Fractional-Delay Dispersive Waveguide String + Sympathetic Strings
// ============================================================================

/// Circular delay line with 4-point cubic Lagrange fractional interpolation.
/// Zero internal IIR state -> click-free under audio-rate vibrato, portamento & beta motion.
#[derive(Clone)]
struct CubicDelayLine {
    buf: [f32; MAX_STRING_DELAY],
    write_idx: usize,
}

impl CubicDelayLine {
    fn new() -> Self {
        Self {
            buf: [0.0; MAX_STRING_DELAY],
            write_idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = x;
        self.write_idx = (self.write_idx + 1) & STRING_MASK;
    }

    #[inline]
    fn read_cubic(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.5, (MAX_STRING_DELAY - 6) as f32);
        let d_floor = d.floor();
        let int_d = d_floor as usize;
        let frac = d - d_floor;

        let base = self.write_idx.wrapping_sub(int_d);
        let xm1 = self.buf[base.wrapping_add(1) & STRING_MASK];
        let x0 = self.buf[base & STRING_MASK];
        let x1 = self.buf[base.wrapping_sub(1) & STRING_MASK];
        let x2 = self.buf[base.wrapping_sub(2) & STRING_MASK];

        let c0 = x0;
        let c1 = x1 - (1.0 / 3.0) * xm1 - 0.5 * x0 - (1.0 / 6.0) * x2;
        let c2 = 0.5 * (xm1 + x1) - x0;
        let c3 = (1.0 / 6.0) * (x2 - xm1) + 0.5 * (x0 - x1);

        ((c3 * frac + c2) * frac + c1) * frac + c0
    }
}

/// 1st-order stiffness dispersion allpass filter (`|H(e^{jw})| = 1`).
#[derive(Clone, Copy)]
struct DispersionAp1 {
    x1: f32,
    y1: f32,
}

impl DispersionAp1 {
    const fn new() -> Self {
        Self { x1: 0.0, y1: 0.0 }
    }

    fn clear(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32, a: f32) -> f32 {
        let y = a * (x - self.y1) + self.x1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

/// Lightweight sympathetic open-string comb resonator.
#[derive(Clone)]
struct SympatheticString {
    buf: [f32; SYMP_DELAY_LEN],
    idx: usize,
    lp: f32,
}

impl SympatheticString {
    fn new() -> Self {
        Self {
            buf: [0.0; SYMP_DELAY_LEN],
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
    fn process(&mut self, input: f32, freq_hz: f32, fs: f32) -> f32 {
        let d = (fs / freq_hz.max(30.0)).clamp(4.0, (SYMP_DELAY_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & SYMP_MASK;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & SYMP_MASK;
        let frac = d - fl;
        let delayed = self.buf[i0] + frac * (self.buf[i1] - self.buf[i0]);

        let pole = lp_pole(2800.0, fs);
        self.lp = (1.0 - pole) * delayed + pole * self.lp;
        let fb = (self.lp * 0.991 + input * 0.028).clamp(-1.0, 1.0);
        self.buf[self.idx] = fb;
        self.idx = (self.idx + 1) & SYMP_MASK;
        self.lp
    }
}

/// Complete dual-segment dispersive bowed string waveguide.
#[derive(Clone)]
struct DispersiveString {
    delay_bridge: CubicDelayLine,
    delay_nut: CubicDelayLine,
    lp_bridge: f32,
    lp_nut: f32,
    disp_1: DispersionAp1,
    disp_2: DispersionAp1,
    loop_sat: Adaa1Tanh,
    bridge_dc: SrDcBlocker,
    bridge_lp: f32,
    symp: [SympatheticString; 4],
    denormal_flip: f32,
    /// Smoothed string energy for Kirchhoff-Carrier geometric tension modulation.
    energy_env: f32,
}

impl DispersiveString {
    fn new(sample_rate: f32) -> Self {
        Self {
            delay_bridge: CubicDelayLine::new(),
            delay_nut: CubicDelayLine::new(),
            lp_bridge: 0.0,
            lp_nut: 0.0,
            disp_1: DispersionAp1::new(),
            disp_2: DispersionAp1::new(),
            loop_sat: Adaa1Tanh::new(),
            bridge_dc: SrDcBlocker::new(sample_rate, 18.0),
            bridge_lp: 0.0,
            symp: [
                SympatheticString::new(),
                SympatheticString::new(),
                SympatheticString::new(),
                SympatheticString::new(),
            ],
            denormal_flip: 1e-20,
            energy_env: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.bridge_dc.set_sample_rate(sample_rate, 18.0);
    }

    fn clear(&mut self) {
        self.delay_bridge.clear();
        self.delay_nut.clear();
        self.lp_bridge = 0.0;
        self.lp_nut = 0.0;
        self.disp_1.clear();
        self.disp_2.clear();
        self.loop_sat.clear();
        self.bridge_dc.clear();
        self.bridge_lp = 0.0;
        for s in &mut self.symp {
            s.clear();
        }
        self.energy_env = 0.0;
    }

    /// Process one sample of the coupled bow-string waveguide.
    ///
    /// Returns the bridge transverse force signal (including sympathetic open strings).
    #[inline]
    fn process_sample(
        &mut self,
        bow: &mut HystereticBow,
        inst: BowedInstrument,
        freq_hz: f32,
        beta: f32,
        bow_vel: f32,
        bow_force: f32,
        pluck_exc: f32,
        damping: f32,
        stiffness: f32,
        rosin: f32,
        transient_drive: f32,
        bridge_cutoff_scale: f32,
        hair_compliance_hz: f32,
        active_bow: bool,
        bridge_admittance_fb: f32,
        room_pressure_in: f32,
        fs: f32,
        rng: &mut DetRng,
    ) -> f32 {
        let omega = TAU * freq_hz / fs;

        // Frequency-dependent string damping (sample-rate-invariant 1-pole LP at bridge & nut)
        let base_fc = inst.string_bright_hz();
        let bridge_fc = (base_fc * (1.28 - 0.82 * damping)).clamp(450.0, fs * 0.42);
        let nut_fc = (bridge_fc * 0.88).clamp(400.0, fs * 0.42);
        let a_br = lp_pole(bridge_fc, fs);
        let a_nut = lp_pole(nut_fc, fs);

        // Stiffness dispersion allpass coefficient (higher on wound Cello/Contrabass strings)
        let inst_stiff_bias = match inst {
            BowedInstrument::Violin => 0.22,
            BowedInstrument::Viola => 0.28,
            BowedInstrument::Cello => 0.36,
            BowedInstrument::Contrabass => 0.46,
        };
        let disp_a = (stiffness * inst_stiff_bias).clamp(0.0, 0.52);

        // Exact analytical phase-delay compensation at fundamental f0
        let filter_delay = lp_phase_delay(a_br, omega)
            + lp_phase_delay(a_nut, omega)
            + 2.0 * ap1_phase_delay(disp_a, omega);

        // Kirchhoff-Carrier geometric tension modulation: hard attacks/plucks raise tension slightly
        let tension_factor = 1.0 - (self.energy_env * 0.0020).clamp(0.0, 0.0024);
        let total_delay =
            ((fs / freq_hz) * tension_factor - filter_delay).clamp(6.0, (MAX_STRING_DELAY - 12) as f32);
        let beta_c = beta.clamp(0.05, 0.34);
        let d_bridge = (total_delay * beta_c).max(2.0);
        let d_nut = (total_delay * (1.0 - beta_c)).max(2.0);

        let raw_br = self.delay_bridge.read_cubic(d_bridge);
        let raw_nut = self.delay_nut.read_cubic(d_nut);

        // Per-period reflection gain calibrated for natural sustain (longer on bass strings)
        let base_refl = match inst {
            BowedInstrument::Violin => 0.9958,
            BowedInstrument::Viola => 0.9962,
            BowedInstrument::Cello => 0.9968,
            BowedInstrument::Contrabass => 0.9974,
        };
        let refl_gain = if active_bow {
            base_refl - 0.004 * damping
        } else {
            // Free ring-out (spiccato lift / pizzicato / release)
            (base_refl - 0.005 * damping).clamp(0.975, 0.998)
        };

        // Bridge reflection (inverting + HF loss + passive two-way A0/B1- bridge admittance feedback)
        self.lp_bridge = (1.0 - a_br) * raw_br + a_br * self.lp_bridge;
        let v_from_bridge = -(self.lp_bridge - (bridge_admittance_fb * 0.045).clamp(-0.18, 0.18)) * refl_gain;

        // Nut reflection (stiffness dispersion + inverting + HF loss)
        let v_disp = self.disp_2.process(self.disp_1.process(raw_nut, disp_a), disp_a);
        self.lp_nut = (1.0 - a_nut) * v_disp + a_nut * self.lp_nut;
        let v_from_nut = -self.lp_nut * refl_gain;

        self.denormal_flip = -self.denormal_flip;
        let v_incoming = v_from_bridge + v_from_nut + self.denormal_flip;

        let v_delta = if active_bow {
            bow.excite(
                v_incoming,
                bow_vel,
                bow_force,
                beta_c,
                freq_hz,
                rosin,
                inst.rosin_center_hz(),
                transient_drive,
                hair_compliance_hz,
                fs,
                rng,
            )
        } else {
            0.0
        };

        // Soft anti-blowup saturation on the injected wave (preserve unidirectional bow DC force!)
        let inj = self.loop_sat.process((v_delta + pluck_exc) * 0.32) / 0.32;
        let v_to_bridge = (v_from_nut + inj).clamp(-3.2, 3.2);
        let v_to_nut = (v_from_bridge + inj).clamp(-3.2, 3.2);

        self.delay_bridge.push(v_to_bridge);
        self.delay_nut.push(v_to_nut);

        // Bridge transverse force pickup + wooden bridge compliance LP (no unshaped rosin hiss)
        let bridge_raw = self.bridge_dc.process(raw_br);
        let br_fc = (inst.bridge_cutoff_hz() * bridge_cutoff_scale).clamp(420.0, fs * 0.43);
        let br_pole = lp_pole(br_fc, fs);
        self.bridge_lp = (1.0 - br_pole) * bridge_raw + br_pole * self.bridge_lp;

        self.energy_env = self.energy_env * 0.9985 + self.bridge_lp.abs() * 0.0015;

        // 4 sympathetic open-string comb resonators (driven by bridge + external room pressure)
        let open_hz = inst.open_strings_hz();
        let symp_drive = self.bridge_lp + room_pressure_in * 0.35;
        let mut symp_sum = 0.0_f32;
        for i in 0..4 {
            symp_sum += self.symp[i].process(symp_drive, open_hz[i], fs);
        }

        self.bridge_lp + symp_sum * 0.14
    }
}

// ============================================================================
// 3. 16-Mode Parallel Acoustic Body Filterbank + Stereo Chamber Space
// ============================================================================

/// 16 parallel 2-pole resonant body modes in 4x4 SoA layout.
#[derive(Clone)]
struct ModalBody16 {
    sample_rate: f32,
    inst: BowedInstrument,
    current_size: f32,
    b0: [[f32; 4]; BODY_LANES],
    c1: [[f32; 4]; BODY_LANES],
    c2: [[f32; 4]; BODY_LANES],
    y1: [[f32; 4]; BODY_LANES],
    y2: [[f32; 4]; BODY_LANES],
    x1: f32,
    x2: f32,
    rad_lp: f32,
    /// Per-mode 1st-order spherical harmonic radiation weights `[W, X, Y, Z]`.
    rad_w: [[f32; 4]; BODY_LANES],
    rad_x: [[f32; 4]; BODY_LANES],
    rad_y: [[f32; 4]; BODY_LANES],
    rad_z: [[f32; 4]; BODY_LANES],
    last_rad4: [f32; 4],
}

impl ModalBody16 {
    fn new(sample_rate: f32, inst: BowedInstrument) -> Self {
        let mut body = Self {
            sample_rate: sample_rate.max(8000.0),
            inst,
            current_size: -1.0,
            b0: [[0.0; 4]; BODY_LANES],
            c1: [[0.0; 4]; BODY_LANES],
            c2: [[0.0; 4]; BODY_LANES],
            y1: [[0.0; 4]; BODY_LANES],
            y2: [[0.0; 4]; BODY_LANES],
            x1: 0.0,
            x2: 0.0,
            rad_lp: 0.0,
            rad_w: [[1.0; 4]; BODY_LANES],
            rad_x: [[0.0; 4]; BODY_LANES],
            rad_y: [[0.0; 4]; BODY_LANES],
            rad_z: [[0.0; 4]; BODY_LANES],
            last_rad4: [0.0; 4],
        };
        body.update_coeffs(inst, 0.5, true);
        body
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        let size = self.current_size.clamp(0.0, 1.0);
        self.update_coeffs(self.inst, size, true);
    }

    fn clear(&mut self) {
        self.y1 = [[0.0; 4]; BODY_LANES];
        self.y2 = [[0.0; 4]; BODY_LANES];
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.rad_lp = 0.0;
        self.last_rad4 = [0.0; 4];
    }

    /// Update 16 modal resonator coefficients if instrument or body size changed.
    #[inline]
    fn update_coeffs(&mut self, inst: BowedInstrument, size_norm: f32, force: bool) {
        let size = size_norm.clamp(0.0, 1.0);
        if !force && inst == self.inst && (size - self.current_size).abs() < 1e-3 {
            return;
        }
        self.inst = inst;
        self.current_size = size;

        // size = 0.5 -> 1.0x nominal; 0.0 -> 1.25x smaller/brighter; 1.0 -> 0.78x larger/darker
        let freq_scale = 1.25 - 0.47 * size;
        let fs = self.sample_rate;
        let nyq = fs * 0.44;
        let modes = inst.body_modes();

        for lane in 0..BODY_LANES {
            for k in 0..4 {
                let (base_f, q, gain) = modes[lane * 4 + k];
                let f = (base_f * freq_scale).clamp(35.0, nyq);
                let w0 = TAU * f / fs;
                let bw = f / q.max(2.5);
                let r = (-PI * bw / fs).exp().clamp(0.40, 0.9992);

                self.b0[lane][k] = (1.0 - r) * gain * 0.24;
                self.c1[lane][k] = 2.0 * r * w0.cos();
                self.c2[lane][k] = -(r * r);

                // Frequency-dependent 3D multipole directivity (A0 omni -> B1 dipole -> top-plate beam)
                let body_scale = match inst {
                    BowedInstrument::Violin => 1.0,
                    BowedInstrument::Viola => 0.84,
                    BowedInstrument::Cello => 0.38,
                    BowedInstrument::Contrabass => 0.24,
                };
                let f_norm = f / body_scale;
                let ratio = f_norm / 460.0;
                let omni = 1.0 / (1.0 + ratio * ratio);
                let beam = 1.0 - omni;
                let idx = lane * 4 + k;
                let sign_y = if idx % 2 == 0 { 1.0 } else { -1.0 };
                let sign_z = if (idx / 2) % 2 == 0 { 1.0 } else { -0.65 };
                self.rad_w[lane][k] = 0.40 + 0.60 * omni;
                self.rad_x[lane][k] = 0.25 + 0.70 * beam;
                self.rad_y[lane][k] = (0.15 + 0.55 * beam) * sign_y;
                self.rad_z[lane][k] = (0.15 + 0.50 * beam) * sign_z;
            }
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let dx = x - self.x2;
        self.x2 = self.x1;
        self.x1 = x;

        let mut acc = [0.0_f32; 4];
        let mut rw = 0.0_f32;
        let mut rx = 0.0_f32;
        let mut ry = 0.0_f32;
        let mut rz = 0.0_f32;
        for lane in 0..BODY_LANES {
            let b0 = self.b0[lane];
            let c1 = self.c1[lane];
            let c2 = self.c2[lane];
            let y1 = self.y1[lane];
            let y2 = self.y2[lane];

            let mut y = [0.0_f32; 4];
            for k in 0..4 {
                y[k] = b0[k] * dx + c1[k] * y1[k] + c2[k] * y2[k];
                acc[k] += y[k];
                rw += y[k] * self.rad_w[lane][k];
                rx += y[k] * self.rad_x[lane][k];
                ry += y[k] * self.rad_y[lane][k];
                rz += y[k] * self.rad_z[lane][k];
            }
            self.y2[lane] = y1;
            self.y1[lane] = y;
        }
        self.last_rad4 = [rw, rx, ry, rz];

        let sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        // Gentle wooden plate air-radiation roll-off
        let rad_fc = match self.inst {
            BowedInstrument::Violin => 9200.0,
            BowedInstrument::Viola => 7600.0,
            BowedInstrument::Cello => 5600.0,
            BowedInstrument::Contrabass => 3800.0,
        };
        let pole = lp_pole(rad_fc, self.sample_rate);
        self.rad_lp = (1.0 - pole) * sum + pole * self.rad_lp;
        self.rad_lp
    }

    /// Low-order body modes (A0 + B1-) fed back passively to the bridge for two-way coupling.
    #[inline]
    fn bridge_admittance_feedback(&self) -> f32 {
        self.y1[0][0] + self.y1[0][1]
    }

    /// Last 4-channel 1st-order spherical harmonic `[W, X, Y, Z]` acoustic radiation frame.
    #[inline]
    fn last_radiator4(&self) -> [f32; 4] {
        self.last_rad4
    }
}

/// Lightweight Stereo Early-Reflection + 4-Channel Householder FDN "Chamber Space".
#[derive(Clone)]
struct ChamberSpace {
    sample_rate: f32,
    er_buf: [f32; CHAMBER_ER_LEN],
    er_idx: usize,
    er_taps_l: [usize; 3],
    er_taps_r: [usize; 3],
    fdn_buf: [[f32; CHAMBER_FDN_LEN]; CHAMBER_FDN_CH],
    fdn_idx: [usize; CHAMBER_FDN_CH],
    fdn_len: [usize; CHAMBER_FDN_CH],
    fdn_lp: [f32; CHAMBER_FDN_CH],
}

impl ChamberSpace {
    fn new(sample_rate: f32) -> Self {
        let mut s = Self {
            sample_rate: 48_000.0,
            er_buf: [0.0; CHAMBER_ER_LEN],
            er_idx: 0,
            er_taps_l: [211, 521, 947],
            er_taps_r: [283, 643, 1109],
            fdn_buf: [[0.0; CHAMBER_FDN_LEN]; CHAMBER_FDN_CH],
            fdn_idx: [0; CHAMBER_FDN_CH],
            fdn_len: [541, 677, 829, 997],
            fdn_lp: [0.0; CHAMBER_FDN_CH],
        };
        s.set_sample_rate(sample_rate);
        s
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        let r = (self.sample_rate / 48_000.0).clamp(0.4, 2.0);
        let base_er_l = [211.0, 521.0, 947.0];
        let base_er_r = [283.0, 643.0, 1109.0];
        for i in 0..3 {
            self.er_taps_l[i] = ((base_er_l[i] * r) as usize).clamp(16, CHAMBER_ER_LEN - 8);
            self.er_taps_r[i] = ((base_er_r[i] * r) as usize).clamp(16, CHAMBER_ER_LEN - 8);
        }
        let base_fdn = [541.0, 677.0, 829.0, 997.0];
        for ch in 0..CHAMBER_FDN_CH {
            self.fdn_len[ch] = ((base_fdn[ch] * r) as usize).clamp(32, CHAMBER_FDN_LEN - 8);
        }
    }

    fn clear(&mut self) {
        self.er_buf.fill(0.0);
        self.er_idx = 0;
        for ch in 0..CHAMBER_FDN_CH {
            self.fdn_buf[ch].fill(0.0);
            self.fdn_idx[ch] = 0;
            self.fdn_lp[ch] = 0.0;
        }
    }

    #[inline]
    fn process(&mut self, mono_in: f32) -> (f32, f32) {
        // Push into early-reflection line
        self.er_buf[self.er_idx] = mono_in;
        let er_l = 0.46 * self.er_buf[self.er_idx.wrapping_sub(self.er_taps_l[0]) & CHAMBER_ER_MASK]
            - 0.34 * self.er_buf[self.er_idx.wrapping_sub(self.er_taps_l[1]) & CHAMBER_ER_MASK]
            + 0.24 * self.er_buf[self.er_idx.wrapping_sub(self.er_taps_l[2]) & CHAMBER_ER_MASK];
        let er_r = 0.44 * self.er_buf[self.er_idx.wrapping_sub(self.er_taps_r[0]) & CHAMBER_ER_MASK]
            + 0.33 * self.er_buf[self.er_idx.wrapping_sub(self.er_taps_r[1]) & CHAMBER_ER_MASK]
            - 0.25 * self.er_buf[self.er_idx.wrapping_sub(self.er_taps_r[2]) & CHAMBER_ER_MASK];
        self.er_idx = (self.er_idx + 1) & CHAMBER_ER_MASK;

        // 4-channel Householder FDN late chamber diffusion
        let damp_pole = lp_pole(4600.0, self.sample_rate);
        let mut rd = [0.0_f32; CHAMBER_FDN_CH];
        let mut sum = 0.0_f32;
        for ch in 0..CHAMBER_FDN_CH {
            let ridx = self.fdn_idx[ch].wrapping_sub(self.fdn_len[ch]) & CHAMBER_FDN_MASK;
            let raw = self.fdn_buf[ch][ridx];
            let lpf = (1.0 - damp_pole) * raw + damp_pole * self.fdn_lp[ch];
            self.fdn_lp[ch] = lpf;
            rd[ch] = lpf;
            sum += lpf;
        }

        let hh = sum * (2.0 / CHAMBER_FDN_CH as f32);
        let fb = 0.72_f32;
        let feed = mono_in * 0.26;
        for ch in 0..CHAMBER_FDN_CH {
            let sign = if (ch & 1) == 0 { 1.0 } else { -1.0 };
            let w = self.fdn_idx[ch];
            self.fdn_buf[ch][w] = (rd[ch] - hh) * fb + feed * sign;
            self.fdn_idx[ch] = (w + 1) & CHAMBER_FDN_MASK;
        }

        let tail_l = (rd[0] + rd[2]) * 0.42;
        let tail_r = (rd[1] + rd[3]) * 0.42;

        (er_l * 0.58 + tail_l * 0.65, er_r * 0.58 + tail_r * 0.65)
    }
}

// ============================================================================
// Parameter Specifications (16 Controls) & 12 Curated Presets
// ============================================================================

pub const BOWED_V3_PARAM_COUNT: usize = 16;

pub const BOWED_V3_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Instrument", "Instrument", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "Articulation", "Articulation", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(2, "Expression", "Bow", 0.0, 1.0, 0.80, "", false),
    ParamSpec::new(3, "Bow Velocity", "Bow", 0.0, 1.0, 0.64, "", false),
    ParamSpec::new(4, "Bow Force", "Bow", 0.0, 1.0, 0.54, "", false),
    ParamSpec::new(5, "Bow Position", "Bow", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(6, "Rosin Grit", "Bow", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(7, "Vibrato Depth", "Expression", 0.0, 1.0, 0.26, "", false),
    ParamSpec::new(8, "Vibrato Rate", "Expression", 2.5, 8.5, 5.5, "Hz", false),
    ParamSpec::new(9, "Portamento", "Expression", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(10, "String Damping", "String", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(11, "Stiffness", "String", 0.0, 1.0, 0.20, "", false),
    ParamSpec::new(12, "Body Resonance", "Body", 0.0, 1.0, 0.82, "", false),
    ParamSpec::new(13, "Body Size", "Body", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(14, "Chamber Space", "Space", 0.0, 1.0, 0.24, "", false),
    ParamSpec::new(15, "Master Gain", "Output", 0.0, 1.0, 0.80, "", false),
];

/// Complete factory preset for `SympBowedV3Engine`.
#[derive(Debug, Clone, Copy)]
pub struct BowedV3Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub instrument: BowedInstrument,
    pub articulation: BowedArticulation,
    pub expression: f32,
    pub bow_velocity: f32,
    pub bow_force: f32,
    pub bow_position: f32,
    pub rosin_grit: f32,
    pub vibrato_depth: f32,
    pub vibrato_rate_hz: f32,
    pub portamento: f32,
    pub string_damping: f32,
    pub stiffness: f32,
    pub body_resonance: f32,
    pub body_size: f32,
    pub chamber_space: f32,
    pub master_gain: f32,
}

pub const BOWED_V3_PRESET_COUNT: usize = 12;

impl BowedV3Preset {
    pub const ALL: [BowedV3Preset; BOWED_V3_PRESET_COUNT] = [
        // 0: Cremona Solo Violin
        BowedV3Preset {
            name: "Cremona Solo Violin",
            category: "Violin",
            instrument: BowedInstrument::Violin,
            articulation: BowedArticulation::Legato,
            expression: 0.82,
            bow_velocity: 0.66,
            bow_force: 0.56,
            bow_position: 0.3167,
            rosin_grit: 0.28,
            vibrato_depth: 0.28,
            vibrato_rate_hz: 5.6,
            portamento: 0.20,
            string_damping: 0.284,
            stiffness: 0.18,
            body_resonance: 0.84,
            body_size: 0.50,
            chamber_space: 0.24,
            master_gain: 0.80,
        },
        // 1: Sul Tasto Intimate
        BowedV3Preset {
            name: "Sul Tasto Intimate",
            category: "Violin",
            instrument: BowedInstrument::Violin,
            articulation: BowedArticulation::Legato,
            expression: 0.66,
            bow_velocity: 0.54,
            bow_force: 0.34,
            bow_position: 0.82,
            rosin_grit: 0.18,
            vibrato_depth: 0.20,
            vibrato_rate_hz: 5.0,
            portamento: 0.28,
            string_damping: 0.44,
            stiffness: 0.14,
            body_resonance: 0.88,
            body_size: 0.54,
            chamber_space: 0.30,
            master_gain: 0.82,
        },
        // 2: Spiccato Virtuoso
        BowedV3Preset {
            name: "Spiccato Virtuoso",
            category: "Violin",
            instrument: BowedInstrument::Violin,
            articulation: BowedArticulation::Spiccato,
            expression: 0.86,
            bow_velocity: 0.78,
            bow_force: 0.62,
            bow_position: 0.34,
            rosin_grit: 0.42,
            vibrato_depth: 0.10,
            vibrato_rate_hz: 5.8,
            portamento: 0.08,
            string_damping: 0.24,
            stiffness: 0.20,
            body_resonance: 0.80,
            body_size: 0.48,
            chamber_space: 0.22,
            master_gain: 0.82,
        },
        // 3: Sul Ponticello Glass
        BowedV3Preset {
            name: "Sul Ponticello Glass",
            category: "Violin",
            instrument: BowedInstrument::Violin,
            articulation: BowedArticulation::Legato,
            expression: 0.76,
            bow_velocity: 0.62,
            bow_force: 0.30,
            bow_position: 0.05,
            rosin_grit: 0.48,
            vibrato_depth: 0.14,
            vibrato_rate_hz: 6.0,
            portamento: 0.16,
            string_damping: 0.18,
            stiffness: 0.26,
            body_resonance: 0.72,
            body_size: 0.46,
            chamber_space: 0.28,
            master_gain: 0.78,
        },
        // 4: Warm Concert Viola
        BowedV3Preset {
            name: "Warm Concert Viola",
            category: "Viola",
            instrument: BowedInstrument::Viola,
            articulation: BowedArticulation::Legato,
            expression: 0.80,
            bow_velocity: 0.62,
            bow_force: 0.58,
            bow_position: 0.34,
            rosin_grit: 0.26,
            vibrato_depth: 0.24,
            vibrato_rate_hz: 5.1,
            portamento: 0.24,
            string_damping: 0.36,
            stiffness: 0.24,
            body_resonance: 0.86,
            body_size: 0.52,
            chamber_space: 0.26,
            master_gain: 0.80,
        },
        // 5: Chamber Viola Expressive
        BowedV3Preset {
            name: "Chamber Viola Expressive",
            category: "Viola",
            instrument: BowedInstrument::Viola,
            articulation: BowedArticulation::Legato,
            expression: 0.74,
            bow_velocity: 0.58,
            bow_force: 0.48,
            bow_position: 0.46,
            rosin_grit: 0.22,
            vibrato_depth: 0.32,
            vibrato_rate_hz: 4.9,
            portamento: 0.34,
            string_damping: 0.40,
            stiffness: 0.22,
            body_resonance: 0.88,
            body_size: 0.56,
            chamber_space: 0.30,
            master_gain: 0.80,
        },
        // 6: Viola Spiccato Ensemble
        BowedV3Preset {
            name: "Viola Spiccato Ensemble",
            category: "Viola",
            instrument: BowedInstrument::Viola,
            articulation: BowedArticulation::Spiccato,
            expression: 0.84,
            bow_velocity: 0.74,
            bow_force: 0.60,
            bow_position: 0.36,
            rosin_grit: 0.38,
            vibrato_depth: 0.08,
            vibrato_rate_hz: 5.2,
            portamento: 0.10,
            string_damping: 0.30,
            stiffness: 0.24,
            body_resonance: 0.82,
            body_size: 0.50,
            chamber_space: 0.24,
            master_gain: 0.82,
        },
        // 7: Deep Roma Cello
        BowedV3Preset {
            name: "Deep Roma Cello",
            category: "Cello",
            instrument: BowedInstrument::Cello,
            articulation: BowedArticulation::Legato,
            expression: 0.84,
            bow_velocity: 0.64,
            bow_force: 0.62,
            bow_position: 0.3829,
            rosin_grit: 0.30,
            vibrato_depth: 0.26,
            vibrato_rate_hz: 4.7,
            portamento: 0.24,
            string_damping: 0.36,
            stiffness: 0.32,
            body_resonance: 0.88,
            body_size: 0.54,
            chamber_space: 0.26,
            master_gain: 0.82,
        },
        // 8: Expressive Cello Legato
        BowedV3Preset {
            name: "Expressive Cello Legato",
            category: "Cello",
            instrument: BowedInstrument::Cello,
            articulation: BowedArticulation::Legato,
            expression: 0.78,
            bow_velocity: 0.60,
            bow_force: 0.54,
            bow_position: 0.42,
            rosin_grit: 0.24,
            vibrato_depth: 0.34,
            vibrato_rate_hz: 4.5,
            portamento: 0.42,
            string_damping: 0.38,
            stiffness: 0.28,
            body_resonance: 0.90,
            body_size: 0.50,
            chamber_space: 0.28,
            master_gain: 0.82,
        },
        // 9: Cello Sul Ponticello
        BowedV3Preset {
            name: "Cello Sul Ponticello",
            category: "Cello",
            instrument: BowedInstrument::Cello,
            articulation: BowedArticulation::Legato,
            expression: 0.76,
            bow_velocity: 0.60,
            bow_force: 0.34,
            bow_position: 0.06,
            rosin_grit: 0.46,
            vibrato_depth: 0.16,
            vibrato_rate_hz: 4.8,
            portamento: 0.18,
            string_damping: 0.22,
            stiffness: 0.36,
            body_resonance: 0.76,
            body_size: 0.48,
            chamber_space: 0.30,
            master_gain: 0.80,
        },
        // 10: Orchestral Contrabass
        BowedV3Preset {
            name: "Orchestral Contrabass",
            category: "Contrabass",
            instrument: BowedInstrument::Contrabass,
            articulation: BowedArticulation::Legato,
            expression: 0.86,
            bow_velocity: 0.62,
            bow_force: 0.66,
            bow_position: 0.36,
            rosin_grit: 0.34,
            vibrato_depth: 0.16,
            vibrato_rate_hz: 4.1,
            portamento: 0.26,
            string_damping: 0.42,
            stiffness: 0.44,
            body_resonance: 0.90,
            body_size: 0.54,
            chamber_space: 0.24,
            master_gain: 0.84,
        },
        // 11: Pizzicato Bass
        BowedV3Preset {
            name: "Pizzicato Bass",
            category: "Contrabass",
            instrument: BowedInstrument::Contrabass,
            articulation: BowedArticulation::Pizzicato,
            expression: 0.88,
            bow_velocity: 0.70,
            bow_force: 0.50,
            bow_position: 0.45,
            rosin_grit: 0.14,
            vibrato_depth: 0.08,
            vibrato_rate_hz: 4.0,
            portamento: 0.10,
            string_damping: 0.38,
            stiffness: 0.42,
            body_resonance: 0.90,
            body_size: 0.56,
            chamber_space: 0.22,
            master_gain: 0.86,
        },
    ];
}

// ============================================================================
// 4. SympBowedV3Engine (Expressive Player Coupling + SympInstrument Trait)
// ============================================================================

/// Next-generation physical-modeling bowed strings engine (Violin, Viola, Cello, Contrabass).
#[derive(Clone)]
pub struct SympBowedV3Engine {
    sample_rate: f32,
    instrument: BowedInstrument,
    articulation: BowedArticulation,
    rng: DetRng,

    bow: HystereticBow,
    string: DispersiveString,
    body: ModalBody16,
    body_ir: BodyIrConvolver,
    residual_shaper: PitchSyncResidualShaper,
    calibration: BowedV3Calibration,
    chamber: ChamberSpace,

    // Raw parameters matching BOWED_V3_PARAM_SPECS
    p_expression: f32,
    p_bow_velocity: f32,
    p_bow_force: f32,
    p_bow_position: f32,
    p_rosin_grit: f32,
    p_vibrato_depth: f32,
    p_vibrato_rate_hz: f32,
    p_portamento: f32,
    p_string_damping: f32,
    p_stiffness: f32,
    p_body_resonance: f32,
    p_body_size: f32,
    p_chamber_space: f32,
    p_master_gain: f32,

    // Per-sample smoothers (zero zipper noise)
    s_expression: Smoother,
    s_bow_velocity: Smoother,
    s_bow_force: Smoother,
    s_bow_position: Smoother,
    s_rosin_grit: Smoother,
    s_vibrato_depth: Smoother,
    s_vibrato_rate: Smoother,
    s_string_damping: Smoother,
    s_stiffness: Smoother,
    s_body_resonance: Smoother,
    s_body_size: Smoother,
    s_chamber_space: Smoother,
    s_master_gain: Smoother,

    // Expressive player state
    active_note: Option<u8>,
    last_string_idx: usize,
    target_midi: f32,
    pitch_smoother: Smoother,
    pitch_bend_semitones: f32,
    note_velocity: f32,
    gate_env: Smoother,
    bow_direction: f32,
    bow_change_env: f32,
    legato_dip_env: f32,
    string_cross_env: f32,
    micro_intonation_env: f32,
    spiccato_env: f32,
    pizz_phase: f32,
    pizz_active: bool,
    pizz_lp: f32,

    // Vibrato & human 1/f micro-drift
    vibrato_phase: f32,
    vibrato_onset: f32,
    human_drift_lp: f32,

    // M1/M2 [0, 80 ms] attack trajectory & pitch-sync fundamental tracking
    attack_age_s: f32,
    legato_attack: bool,
    osc_phase: f32,
    sub_phase: f32,
    fund_lp: f32,
    /// External room-pressure bus (from VRIL `AcousticStage` / Moan) for sympathetic string bleed.
    room_pressure_in: f32,
}

impl SympBowedV3Engine {
    pub fn new(sample_rate: f32, instrument: BowedInstrument) -> Self {
        let fs = sample_rate.max(8000.0);
        let mut eng = Self {
            sample_rate: fs,
            instrument,
            articulation: BowedArticulation::Legato,
            rng: DetRng::new(0x5359_4D50_424F_5733),
            bow: HystereticBow::new(),
            string: DispersiveString::new(fs),
            body: ModalBody16::new(fs, instrument),
            body_ir: BodyIrConvolver::with_ir_48k(bowed_body_ir_48k(instrument.as_index()), fs),
            residual_shaper: PitchSyncResidualShaper::new(fs),
            calibration: BowedV3Calibration::for_instrument(instrument),
            chamber: ChamberSpace::new(fs),
            p_expression: 0.80,
            p_bow_velocity: 0.64,
            p_bow_force: 0.54,
            p_bow_position: 0.30,
            p_rosin_grit: 0.28,
            p_vibrato_depth: 0.26,
            p_vibrato_rate_hz: 5.5,
            p_portamento: 0.22,
            p_string_damping: 0.32,
            p_stiffness: 0.20,
            p_body_resonance: 0.82,
            p_body_size: 0.50,
            p_chamber_space: 0.24,
            p_master_gain: 0.80,
            s_expression: Smoother::new(0.80, 5.0, fs),
            s_bow_velocity: Smoother::new(0.64, 5.0, fs),
            s_bow_force: Smoother::new(0.54, 6.0, fs),
            s_bow_position: Smoother::new(0.30, 14.0, fs),
            s_rosin_grit: Smoother::new(0.28, 10.0, fs),
            s_vibrato_depth: Smoother::new(0.26, 8.0, fs),
            s_vibrato_rate: Smoother::new(5.5, 16.0, fs),
            s_string_damping: Smoother::new(0.32, 12.0, fs),
            s_stiffness: Smoother::new(0.20, 15.0, fs),
            s_body_resonance: Smoother::new(0.82, 12.0, fs),
            s_body_size: Smoother::new(0.50, 20.0, fs),
            s_chamber_space: Smoother::new(0.24, 15.0, fs),
            s_master_gain: Smoother::new(0.80, 5.0, fs),
            active_note: None,
            last_string_idx: 2,
            target_midi: 69.0,
            pitch_smoother: Smoother::new(69.0, 24.0, fs),
            pitch_bend_semitones: 0.0,
            note_velocity: 0.85,
            gate_env: Smoother::new(0.0, 36.0, fs),
            bow_direction: 1.0,
            bow_change_env: 0.0,
            legato_dip_env: 0.0,
            string_cross_env: 0.0,
            micro_intonation_env: 0.0,
            spiccato_env: 0.0,
            pizz_phase: 0.0,
            pizz_active: false,
            pizz_lp: 0.0,
            vibrato_phase: 0.0,
            vibrato_onset: 0.0,
            human_drift_lp: 0.0,
            attack_age_s: ATTACK_WINDOW_S,
            legato_attack: false,
            osc_phase: 0.0,
            sub_phase: 0.0,
            fund_lp: 0.0,
            room_pressure_in: 0.0,
        };
        let default_preset = match instrument {
            BowedInstrument::Violin => 0,
            BowedInstrument::Viola => 4,
            BowedInstrument::Cello => 7,
            BowedInstrument::Contrabass => 10,
        };
        eng.apply_preset_immediate(BowedV3Preset::ALL[default_preset]);
        eng
    }

    pub fn from_preset(sample_rate: f32, preset: BowedV3Preset) -> Self {
        let mut eng = Self::new(sample_rate, preset.instrument);
        eng.apply_preset_immediate(preset);
        eng
    }

    #[inline]
    pub fn instrument(&self) -> BowedInstrument {
        self.instrument
    }

    #[inline]
    pub fn articulation(&self) -> BowedArticulation {
        self.articulation
    }

    /// Inject external acoustic room pressure (e.g. from VRIL `AcousticStage` or Moan stage bus)
    /// so SYMP's 4 open sympathetic strings physically respond to the shared room.
    #[inline]
    pub fn inject_room_pressure(&mut self, pressure: f32) {
        self.room_pressure_in = pressure;
    }

    /// Latest 4-channel 1st-order spherical harmonic `[W, X, Y, Z]` body radiation frame
    /// (directly compatible with VRIL `Radiator4`).
    #[inline]
    pub fn last_radiator4(&self) -> [f32; 4] {
        self.body.last_radiator4()
    }

    #[inline]
    pub fn calibration(&self) -> &BowedV3Calibration {
        &self.calibration
    }

    #[inline]
    pub fn set_calibration(&mut self, cal: BowedV3Calibration) {
        self.calibration = cal;
    }

    fn apply_preset_immediate(&mut self, p: BowedV3Preset) {
        self.instrument = p.instrument;
        self.articulation = p.articulation;
        self.calibration = BowedV3Calibration::for_instrument(p.instrument);
        self.p_expression = p.expression;
        self.p_bow_velocity = p.bow_velocity;
        self.p_bow_force = p.bow_force;
        self.p_bow_position = p.bow_position;
        self.p_rosin_grit = p.rosin_grit;
        self.p_vibrato_depth = p.vibrato_depth;
        self.p_vibrato_rate_hz = p.vibrato_rate_hz;
        self.p_portamento = p.portamento;
        self.p_string_damping = p.string_damping;
        self.p_stiffness = p.stiffness;
        self.p_body_resonance = p.body_resonance;
        self.p_body_size = p.body_size;
        self.p_chamber_space = p.chamber_space;
        self.p_master_gain = p.master_gain;

        self.s_expression.reset(p.expression);
        self.s_bow_velocity.reset(p.bow_velocity);
        self.s_bow_force.reset(p.bow_force);
        self.s_bow_position.reset(p.bow_position);
        self.s_rosin_grit.reset(p.rosin_grit);
        self.s_vibrato_depth.reset(p.vibrato_depth);
        self.s_vibrato_rate.reset(p.vibrato_rate_hz);
        self.s_string_damping.reset(p.string_damping);
        self.s_stiffness.reset(p.stiffness);
        self.s_body_resonance.reset(p.body_resonance);
        self.s_body_size.reset(p.body_size);
        self.s_chamber_space.reset(p.chamber_space);
        self.s_master_gain.reset(p.master_gain);

        self.body.update_coeffs(p.instrument, p.body_size, true);
        self.body_ir
            .load_ir_48k(bowed_body_ir_48k(p.instrument.as_index()), self.sample_rate);
        self.body_ir.clear();
        self.residual_shaper.clear();
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        self.string.set_sample_rate(fs);
        self.body.set_sample_rate(fs);
        self.body_ir
            .load_ir_48k(bowed_body_ir_48k(self.instrument.as_index()), fs);
        self.residual_shaper.set_sample_rate(fs);
        self.chamber.set_sample_rate(fs);

        self.s_expression.set_time_ms(5.0, fs);
        self.s_bow_velocity.set_time_ms(5.0, fs);
        self.s_bow_force.set_time_ms(6.0, fs);
        self.s_bow_position.set_time_ms(14.0, fs);
        self.s_rosin_grit.set_time_ms(10.0, fs);
        self.s_vibrato_depth.set_time_ms(8.0, fs);
        self.s_vibrato_rate.set_time_ms(16.0, fs);
        self.s_string_damping.set_time_ms(12.0, fs);
        self.s_stiffness.set_time_ms(15.0, fs);
        self.s_body_resonance.set_time_ms(12.0, fs);
        self.s_body_size.set_time_ms(20.0, fs);
        self.s_chamber_space.set_time_ms(15.0, fs);
        self.s_master_gain.set_time_ms(5.0, fs);
        self.gate_env.set_time_ms(36.0, fs);
        self.pitch_smoother.set_time_ms(24.0, fs);
    }

    pub fn reset(&mut self) {
        self.rng = DetRng::new(0x5359_4D50_424F_5733);
        self.bow.clear();
        self.string.clear();
        self.body.clear();
        self.body_ir.clear();
        self.residual_shaper.clear();
        self.chamber.clear();
        self.active_note = None;
        self.pitch_bend_semitones = 0.0;
        self.gate_env.reset(0.0);
        self.bow_direction = 1.0;
        self.bow_change_env = 0.0;
        self.legato_dip_env = 0.0;
        self.string_cross_env = 0.0;
        self.micro_intonation_env = 0.0;
        self.spiccato_env = 0.0;
        self.pizz_phase = 0.0;
        self.pizz_active = false;
        self.pizz_lp = 0.0;
        self.vibrato_phase = 0.0;
        self.vibrato_onset = 0.0;
        self.human_drift_lp = 0.0;
        self.attack_age_s = ATTACK_WINDOW_S;
        self.legato_attack = false;
        self.osc_phase = 0.0;
        self.sub_phase = 0.0;
        self.fund_lp = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let was_active = self.active_note.is_some();
        let prev_midi = self.target_midi;
        let new_string = self.instrument.string_for_note(note);
        let crossed_string = was_active && new_string != self.last_string_idx;

        self.active_note = Some(note);
        self.last_string_idx = new_string;
        self.target_midi = note as f32;
        self.note_velocity = velocity.clamp(0.05, 1.0);

        // Fingerboard micro-intonation settle (±3..6 cents settling into true pitch within 80 ms)
        let micro_dir = if self.rng.next_bipolar() >= 0.0 { 1.0 } else { -1.0 };
        self.micro_intonation_env = micro_dir * 0.045;

        match self.articulation {
            BowedArticulation::Pizzicato => {
                self.pitch_smoother.reset(self.target_midi);
                self.pizz_phase = 0.0;
                self.pizz_active = true;
                self.spiccato_env = 0.0;
                self.vibrato_onset = 0.0;
                self.attack_age_s = ATTACK_WINDOW_S;
                self.legato_attack = false;
                self.gate_env.reset(1.0);
                self.gate_env.set_target(1.0);
                return;
            }
            BowedArticulation::Spiccato => {
                self.pitch_smoother.reset(self.target_midi);
                self.bow_direction = -self.bow_direction;
                self.spiccato_env = 1.0;
                self.bow_change_env = 0.85;
                self.pizz_active = false;
                self.vibrato_onset = 0.0;
                self.attack_age_s = 0.0;
                self.legato_attack = false;
                self.gate_env.set_time_ms(8.0, self.sample_rate);
                self.gate_env.set_target(1.0);
                return;
            }
            BowedArticulation::Legato => {
                self.pizz_active = false;
                self.spiccato_env = 0.0;
            }
        }

        if was_active {
            // Interval-scaled legato portamento
            let interval = (self.target_midi - prev_midi).abs().max(0.5);
            let interval_scale = 0.55 + 0.45 * (interval / 7.0).sqrt().min(1.6);
            let glide_ms = (12.0 + 135.0 * self.p_portamento) * interval_scale;
            self.pitch_smoother.set_time_ms(glide_ms, self.sample_rate);
            self.pitch_smoother.set_target(self.target_midi);

            self.legato_dip_env = 0.85;
            self.attack_age_s = 0.045;
            self.legato_attack = true;
            if crossed_string {
                self.string_cross_env = 1.0;
                self.bow_change_env = 0.65;
            }
            self.vibrato_onset *= 0.45;
        } else {
            self.pitch_smoother.reset(self.target_midi);
            self.bow_direction = -self.bow_direction;
            self.bow_change_env = 1.0;
            self.legato_dip_env = 0.0;
            self.string_cross_env = 0.0;
            self.vibrato_onset = 0.0;
            self.attack_age_s = 0.0;
            self.legato_attack = false;

            // Instrument- & velocity-scaled bow-arm attack choreography
            let base_ms = match self.instrument {
                BowedInstrument::Violin => 58.0,
                BowedInstrument::Viola => 66.0,
                BowedInstrument::Cello => 78.0,
                BowedInstrument::Contrabass => 94.0,
            };
            let attack_ms = (base_ms - 38.0 * self.note_velocity).max(12.0);
            self.gate_env.set_time_ms(attack_ms, self.sample_rate);
        }
        self.gate_env.set_target(1.0);
    }

    fn note_off(&mut self, note: u8) {
        if self.active_note == Some(note) {
            self.active_note = None;
            let rel_ms = match self.instrument {
                BowedInstrument::Violin => 48.0,
                BowedInstrument::Viola => 56.0,
                BowedInstrument::Cello => 68.0,
                BowedInstrument::Contrabass => 85.0,
            };
            self.gate_env.set_time_ms(rel_ms, self.sample_rate);
            self.gate_env.set_target(0.0);
        }
    }

    #[inline]
    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
            SympEventKind::NoteOff { note } => self.note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semitones = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => {
                        self.p_vibrato_depth = v;
                        self.s_vibrato_depth.set_target(v);
                    }
                    2 | 11 => {
                        self.p_expression = v;
                        self.s_expression.set_target(v);
                    }
                    74 => {
                        self.p_bow_position = v;
                        self.s_bow_position.set_target(v);
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                let v = pressure.clamp(0.0, 1.0);
                self.p_bow_force = v;
                self.s_bow_force.set_target(v);
            }
            SympEventKind::ParamSet { id, norm } => {
                let v = norm.clamp(0.0, 1.0);
                match id {
                    ParamId::Expression => {
                        self.p_expression = v;
                        self.s_expression.set_target(v);
                    }
                    ParamId::BowPressure => {
                        self.p_bow_force = v;
                        self.s_bow_force.set_target(v);
                    }
                    ParamId::BowPosition => {
                        self.p_bow_position = v;
                        self.s_bow_position.set_target(v);
                    }
                    ParamId::BowVelocity => {
                        self.p_bow_velocity = v;
                        self.s_bow_velocity.set_target(v);
                    }
                    ParamId::RosinNoise => {
                        self.p_rosin_grit = v;
                        self.s_rosin_grit.set_target(v);
                    }
                    ParamId::VibratoDepth => {
                        self.p_vibrato_depth = v;
                        self.s_vibrato_depth.set_target(v);
                    }
                    ParamId::VibratoRate => {
                        let hz = 2.5 + 6.0 * v;
                        self.p_vibrato_rate_hz = hz;
                        self.s_vibrato_rate.set_target(hz);
                    }
                    ParamId::BodyResonance => {
                        self.p_body_resonance = v;
                        self.s_body_resonance.set_target(v);
                    }
                    ParamId::BodySize => {
                        self.p_body_size = v;
                        self.s_body_size.set_target(v);
                    }
                    ParamId::StringDamping => {
                        self.p_string_damping = v;
                        self.s_string_damping.set_target(v);
                    }
                    ParamId::Dispersion => {
                        self.p_stiffness = v;
                        self.s_stiffness.set_target(v);
                    }
                    ParamId::PortamentoMs => {
                        self.p_portamento = v;
                    }
                    ParamId::RoomMix => {
                        self.p_chamber_space = v;
                        self.s_chamber_space.set_target(v);
                    }
                    ParamId::MasterGain => {
                        self.p_master_gain = v;
                        self.s_master_gain.set_target(v);
                    }
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn process_voice_sample(&mut self) -> f32 {
        let fs = self.sample_rate;
        let expr = self.s_expression.next();
        let bow_vel_p = self.s_bow_velocity.next();
        let bow_force_p = self.s_bow_force.next();
        let bow_pos_p = self.s_bow_position.next();
        let rosin = self.s_rosin_grit.next();
        let vib_depth = self.s_vibrato_depth.next();
        let vib_rate_base = self.s_vibrato_rate.next();
        let damping = self.s_string_damping.next();
        let stiffness = self.s_stiffness.next();
        let body_mix = self.s_body_resonance.next();
        let body_size = self.s_body_size.next();

        self.body.update_coeffs(self.instrument, body_size, false);

        // Slow 1/f human micro-drift (~1.6 Hz) for organic bow arm & vibrato rate
        let white = self.rng.next_bipolar();
        let drift_pole = lp_pole(1.6, fs);
        self.human_drift_lp = (1.0 - drift_pole) * white + drift_pole * self.human_drift_lp;
        let human_drift = (self.human_drift_lp * 15.0).clamp(-1.0, 1.0);

        // Sample-rate-invariant expressive transient decays
        self.bow_change_env *= sr_decay(0.024, fs);
        self.legato_dip_env *= sr_decay(0.030, fs);
        self.string_cross_env *= sr_decay(0.022, fs);
        self.micro_intonation_env *= sr_decay(0.028, fs);

        // M1/M2 [0, 80 ms] startup pitch-glide, rosin burst & subharmonic (strictly 0 by 80 ms)
        let profile = bowed_acoustic_profile(self.instrument.as_index());
        let (attack_cents, attack_burst, attack_sub, micro_gate) =
            if self.attack_age_s < ATTACK_WINDOW_S && self.articulation != BowedArticulation::Pizzicato
            {
                let t_norm = (self.attack_age_s / ATTACK_WINDOW_S).clamp(0.0, 1.0);
                let leg_scale = if self.legato_attack { 0.25 } else { 1.0 };
                let tail_fade = ((1.0 - t_norm) * 4.0).clamp(0.0, 1.0);
                let c = eval_curve_16(&profile.attack_pitch_cents, t_norm)
                    * leg_scale
                    * self.calibration.startup_glide_scale;
                let b = eval_curve_16(&profile.attack_noise_burst, t_norm) * leg_scale * tail_fade;
                let s = eval_curve_16(&profile.attack_subharmonic, t_norm)
                    * leg_scale
                    * self.calibration.startup_subharm_depth;
                self.attack_age_s += 1.0 / fs;
                (c, b, s, 1.0 - t_norm)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };

        // Vibrato LFO coupled to CC11 Expression (blooms with expression)
        if self.active_note.is_some() && self.articulation == BowedArticulation::Legato {
            self.vibrato_onset = (self.vibrato_onset + 1.0 / (0.30 * fs)).min(1.0);
        } else {
            self.vibrato_onset = (self.vibrato_onset - 1.0 / (0.08 * fs)).max(0.0);
        }
        let vib_rate = (vib_rate_base * (0.94 + 0.12 * expr) + 0.25 * human_drift).clamp(2.5, 9.0);
        self.vibrato_phase += vib_rate / fs;
        if self.vibrato_phase >= 1.0 {
            self.vibrato_phase -= 1.0;
        }
        let vib_wave = (self.vibrato_phase * TAU).sin();
        let vib_env = self.vibrato_onset * self.vibrato_onset;
        let vib_bloom = 0.72 + 0.48 * expr;
        let vib_semi = vib_wave * vib_depth * 0.30 * vib_env * vib_bloom;

        let (fmin, fmax) = self.instrument.pitch_range_hz();
        let midi_pitch = self.pitch_smoother.next()
            + self.pitch_bend_semitones
            + vib_semi
            + self.micro_intonation_env * micro_gate
            + attack_cents * 0.01;
        let freq_hz = midi_note_to_hz(midi_pitch).clamp(fmin, fmax);

        // Bow position beta: 0.05 (sul ponticello) .. 0.32 (sul tasto) + subtle arm drift
        let beta = (0.055 + 0.265 * bow_pos_p + 0.004 * human_drift).clamp(0.05, 0.34);

        let gate = self.gate_env.next();

        // Compute articulation-specific excitation (Legato/Detaché vs Spiccato vs Pizzicato)
        let (active_bow, bow_vel, bow_force, pluck_exc) = match self.articulation {
            BowedArticulation::Pizzicato => {
                // Smooth finger-flesh half-sine pluck pulse (~3.5 ms) into the waveguide
                let pluck = if self.pizz_active {
                    let dur_s = match self.instrument {
                        BowedInstrument::Violin => 0.0024,
                        BowedInstrument::Viola => 0.0030,
                        BowedInstrument::Cello => 0.0042,
                        BowedInstrument::Contrabass => 0.0058,
                    };
                    self.pizz_phase += 1.0 / (dur_s * fs);
                    if self.pizz_phase >= 1.0 {
                        self.pizz_active = false;
                        0.0
                    } else {
                        let env = (self.pizz_phase * PI).sin();
                        let amp = 0.58 * self.note_velocity * (0.45 + 0.55 * expr);
                        let raw_p = env * amp * (1.0 + 0.10 * white);
                        let p_pole = lp_pole(1800.0, fs);
                        self.pizz_lp = (1.0 - p_pole) * raw_p + p_pole * self.pizz_lp;
                        self.pizz_lp
                    }
                } else {
                    0.0
                };
                (false, 0.0, 0.0, pluck)
            }
            BowedArticulation::Spiccato => {
                // Ballistic bow-bounce envelope (~72 ms) -> crisp contact then free string ring-out
                self.spiccato_env *= sr_decay(0.042, fs);
                let contact = self.spiccato_env * gate;
                let is_on_string = contact > 0.06;
                let dyn_s = contact * (0.35 + 0.65 * expr) * (0.45 + 0.55 * self.note_velocity);
                let v_b = self.bow_direction * (0.12 + 0.46 * bow_vel_p) * dyn_s;
                let f_b = (bow_force_p * (0.40 + 0.60 * contact)).clamp(0.0, 1.0);
                (is_on_string, v_b, f_b, 0.0)
            }
            BowedArticulation::Legato => {
                let legato_scale = 1.0 - 0.24 * self.legato_dip_env - 0.16 * self.string_cross_env;
                let vib_am = 1.0 + 0.05 * vib_wave * vib_depth * vib_env;
                let arm_breath = 1.0 + 0.035 * human_drift;
                let dyn_scale = (gate
                    * expr
                    * (0.38 + 0.62 * self.note_velocity)
                    * legato_scale
                    * vib_am
                    * arm_breath)
                    .clamp(0.0, 1.35);

                // Bow-change transient adds momentary rosin bite & force accent
                let v_b = self.bow_direction * (0.05 + 0.42 * bow_vel_p) * dyn_scale;
                let f_b = (bow_force_p * (0.30 + 0.70 * expr) * gate * legato_scale
                    + 0.14 * self.bow_change_env * gate)
                    .clamp(0.0, 1.0);
                (gate > 0.005, v_b, f_b, 0.0)
            }
        };

        // Effective pp-to-ff bow-pressure harmonic bloom:
        // higher bow force & expression reduce string HF damping and open bridge & hair bandwidth
        let bloom = self.calibration.bow_pressure_bloom.clamp(0.2, 2.5);
        let dyn_drive =
            (expr * (0.45 + 0.55 * bow_force_p) * (0.42 + 0.58 * self.note_velocity))
                .clamp(0.0, 1.2);
        let eff_damping = (damping * self.calibration.string_damp_scale
            - bloom * 0.20 * (dyn_drive - 0.32))
            .clamp(0.03, 0.96);
        let bridge_cutoff_scale = (self.calibration.bridge_bright_scale
            * (0.40 + 0.94 * dyn_drive * bloom))
            .clamp(0.28, 2.2);
        let hair_compliance_hz = (self.calibration.hair_compliance_hz
            * (0.38 + 0.90 * dyn_drive * bloom))
            .clamp(1100.0, 9500.0);

        let rosin_trans_env = (attack_burst * 0.75 * gate
            + self.bow_change_env * 1.15
            + self.spiccato_env * 1.10
            + self.string_cross_env * 0.95)
            .clamp(0.0, 2.0);

        let bridge_sig = self.string.process_sample(
            &mut self.bow,
            self.instrument,
            freq_hz,
            beta,
            bow_vel,
            bow_force,
            pluck_exc,
            eff_damping,
            stiffness,
            rosin + 0.25 * self.bow_change_env,
            rosin_trans_env,
            bridge_cutoff_scale,
            hair_compliance_hz,
            active_bow,
            self.body.bridge_admittance_feedback(),
            self.room_pressure_in,
            fs,
            &mut self.rng,
        );

        // Track phase & fundamental RMS for PitchSyncResidualShaper + [0, 80 ms] subharmonic
        self.osc_phase += TAU * freq_hz / fs;
        if self.osc_phase >= TAU {
            self.osc_phase -= TAU;
        }
        let sub_f0 = (0.5 * freq_hz).clamp(20.0, fs * 0.42);
        self.sub_phase += TAU * sub_f0 / fs;
        if self.sub_phase >= TAU {
            self.sub_phase -= TAU;
        }

        let fund_pole = lp_pole((freq_hz * 1.35).clamp(40.0, fs * 0.40), fs);
        self.fund_lp = (1.0 - fund_pole) * bridge_sig + fund_pole * self.fund_lp;
        let fund_rms = self.fund_lp.abs() * 1.1;

        let res_params = self.calibration.residual_params();
        let rosin_res = if gate > 1e-4 {
            self.residual_shaper.process(
                white,
                freq_hz,
                self.osc_phase,
                fund_rms,
                rosin_trans_env,
                (rosin * 2.2).clamp(0.0, 1.5),
                &res_params,
                fs,
            )
        } else {
            0.0
        };

        let sub_sig = if attack_sub > 1e-5 {
            attack_sub * fund_rms * self.sub_phase.sin()
        } else {
            0.0
        };

        let bridge_total = bridge_sig + rosin_res + sub_sig;
        let ir_sig = self.body_ir.process_sample(bridge_total);
        let modal_sig = self.body.process(bridge_total);
        let ir_w = self.calibration.body_ir_mix.clamp(0.0, 1.0);
        let modal_w = self.calibration.modal_body_mix.clamp(0.0, 1.5);
        let body_combined = ir_sig * ir_w * 0.65 + modal_sig * modal_w * 2.2;
        let mixed = bridge_total * (1.0 - body_mix) * 0.42 + body_combined * body_mix;

        if mixed.is_finite() {
            mixed
        } else {
            self.string.clear();
            self.bow.clear();
            self.body.clear();
            self.body_ir.clear();
            self.residual_shaper.clear();
            0.0
        }
    }

    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let mono = self.process_voice_sample();
            let space_mix = self.s_chamber_space.next();
            let master_norm = self.s_master_gain.next();
            let master_db = -24.0 + 30.0 * master_norm;
            let master_lin = 10.0_f32.powf(master_db * 0.05);

            let (wet_l, wet_r) = self.chamber.process(mono);
            let dry_gain = 1.0 - space_mix * 0.32;
            out_l[i] = soft_limit((mono * dry_gain + wet_l * space_mix) * master_lin);
            out_r[i] = soft_limit((mono * dry_gain + wet_r * space_mix) * master_lin);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

impl SympInstrument for SympBowedV3Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.bowed_v3"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Bowed Strings V3"
    }

    fn category(&self) -> &'static str {
        "Strings"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        BOWED_V3_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.instrument.as_index() as f32,
            1 => self.articulation.as_index() as f32,
            2 => self.p_expression,
            3 => self.p_bow_velocity,
            4 => self.p_bow_force,
            5 => self.p_bow_position,
            6 => self.p_rosin_grit,
            7 => self.p_vibrato_depth,
            8 => self.p_vibrato_rate_hz,
            9 => self.p_portamento,
            10 => self.p_string_damping,
            11 => self.p_stiffness,
            12 => self.p_body_resonance,
            13 => self.p_body_size,
            14 => self.p_chamber_space,
            15 => self.p_master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = BOWED_V3_PARAM_SPECS.get(id as usize) else {
            return;
        };
        let v = spec.clamp(value);
        match id {
            0 => {
                let next = BowedInstrument::from_index(v as usize);
                if next != self.instrument {
                    self.instrument = next;
                    self.calibration = BowedV3Calibration::for_instrument(next);
                    self.string.clear();
                    self.bow.clear();
                    self.body.update_coeffs(next, self.p_body_size, true);
                    self.body_ir
                        .load_ir_48k(bowed_body_ir_48k(next.as_index()), self.sample_rate);
                    self.body_ir.clear();
                    self.residual_shaper.clear();
                }
            }
            1 => {
                self.articulation = BowedArticulation::from_index(v as usize);
            }
            2 => {
                self.p_expression = v;
                self.s_expression.set_target(v);
            }
            3 => {
                self.p_bow_velocity = v;
                self.s_bow_velocity.set_target(v);
            }
            4 => {
                self.p_bow_force = v;
                self.s_bow_force.set_target(v);
            }
            5 => {
                self.p_bow_position = v;
                self.s_bow_position.set_target(v);
            }
            6 => {
                self.p_rosin_grit = v;
                self.s_rosin_grit.set_target(v);
            }
            7 => {
                self.p_vibrato_depth = v;
                self.s_vibrato_depth.set_target(v);
            }
            8 => {
                self.p_vibrato_rate_hz = v;
                self.s_vibrato_rate.set_target(v);
            }
            9 => {
                self.p_portamento = v;
            }
            10 => {
                self.p_string_damping = v;
                self.s_string_damping.set_target(v);
            }
            11 => {
                self.p_stiffness = v;
                self.s_stiffness.set_target(v);
            }
            12 => {
                self.p_body_resonance = v;
                self.s_body_resonance.set_target(v);
            }
            13 => {
                self.p_body_size = v;
                self.s_body_size.set_target(v);
            }
            14 => {
                self.p_chamber_space = v;
                self.s_chamber_space.set_target(v);
            }
            15 => {
                self.p_master_gain = v;
                self.s_master_gain.set_target(v);
            }
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        BowedV3Preset::ALL.len()
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(BowedV3Preset::ALL.len() - 1);
        let p = BowedV3Preset::ALL[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Factory",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(BowedV3Preset::ALL.len() - 1);
        let p = BowedV3Preset::ALL[idx];
        let inst_changed = p.instrument != self.instrument;
        self.instrument = p.instrument;
        self.articulation = p.articulation;
        self.p_expression = p.expression;
        self.p_bow_velocity = p.bow_velocity;
        self.p_bow_force = p.bow_force;
        self.p_bow_position = p.bow_position;
        self.p_rosin_grit = p.rosin_grit;
        self.p_vibrato_depth = p.vibrato_depth;
        self.p_vibrato_rate_hz = p.vibrato_rate_hz;
        self.p_portamento = p.portamento;
        self.p_string_damping = p.string_damping;
        self.p_stiffness = p.stiffness;
        self.p_body_resonance = p.body_resonance;
        self.p_body_size = p.body_size;
        self.p_chamber_space = p.chamber_space;
        self.p_master_gain = p.master_gain;

        self.s_expression.set_target(p.expression);
        self.s_bow_velocity.set_target(p.bow_velocity);
        self.s_bow_force.set_target(p.bow_force);
        self.s_bow_position.set_target(p.bow_position);
        self.s_rosin_grit.set_target(p.rosin_grit);
        self.s_vibrato_depth.set_target(p.vibrato_depth);
        self.s_vibrato_rate.set_target(p.vibrato_rate_hz);
        self.s_string_damping.set_target(p.string_damping);
        self.s_stiffness.set_target(p.stiffness);
        self.s_body_resonance.set_target(p.body_resonance);
        self.s_body_size.set_target(p.body_size);
        self.s_chamber_space.set_target(p.chamber_space);
        self.s_master_gain.set_target(p.master_gain);

        self.body.update_coeffs(p.instrument, p.body_size, inst_changed);
        if inst_changed {
            self.calibration = BowedV3Calibration::for_instrument(p.instrument);
            self.string.clear();
            self.bow.clear();
            self.body_ir
                .load_ir_48k(bowed_body_ir_48k(p.instrument.as_index()), self.sample_rate);
            self.body_ir.clear();
            self.residual_shaper.clear();
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        SympBowedV3Engine::set_sample_rate(self, sr);
    }

    fn reset(&mut self) {
        SympBowedV3Engine::reset(self);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympBowedV3Engine::process(self, events, out_l, out_r);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    fn render_blocks(eng: &mut SympBowedV3Engine, note: u8, blocks: usize) -> (f32, f32) {
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note,
                velocity: 0.86,
            },
        }];
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for blk in 0..blocks {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            eng.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite output detected!");
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
            }
        }
        let rms = (energy / (blocks as f32 * 128.0)).sqrt();
        (rms, peak)
    }

    #[test]
    fn engine_is_send_and_trait_surface_roundtrips() {
        assert_send::<SympBowedV3Engine>();
        let mut eng = SympBowedV3Engine::new(48_000.0, BowedInstrument::Violin);
        assert_eq!(eng.instrument_id(), "org.symp.bowed_v3");
        assert_eq!(eng.display_name(), "SYMP Bowed Strings V3");
        assert_eq!(eng.category(), "Strings");
        assert_eq!(eng.param_specs().len(), BOWED_V3_PARAM_COUNT);
        assert_eq!(eng.preset_count(), BOWED_V3_PRESET_COUNT);

        for spec in eng.param_specs() {
            let test_v = spec.clamp(spec.min + (spec.max - spec.min) * 0.41);
            eng.set_param(spec.id, test_v);
            let got = eng.get_param(spec.id);
            assert!(
                (got - test_v).abs() < 1e-4,
                "Param {} roundtrip failed: expected {test_v}, got {got}",
                spec.name
            );
        }
    }

    #[test]
    fn all_12_presets_render_finite_bounded_audible_stereo() {
        // Appropriate idiomatic pitch for each preset (Violin, Viola, Cello, Contrabass)
        let test_notes: [u8; BOWED_V3_PRESET_COUNT] = [
            69, 69, 69, 69, // Violin A4
            62, 62, 62, // Viola D4
            50, 50, 50, // Cello D3
            36, 36, // Contrabass C2
        ];
        for idx in 0..BowedV3Preset::ALL.len() {
            let mut eng = SympBowedV3Engine::from_preset(48_000.0, BowedV3Preset::ALL[idx]);
            let meta = eng.preset_meta(idx);
            let blocks = if BowedV3Preset::ALL[idx].articulation == BowedArticulation::Legato {
                320
            } else {
                120
            };
            let (rms, peak) = render_blocks(&mut eng, test_notes[idx], blocks);
            assert!(
                rms > 0.012,
                "Preset '{}' too quiet: rms={rms}, peak={peak}",
                meta.name
            );
            assert!(
                peak <= 1.0,
                "Preset '{}' exceeded limiter bound 1.0: peak={peak}",
                meta.name
            );
        }
    }

    #[test]
    fn pitch_accuracy_a4_440hz_autocorrelation() {
        let fs = 48_000.0_f32;
        let mut eng = SympBowedV3Engine::from_preset(fs, BowedV3Preset::ALL[0]);
        // Disable vibrato & chamber space for clean steady-state pitch measurement
        eng.set_param(7, 0.0); // Vibrato Depth = 0
        eng.set_param(14, 0.0); // Chamber Space = 0

        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 69, // A4 = 440 Hz
                velocity: 0.85,
            },
        }];

        // Warm up 300 ms so Helmholtz motion locks in and micro-intonation settles
        for blk in 0..225 {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            eng.process(evs, &mut out_l, &mut out_r);
        }

        // Capture 2048 steady-state samples
        let mut cap = [0.0_f32; 2048];
        for blk in 0..32 {
            eng.process(&[], &mut out_l, &mut out_r);
            cap[blk * 64..(blk + 1) * 64].copy_from_slice(&out_l);
        }

        // Autocorrelation lag search around 440 Hz (lag = 48000 / 440 = 109.09 samples)
        let min_lag = 85usize; // ~565 Hz
        let max_lag = 140usize; // ~343 Hz
        let mut best_lag = min_lag;
        let mut best_corr = f32::NEG_INFINITY;
        for lag in min_lag..=max_lag {
            let mut sum = 0.0_f32;
            for i in 0..(cap.len() - max_lag) {
                sum += cap[i] * cap[i + lag];
            }
            if sum > best_corr {
                best_corr = sum;
                best_lag = lag;
            }
        }

        // Parabolic interpolation around best_lag for sub-sample precision
        let corr_at = |lag: usize| -> f32 {
            let mut s = 0.0_f32;
            for i in 0..(cap.len() - max_lag) {
                s += cap[i] * cap[i + lag];
            }
            s
        };
        let y_m1 = corr_at(best_lag.saturating_sub(1));
        let y_0 = best_corr;
        let y_p1 = corr_at((best_lag + 1).min(max_lag));
        let denom = y_m1 - 2.0 * y_0 + y_p1;
        let delta = if denom.abs() > 1e-6 {
            0.5 * (y_m1 - y_p1) / denom
        } else {
            0.0
        };
        let est_period = best_lag as f32 + delta.clamp(-0.5, 0.5);
        let est_hz = fs / est_period;
        let err_cents = 1200.0 * (est_hz / 440.0).log2().abs();

        assert!(
            err_cents < 15.0,
            "A4 pitch error too large: est_hz={est_hz:.2} Hz ({err_cents:.1} cents, period={est_period:.2})"
        );
    }

    #[test]
    fn sul_ponticello_is_brighter_than_sul_tasto_and_legato_stays_stable() {
        let fs = 48_000.0_f32;
        let measure_zcr = |bow_pos: f32| -> f32 {
            let mut eng = SympBowedV3Engine::from_preset(fs, BowedV3Preset::ALL[0]);
            eng.set_param(5, bow_pos);
            eng.set_param(7, 0.0);
            eng.set_param(14, 0.0);
            let mut out_l = [0.0_f32; 64];
            let mut out_r = [0.0_f32; 64];
            let note_on = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 69,
                    velocity: 0.85,
                },
            }];
            let mut prev = 0.0_f32;
            let mut crossings = 0usize;
            let mut total = 0usize;
            for blk in 0..240 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                eng.process(evs, &mut out_l, &mut out_r);
                if blk >= 160 {
                    for &s in &out_l {
                        if (prev <= 0.0 && s > 0.0) || (prev >= 0.0 && s < 0.0) {
                            crossings += 1;
                        }
                        prev = s;
                        total += 1;
                    }
                }
            }
            crossings as f32 / total as f32
        };

        let zcr_pont = measure_zcr(0.05);
        let zcr_tasto = measure_zcr(0.85);
        assert!(
            zcr_pont > zcr_tasto,
            "Expected sul ponticello ZCR ({zcr_pont:.4}) > sul tasto ZCR ({zcr_tasto:.4})"
        );

        // Legato + string-crossing + CC11 sweep stability check
        let mut eng = SympBowedV3Engine::from_preset(fs, BowedV3Preset::ALL[8]);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let n1 = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 48,
                velocity: 0.85,
            },
        }];
        let n2 = [SympEvent {
            sample_offset: 12,
            kind: SympEventKind::NoteOn {
                note: 57, // Crosses string + wide interval
                velocity: 0.90,
            },
        }];
        let mut peak = 0.0_f32;
        for blk in 0..300 {
            let evs: &[SympEvent] = match blk {
                0 => &n1,
                140 => &n2,
                _ => &[],
            };
            eng.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite());
                peak = peak.max(l.abs()).max(r.abs());
            }
        }
        assert!(peak > 0.05 && peak <= 1.0, "Legato peak out of range: {peak}");
    }

    #[test]
    fn zero_heap_allocations_in_process() {
        let mut eng = SympBowedV3Engine::from_preset(48_000.0, BowedV3Preset::ALL[0]);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 69,
                velocity: 0.88,
            },
        }];
        let cc11 = [SympEvent {
            sample_offset: 16,
            kind: SympEventKind::ControlChange {
                cc: 11,
                value: 0.92,
            },
        }];

        crate::tests::assert_zero_allocs("SympBowedV3Engine::process", || {
            for blk in 0..200 {
                let evs: &[SympEvent] = match blk {
                    0 => &note_on,
                    50 => &cc11,
                    _ => &[],
                };
                eng.process(evs, &mut out_l, &mut out_r);
            }
        });
    }

    #[test]
    fn bit_deterministic_and_sample_rate_invariant() {
        let evs = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 64,
                    velocity: 0.84,
                },
            },
            SympEvent {
                sample_offset: 32,
                kind: SympEventKind::ControlChange {
                    cc: 11,
                    value: 0.90,
                },
            },
        ];

        let mut a = SympBowedV3Engine::from_preset(48_000.0, BowedV3Preset::ALL[0]);
        let mut b = SympBowedV3Engine::from_preset(48_000.0, BowedV3Preset::ALL[0]);
        let (mut al, mut ar, mut bl, mut br) = ([0.0; 128], [0.0; 128], [0.0; 128], [0.0; 128]);
        a.process(&evs, &mut al, &mut ar);
        b.process(&evs, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        let mut eng48 = SympBowedV3Engine::from_preset(48_000.0, BowedV3Preset::ALL[7]);
        let (rms48, peak48) = render_blocks(&mut eng48, 50, 240);
        let mut eng96 = SympBowedV3Engine::from_preset(48_000.0, BowedV3Preset::ALL[7]);
        eng96.set_sample_rate(96_000.0);
        eng96.reset();
        let (rms96, peak96) = render_blocks(&mut eng96, 50, 480);

        assert!(rms48 > 0.015 && peak48 <= 1.0);
        assert!(rms96 > 0.015 && peak96 <= 1.0);
        let ratio = rms96 / rms48.max(1e-6);
        assert!(
            (0.60..=1.65).contains(&ratio),
            "96k/48k RMS drift: rms48={rms48}, rms96={rms96}, ratio={ratio}"
        );
    }

    #[test]
    fn sustain_rosin_floor_le_minus_35_db_and_zero_alloc_model_switch() {
        fn fft_mag_db_floor(samples: &[f32], f0_hz: f32, fs: f32) -> f32 {
            let n = 4096usize;
            let mut re = [0.0_f32; 4096];
            let mut im = [0.0_f32; 4096];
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
                if (f - k_near * f0_hz).abs() > 0.24 * f0_hz {
                    let m = (re[b] * re[b] + im[b] * im[b]).sqrt();
                    res_e += m * m;
                    res_cnt += 1;
                }
            }
            let res_rms = (res_e / res_cnt.max(1) as f32).sqrt();
            20.0 * (res_rms / f0_pk).max(1e-6).log10()
        }

        let fs = 48_000.0_f32;
        for &(preset_idx, note, f0) in &[(0usize, 69u8, 440.0_f32), (7usize, 50u8, 146.83_f32)] {
            let mut eng = SympBowedV3Engine::from_preset(fs, BowedV3Preset::ALL[preset_idx]);
            eng.set_param(7, 0.0); // Vibrato Depth = 0
            eng.set_param(14, 0.0); // Chamber Space = 0

            let note_on = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note,
                    velocity: 0.85,
                },
            }];
            let mut out_l = [0.0_f32; 64];
            let mut out_r = [0.0_f32; 64];
            let mut sustain = [0.0_f32; 4096];
            let mut s_pos = 0usize;

            for blk in 0..320 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                eng.process(evs, &mut out_l, &mut out_r);
                if blk >= 256 && s_pos < 4096 {
                    sustain[s_pos..s_pos + 64].copy_from_slice(&out_l);
                    s_pos += 64;
                }
            }
            let floor_db = fft_mag_db_floor(&sustain, f0, fs);
            assert!(
                floor_db <= -35.0,
                "Preset {} sustain rosin floor too loud: {floor_db:.2} dB (> -35 dB)",
                BowedV3Preset::ALL[preset_idx].name
            );
        }

        // Verify zero-alloc model/preset switching across Violin, Viola, Cello, Contrabass
        let mut eng = std::boxed::Box::new(SympBowedV3Engine::new(fs, BowedInstrument::Violin));
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        crate::tests::assert_zero_allocs("SympBowedV3Engine::model_switch", || {
            for inst_idx in 0..4 {
                eng.set_param(0, inst_idx as f32);
                eng.process(&[], &mut out_l, &mut out_r);
            }
            for p_idx in 0..BOWED_V3_PRESET_COUNT {
                eng.load_preset(p_idx);
                eng.process(&[], &mut out_l, &mut out_r);
            }
        });
    }
}
