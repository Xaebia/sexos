// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — Physical-Modeling Woodwinds, Conical-Bore Saxophones & Brass V3 (`SympWindsV3Engine`).
//!
//! Clean-room acoustic synthesis separating player performance actions from bore geometry:
//!
//! 1. **Conical vs. Cylindrical Fractional-Delay Bore Waveguide + Tone-Hole Cutoff Lattice:**
//!    - 1st-order Thiran allpass fractional delay with exact viscothermal phase-delay compensation.
//!    - Open tone-hole radiation high-pass lattice (Benade cutoff + 3-band body/bell formants).
//!    - Register-vent overblowing (octave vent for conical/flute/brass, 12th vent for clarinet).
//!    - Unconditionally stable feedback loops (`SrDcBlocker` + viscothermal damping + `Adaa1Tanh`).
//!
//! 2. **Three Dedicated Physical Exciters:**
//!    - **Single/Double-Reed Valve** (Tenor/Alto/Soprano Sax, Clarinet, Oboe): nonlinear reed
//!      reflection with embouchure bite, smooth mouthpiece facing beating, subtone warmth, and
//!      32 Hz vocal-tract growl AM.
//!    - **2-DOF Mass-Spring Lip Valve + Nonlinear Brass Shockwave Steepening** (Trumpet, Trombone,
//!      French Horn, Tuba): 2x sub-stepped coupled transverse/swinging lip oscillator with elastic
//!      collision, smooth velvet *pp* → nonlinear Burgers/Blackstock shockwave harmonic bloom at
//!      *ff*, plus Open / Straight / Cup / Harmon stem-wah mutes.
//!    - **Air-Jet Edge Tone + Overblow Vortex** (Concert Flute, Bamboo Shakuhachi): dedicated
//!      fractional jet delay line, phase-aligned labium deflection nonlinearity, breath chiff
//!      turbulence, and harmonic register overblowing.
//!
//! 3. **Continuous Player Performance Engine & Directional Stereo Radiation:**
//!    - CC2/CC11 breath pressure coupled to reed/lip stiffness & shockwave steepening, tonguing
//!      attack transient, 26 Hz flutter-tongue, 32 Hz growl, delayed human vibrato, legato glide,
//!      and bell/tone-hole directional stereo room radiation via 8-channel Householder `FdnSpace`.
//!
//! Hard real-time & `#![no_std]` invariants:
//! - Zero external crate dependencies, zero heap allocations in `new()`, `set_param()`,
//!   `load_preset()`, `reset()`, and `process()`.
//! - Sample-rate invariant across 44.1 / 48 / 96 kHz, bit-deterministic, finite output `|y| <= 1.0`.

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument,
};

use crate::body_ir::{
    winds_acoustic_profile, winds_body_ir_48k, BodyIrConvolver, PitchSyncResidualShaper,
    ResidualShaperParams, DDSP_ATTACK_KNOTS,
};
use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::{soft_limit, FdnSpace};

const WINDS_ATTACK_WINDOW_S: f32 = 0.080;

#[inline]
fn eval_curve_16(curve: &[f32; DDSP_ATTACK_KNOTS], t_norm: f32) -> f32 {
    let pos = t_norm.clamp(0.0, 1.0) * ((DDSP_ATTACK_KNOTS - 1) as f32);
    let idx = (pos as usize).min(DDSP_ATTACK_KNOTS - 2);
    let frac = pos - (idx as f32);
    curve[idx] + frac * (curve[idx + 1] - curve[idx])
}

/// Calibrated physics & residual-shaping parameters for [`SympWindsV3Engine`].
///
/// Exposed for closed-loop acoustic calibration via `moan-vibe-forge` without
/// heap allocations on the audio thread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindsV3Calibration {
    /// Multiplier for bore round-trip reflection magnitude (clamped `< 0.995`).
    pub refl_gain_scale: f32,
    /// Multiplier for viscothermal bore-wall low-pass damping cutoff (`Hz`).
    pub viscothermal_damp_scale: f32,
    /// Multiplier for Benade open tone-hole radiation cutoff (`Hz`).
    pub tonehole_cutoff_scale: f32,
    /// Multiplier for reed/lip/jet exciter coupling slope.
    pub exciter_slope_scale: f32,
    /// Multiplier for *pp*-to-*ff* nonlinear brass/reed bloom.
    pub shockwave_bloom_scale: f32,
    /// Dynamic threshold `[0.1..=0.8]` above which nonlinear shockwave/beating bloom engages.
    pub shockwave_threshold: f32,
    /// Multiplier for `[0, 80 ms]` startup pitch scoop (decays strictly to `0.0` at `80 ms`).
    pub scoop_cents_scale: f32,
    /// Multiplier for `[0, 80 ms]` breath/tonguing attack noise burst.
    pub attack_burst_scale: f32,
    /// Sustain breath residual floor in dB relative to fundamental RMS (`<= -35.0 dB`).
    pub residual_sustain_db: f32,
    /// Transient breath/chiff burst gain on tonguing, key clicks, and onset.
    pub residual_transient_gain: f32,
    /// Pitch-tracking harmonic ceiling multiplier (`cutoff <= min(k_max * f0, ceiling_hz)`).
    pub residual_k_max: f32,
    /// Absolute sustain low-pass ceiling for breath turbulence (`Hz`).
    pub residual_ceiling_hz: f32,
    /// Pitch-synchronous AM modulation depth for breath turbulence.
    pub residual_mod_depth: f32,
    /// Dual L/R deconvolved body/bell IR wet blend (`0.0..=1.0`).
    pub body_ir_mix: f32,
    /// Parallel 3-band tonehole/bell formant emphasis (`0.2..=1.5`).
    pub formant_mix: f32,
}

impl WindsV3Calibration {
    /// Return the committed, M1/M3-calibrated physics profile for `model`.
    pub const fn for_model(model: WindsV3Model) -> Self {
        match model {
            WindsV3Model::TenorSax => Self {
                refl_gain_scale: 1.002,
                viscothermal_damp_scale: 0.851,
                tonehole_cutoff_scale: 1.087,
                exciter_slope_scale: 1.058,
                shockwave_bloom_scale: 0.75,
                shockwave_threshold: 0.4175,
                scoop_cents_scale: 1.0,
                attack_burst_scale: 1.0,
                residual_sustain_db: -37.5,
                residual_transient_gain: 0.028,
                residual_k_max: 6.0,
                residual_ceiling_hz: 2600.0,
                residual_mod_depth: 0.34,
                body_ir_mix: 0.28,
                formant_mix: 0.58,
            },
            WindsV3Model::AltoSax | WindsV3Model::SopranoSax => Self {
                refl_gain_scale: 1.002,
                viscothermal_damp_scale: 0.85,
                tonehole_cutoff_scale: 1.05,
                exciter_slope_scale: 0.98,
                shockwave_bloom_scale: 0.80,
                shockwave_threshold: 0.38,
                scoop_cents_scale: 1.0,
                attack_burst_scale: 0.95,
                residual_sustain_db: -39.0,
                residual_transient_gain: 0.028,
                residual_k_max: 5.5,
                residual_ceiling_hz: 2200.0,
                residual_mod_depth: 0.34,
                body_ir_mix: 0.34,
                formant_mix: 0.84,
            },
            WindsV3Model::Clarinet | WindsV3Model::Oboe => Self {
                refl_gain_scale: 1.0,
                viscothermal_damp_scale: 0.88,
                tonehole_cutoff_scale: 0.95,
                exciter_slope_scale: 1.0,
                shockwave_bloom_scale: 0.75,
                shockwave_threshold: 0.42,
                scoop_cents_scale: 0.85,
                attack_burst_scale: 0.90,
                residual_sustain_db: -40.0,
                residual_transient_gain: 0.026,
                residual_k_max: 5.5,
                residual_ceiling_hz: 2100.0,
                residual_mod_depth: 0.30,
                body_ir_mix: 0.32,
                formant_mix: 0.88,
            },
            WindsV3Model::Trumpet => Self {
                refl_gain_scale: 1.002,
                viscothermal_damp_scale: 1.36,
                tonehole_cutoff_scale: 0.95,
                exciter_slope_scale: 1.06,
                shockwave_bloom_scale: 1.22,
                shockwave_threshold: 0.22,
                scoop_cents_scale: 1.0,
                attack_burst_scale: 1.0,
                residual_sustain_db: -39.0,
                residual_transient_gain: 0.028,
                residual_k_max: 6.5,
                residual_ceiling_hz: 3600.0,
                residual_mod_depth: 0.30,
                body_ir_mix: 0.44,
                formant_mix: 0.92,
            },
            WindsV3Model::Trombone | WindsV3Model::FrenchHorn | WindsV3Model::Tuba => Self {
                refl_gain_scale: 1.000,
                viscothermal_damp_scale: 0.82,
                tonehole_cutoff_scale: 0.88,
                exciter_slope_scale: 0.98,
                shockwave_bloom_scale: 0.64,
                shockwave_threshold: 0.44,
                scoop_cents_scale: 1.0,
                attack_burst_scale: 0.90,
                residual_sustain_db: -40.5,
                residual_transient_gain: 0.026,
                residual_k_max: 5.5,
                residual_ceiling_hz: 2400.0,
                residual_mod_depth: 0.28,
                body_ir_mix: 0.34,
                formant_mix: 0.84,
            },
            WindsV3Model::ConcertFlute | WindsV3Model::Shakuhachi => Self {
                refl_gain_scale: 1.0,
                viscothermal_damp_scale: 0.88,
                tonehole_cutoff_scale: 0.92,
                exciter_slope_scale: 1.0,
                shockwave_bloom_scale: 0.80,
                shockwave_threshold: 0.45,
                scoop_cents_scale: 1.0,
                attack_burst_scale: 1.05,
                residual_sustain_db: -36.5,
                residual_transient_gain: 0.032,
                residual_k_max: 6.5,
                residual_ceiling_hz: 3600.0,
                residual_mod_depth: 0.28,
                body_ir_mix: 0.30,
                formant_mix: 0.85,
            },
        }
    }

    #[inline]
    pub fn residual_params(&self) -> ResidualShaperParams {
        ResidualShaperParams {
            sustain_floor_db: self.residual_sustain_db.clamp(-60.0, -35.0),
            transient_gain: self.residual_transient_gain.clamp(0.0, 0.5),
            k_max: self.residual_k_max.clamp(2.0, 12.0),
            ceiling_hz: self.residual_ceiling_hz.clamp(200.0, 4600.0),
            mod_depth: self.residual_mod_depth.clamp(0.0, 0.75),
            q: 0.78,
        }
    }
}

impl Default for WindsV3Calibration {
    fn default() -> Self {
        Self::for_model(WindsV3Model::TenorSax)
    }
}

const MAX_BORE_DELAY: usize = 4096; // Supports down to ~24 Hz at 96 kHz
const BORE_MASK: usize = MAX_BORE_DELAY - 1;
const MAX_JET_DELAY: usize = 2048;
const JET_MASK: usize = MAX_JET_DELAY - 1;
const SHOCK_DELAY_LEN: usize = 64;
const SHOCK_MASK: usize = SHOCK_DELAY_LEN - 1;
const STEREO_DECORR_LEN: usize = 128;
const STEREO_MASK: usize = STEREO_DECORR_LEN - 1;

// ============================================================================
// Sample-Rate-Invariant Helpers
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

/// Exact phase delay (in samples) of a 1-pole low-pass filter
/// `H(z) = (1 - a) / (1 - a z^-1)` evaluated at frequency `f_hz`.
#[inline]
fn lp_phase_delay_samples(pole: f32, f_hz: f32, fs: f32) -> f32 {
    let w = (TAU * f_hz / fs.max(8000.0)).clamp(1e-4, PI * 0.95);
    let (sw, cw) = w.sin_cos();
    let phi = (pole * sw).atan2(1.0 - pole * cw);
    (phi / w).max(0.0)
}

// ============================================================================
// Public Enums: Instrument Models, Bore Profiles, Exciters & Brass Mutes
// ============================================================================

/// Physical exciter family for `SympWindsV3Engine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindsV3Exciter {
    SingleReed,
    LipValve,
    AirJet,
}

/// Acoustic bore geometry profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoreProfile {
    /// Conical bore (Saxophones, Oboe): full-period standing wave, all harmonics (even + odd).
    Conical,
    /// Stopped cylindrical bore (Clarinet): half-period standing wave, predominantly odd harmonics.
    CylindricalStopped,
    /// Open-open cylindrical/notched bore (Flute, Shakuhachi): full-period standing wave.
    CylindricalOpen,
    /// Flared brass bore (Trumpet, Trombone, French Horn, Tuba): full harmonic series + shockwave.
    FlaredBrass,
}

/// Acoustic brass mute mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindsV3Mute {
    Open = 0,
    Straight = 1,
    Cup = 2,
    Harmon = 3,
}

impl WindsV3Mute {
    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Open,
            1 => Self::Straight,
            2 => Self::Cup,
            _ => Self::Harmon,
        }
    }

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

/// Physical wind & brass instrument models in `SympWindsV3Engine`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindsV3Model {
    TenorSax = 0,
    AltoSax = 1,
    SopranoSax = 2,
    Clarinet = 3,
    Oboe = 4,
    Trumpet = 5,
    Trombone = 6,
    FrenchHorn = 7,
    Tuba = 8,
    ConcertFlute = 9,
    Shakuhachi = 10,
}

impl WindsV3Model {
    pub const COUNT: usize = 11;

    #[inline]
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::TenorSax,
            1 => Self::AltoSax,
            2 => Self::SopranoSax,
            3 => Self::Clarinet,
            4 => Self::Oboe,
            5 => Self::Trumpet,
            6 => Self::Trombone,
            7 => Self::FrenchHorn,
            8 => Self::Tuba,
            9 => Self::ConcertFlute,
            _ => Self::Shakuhachi,
        }
    }

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn geometry(self) -> BoreGeometry {
        BORE_GEOMETRIES[self as usize]
    }
}

/// Static acoustic bore geometry & radiation descriptor (separated from player performance actions).
#[derive(Debug, Clone, Copy)]
pub struct BoreGeometry {
    pub exciter: WindsV3Exciter,
    pub bore_profile: BoreProfile,
    pub pitch_range_hz: (f32, f32),
    /// Benade open tone-hole radiation cutoff frequency (Hz).
    pub tonehole_cutoff_hz: f32,
    /// Viscothermal bore wall damping low-pass cutoff (Hz).
    pub viscothermal_damp_hz: f32,
    /// Round-trip bore reflection magnitude (`< 1.0`).
    pub refl_gain: f32,
    /// Exciter bias (reed offset / lip rest aperture / jet delay ratio).
    pub exciter_bias: f32,
    /// Exciter slope / coupling strength.
    pub exciter_slope: f32,
    /// Smooth beating / collision threshold.
    pub beating_thresh: f32,
    /// Three characteristic body/bell/tone-hole formants: `(fc_hz, q, gain)`.
    pub formants: [(f32, f32, f32); 3],
    /// Characteristic breath chiff / turbulence center frequency (Hz).
    pub breath_noise_fc: f32,
    /// Base breath turbulence scale.
    pub breath_noise_gain: f32,
    /// Output normalization gain so all 11 instruments sit at matched musical RMS.
    pub output_trim: f32,
}

const BORE_GEOMETRIES: [BoreGeometry; WindsV3Model::COUNT] = [
    // 0: TenorSax — Wide conical brass bore, warm singing vocal formants (~680 Hz, ~1.25 kHz, ~2.4 kHz)
    BoreGeometry {
        exciter: WindsV3Exciter::SingleReed,
        bore_profile: BoreProfile::Conical,
        pitch_range_hz: (98.0, 920.0),
        tonehole_cutoff_hz: 1120.0,
        viscothermal_damp_hz: 3600.0,
        refl_gain: 0.948,
        exciter_bias: 0.70,
        exciter_slope: -0.45,
        beating_thresh: 0.46,
        formants: [(580.0, 2.2, 0.50), (1240.0, 2.6, 0.54), (2450.0, 2.4, 0.28)],
        breath_noise_fc: 2400.0,
        breath_noise_gain: 0.085,
        output_trim: 0.94,
    },
    // 1: AltoSax — Medium conical bore, focused expressive upper-mid bite
    BoreGeometry {
        exciter: WindsV3Exciter::SingleReed,
        bore_profile: BoreProfile::Conical,
        pitch_range_hz: (130.0, 1180.0),
        tonehole_cutoff_hz: 1450.0,
        viscothermal_damp_hz: 3900.0,
        refl_gain: 0.945,
        exciter_bias: 0.69,
        exciter_slope: -0.46,
        beating_thresh: 0.58,
        formants: [(760.0, 2.3, 0.52), (1620.0, 2.7, 0.66), (3100.0, 2.4, 0.38)],
        breath_noise_fc: 2900.0,
        breath_noise_gain: 0.080,
        output_trim: 0.84,
    },
    // 2: SopranoSax — Narrow straight conical bore, lyrical oboe-adjacent shimmer
    BoreGeometry {
        exciter: WindsV3Exciter::SingleReed,
        bore_profile: BoreProfile::Conical,
        pitch_range_hz: (196.0, 1580.0),
        tonehole_cutoff_hz: 1850.0,
        viscothermal_damp_hz: 4600.0,
        refl_gain: 0.942,
        exciter_bias: 0.68,
        exciter_slope: -0.46,
        beating_thresh: 0.55,
        formants: [(980.0, 2.5, 0.56), (2150.0, 2.8, 0.64), (3900.0, 2.2, 0.34)],
        breath_noise_fc: 3400.0,
        breath_noise_gain: 0.075,
        output_trim: 0.82,
    },
    // 3: Clarinet — Stopped cylindrical grenadilla bore, hollow woody odd-harmonic chalumeau/clarion
    BoreGeometry {
        exciter: WindsV3Exciter::SingleReed,
        bore_profile: BoreProfile::CylindricalStopped,
        pitch_range_hz: (138.0, 1650.0),
        tonehole_cutoff_hz: 1500.0,
        viscothermal_damp_hz: 3600.0,
        refl_gain: 0.965,
        exciter_bias: 0.68,
        exciter_slope: -0.58,
        beating_thresh: 0.68,
        formants: [(520.0, 2.0, 0.48), (1520.0, 2.9, 0.64), (2950.0, 2.4, 0.30)],
        breath_noise_fc: 2600.0,
        breath_noise_gain: 0.068,
        output_trim: 0.92,
    },
    // 4: Oboe — Narrow conical double-reed bore, poignant nasal pastoral formants (~1.1 kHz & ~2.7 kHz)
    BoreGeometry {
        exciter: WindsV3Exciter::SingleReed,
        bore_profile: BoreProfile::Conical,
        pitch_range_hz: (220.0, 1600.0),
        tonehole_cutoff_hz: 1380.0,
        viscothermal_damp_hz: 4200.0,
        refl_gain: 0.940,
        exciter_bias: 0.64,
        exciter_slope: -0.50,
        beating_thresh: 0.44,
        formants: [(1080.0, 3.6, 0.78), (2680.0, 3.4, 0.72), (4200.0, 2.5, 0.28)],
        breath_noise_fc: 3200.0,
        breath_noise_gain: 0.055,
        output_trim: 0.80,
    },
    // 5: Trumpet — Flared Bb brass bore, velvety pp -> heroic shockwave ff
    BoreGeometry {
        exciter: WindsV3Exciter::LipValve,
        bore_profile: BoreProfile::FlaredBrass,
        pitch_range_hz: (155.0, 1450.0),
        tonehole_cutoff_hz: 1580.0,
        viscothermal_damp_hz: 5600.0,
        refl_gain: 0.942,
        exciter_bias: 0.16,
        exciter_slope: 1.15,
        beating_thresh: 0.24,
        formants: [(720.0, 1.8, 0.38), (1380.0, 2.4, 0.62), (2650.0, 2.2, 0.58)],
        breath_noise_fc: 1850.0,
        breath_noise_gain: 0.055,
        output_trim: 1.05,
    },
    // 6: Trombone — Wide cylindrical-to-flared slide bore, noble orchestral mid-low power
    BoreGeometry {
        exciter: WindsV3Exciter::LipValve,
        bore_profile: BoreProfile::FlaredBrass,
        pitch_range_hz: (55.0, 760.0),
        tonehole_cutoff_hz: 780.0,
        viscothermal_damp_hz: 3100.0,
        refl_gain: 0.925,
        exciter_bias: 0.18,
        exciter_slope: 1.10,
        beating_thresh: 0.26,
        formants: [(360.0, 1.9, 0.54), (780.0, 2.3, 0.66), (1680.0, 2.1, 0.44)],
        breath_noise_fc: 1150.0,
        breath_noise_gain: 0.052,
        output_trim: 0.94,
    },
    // 7: FrenchHorn — Deep coiled conical bore with hand-in-bell warm darkness
    BoreGeometry {
        exciter: WindsV3Exciter::LipValve,
        bore_profile: BoreProfile::FlaredBrass,
        pitch_range_hz: (65.0, 780.0),
        tonehole_cutoff_hz: 560.0,
        viscothermal_damp_hz: 2300.0,
        refl_gain: 0.930,
        exciter_bias: 0.17,
        exciter_slope: 1.05,
        beating_thresh: 0.28,
        formants: [(310.0, 2.1, 0.66), (620.0, 2.2, 0.58), (1280.0, 2.0, 0.26)],
        breath_noise_fc: 980.0,
        breath_noise_gain: 0.048,
        output_trim: 0.96,
    },
    // 8: Tuba — Massive wide conical bass brass bore, authoritative low fundamental
    BoreGeometry {
        exciter: WindsV3Exciter::LipValve,
        bore_profile: BoreProfile::FlaredBrass,
        pitch_range_hz: (36.0, 420.0),
        tonehole_cutoff_hz: 360.0,
        viscothermal_damp_hz: 1850.0,
        refl_gain: 0.952,
        exciter_bias: 0.24,
        exciter_slope: 1.42,
        beating_thresh: 0.30,
        formants: [(140.0, 1.9, 0.82), (340.0, 2.0, 0.62), (760.0, 1.9, 0.28)],
        breath_noise_fc: 680.0,
        breath_noise_gain: 0.045,
        output_trim: 1.32,
    },
    // 9: ConcertFlute — Open-open silver cylindrical bore, pure silvery shimmer + delicate edge chiff
    BoreGeometry {
        exciter: WindsV3Exciter::AirJet,
        bore_profile: BoreProfile::CylindricalOpen,
        pitch_range_hz: (240.0, 2200.0),
        tonehole_cutoff_hz: 2100.0,
        viscothermal_damp_hz: 4800.0,
        refl_gain: 0.935,
        exciter_bias: 0.50,
        exciter_slope: 1.28,
        beating_thresh: 0.50,
        formants: [(880.0, 1.6, 0.36), (2250.0, 2.1, 0.44), (4400.0, 1.8, 0.22)],
        breath_noise_fc: 3400.0,
        breath_noise_gain: 0.145,
        output_trim: 0.92,
    },
    // 10: Shakuhachi — End-blown notched bamboo bore, woody formants + dramatic breathy chiff & vortex
    BoreGeometry {
        exciter: WindsV3Exciter::AirJet,
        bore_profile: BoreProfile::CylindricalOpen,
        pitch_range_hz: (165.0, 1750.0),
        tonehole_cutoff_hz: 1450.0,
        viscothermal_damp_hz: 3400.0,
        refl_gain: 0.925,
        exciter_bias: 0.50,
        exciter_slope: 1.38,
        beating_thresh: 0.46,
        formants: [(580.0, 2.4, 0.56), (1460.0, 2.6, 0.54), (2950.0, 2.2, 0.30)],
        breath_noise_fc: 2150.0,
        breath_noise_gain: 0.250,
        output_trim: 0.94,
    },
];

// ============================================================================
// 16 Curated Factory Presets (Zero Third-Party Trademarks)
// ============================================================================

/// Complete factory preset for `SympWindsV3Engine`.
#[derive(Debug, Clone, Copy)]
pub struct WindsV3Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub model: WindsV3Model,
    pub breath_pressure: f32,
    pub embouchure_bite: f32,
    pub subtone_air: f32,
    pub tonguing_attack: f32,
    pub growl: f32,
    pub flutter_tongue: f32,
    pub vibrato_depth: f32,
    pub vibrato_rate_hz: f32,
    pub register_vent: f32,
    pub bore_flare: f32,
    pub tonehole_cutoff: f32,
    pub shockwave_brass: f32,
    pub mute_mode: WindsV3Mute,
    pub mute_stem: f32,
    pub glide_time: f32,
    pub stereo_radiation: f32,
    pub room_mix: f32,
    pub master: f32,
}

pub const WINDS_V3_PRESET_COUNT: usize = 16;

impl WindsV3Preset {
    pub const ALL: [WindsV3Preset; WINDS_V3_PRESET_COUNT] = [
        // 0: Tenor Sax Jazz Solo
        WindsV3Preset {
            name: "Tenor Sax Jazz Solo",
            category: "Saxophones",
            model: WindsV3Model::TenorSax,
            breath_pressure: 0.80,
            embouchure_bite: 0.54,
            subtone_air: 0.30,
            tonguing_attack: 0.52,
            growl: 0.14,
            flutter_tongue: 0.0,
            vibrato_depth: 0.28,
            vibrato_rate_hz: 5.1,
            register_vent: 0.0,
            bore_flare: 0.5235,
            tonehole_cutoff: 0.5511,
            shockwave_brass: 0.45,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.24,
            stereo_radiation: 0.48,
            room_mix: 0.20,
            master: 0.82,
        },
        // 1: Tenor Sax Subtone Ballad
        WindsV3Preset {
            name: "Tenor Sax Subtone Ballad",
            category: "Saxophones",
            model: WindsV3Model::TenorSax,
            breath_pressure: 0.64,
            embouchure_bite: 0.34,
            subtone_air: 0.62,
            tonguing_attack: 0.28,
            growl: 0.08,
            flutter_tongue: 0.0,
            vibrato_depth: 0.30,
            vibrato_rate_hz: 4.6,
            register_vent: 0.0,
            bore_flare: 0.42,
            tonehole_cutoff: 0.40,
            shockwave_brass: 0.24,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.34,
            stereo_radiation: 0.52,
            room_mix: 0.26,
            master: 0.84,
        },
        // 2: Alto Sax Funk Lead
        WindsV3Preset {
            name: "Alto Sax Funk Lead",
            category: "Saxophones",
            model: WindsV3Model::AltoSax,
            breath_pressure: 0.86,
            embouchure_bite: 0.68,
            subtone_air: 0.22,
            tonguing_attack: 0.72,
            growl: 0.26,
            flutter_tongue: 0.0,
            vibrato_depth: 0.22,
            vibrato_rate_hz: 5.6,
            register_vent: 0.0,
            bore_flare: 0.68,
            tonehole_cutoff: 0.66,
            shockwave_brass: 0.62,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.16,
            stereo_radiation: 0.44,
            room_mix: 0.16,
            master: 0.80,
        },
        // 3: Soprano Sax Lyric
        WindsV3Preset {
            name: "Soprano Sax Lyric",
            category: "Saxophones",
            model: WindsV3Model::SopranoSax,
            breath_pressure: 0.76,
            embouchure_bite: 0.58,
            subtone_air: 0.24,
            tonguing_attack: 0.46,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.32,
            vibrato_rate_hz: 5.4,
            register_vent: 0.0,
            bore_flare: 0.58,
            tonehole_cutoff: 0.60,
            shockwave_brass: 0.38,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.22,
            stereo_radiation: 0.46,
            room_mix: 0.24,
            master: 0.80,
        },
        // 4: Bb Clarinet Classical
        WindsV3Preset {
            name: "Bb Clarinet Classical",
            category: "Woodwinds",
            model: WindsV3Model::Clarinet,
            breath_pressure: 0.78,
            embouchure_bite: 0.52,
            subtone_air: 0.18,
            tonguing_attack: 0.48,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.12,
            vibrato_rate_hz: 5.0,
            register_vent: 0.0,
            bore_flare: 0.44,
            tonehole_cutoff: 0.52,
            shockwave_brass: 0.25,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.14,
            stereo_radiation: 0.46,
            room_mix: 0.24,
            master: 0.82,
        },
        // 5: Bb Clarinet Jazz Warm
        WindsV3Preset {
            name: "Bb Clarinet Jazz Warm",
            category: "Woodwinds",
            model: WindsV3Model::Clarinet,
            breath_pressure: 0.72,
            embouchure_bite: 0.42,
            subtone_air: 0.44,
            tonguing_attack: 0.40,
            growl: 0.06,
            flutter_tongue: 0.0,
            vibrato_depth: 0.30,
            vibrato_rate_hz: 5.2,
            register_vent: 0.0,
            bore_flare: 0.48,
            tonehole_cutoff: 0.46,
            shockwave_brass: 0.30,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.32,
            stereo_radiation: 0.50,
            room_mix: 0.22,
            master: 0.82,
        },
        // 6: Concert Oboe Pastoral
        WindsV3Preset {
            name: "Concert Oboe Pastoral",
            category: "Woodwinds",
            model: WindsV3Model::Oboe,
            breath_pressure: 0.78,
            embouchure_bite: 0.66,
            subtone_air: 0.14,
            tonguing_attack: 0.54,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.26,
            vibrato_rate_hz: 5.5,
            register_vent: 0.0,
            bore_flare: 0.54,
            tonehole_cutoff: 0.64,
            shockwave_brass: 0.42,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.16,
            stereo_radiation: 0.42,
            room_mix: 0.24,
            master: 0.80,
        },
        // 7: Concert Bb Trumpet
        WindsV3Preset {
            name: "Concert Bb Trumpet",
            category: "Brass",
            model: WindsV3Model::Trumpet,
            breath_pressure: 0.84,
            embouchure_bite: 0.56,
            subtone_air: 0.20,
            tonguing_attack: 0.62,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.18,
            vibrato_rate_hz: 5.3,
            register_vent: 0.0,
            bore_flare: 0.52,
            tonehole_cutoff: 0.48,
            shockwave_brass: 0.72,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.12,
            stereo_radiation: 0.38,
            room_mix: 0.22,
            master: 0.82,
        },
        // 8: Muted Jazz Trumpet (Harmon stem-out)
        WindsV3Preset {
            name: "Muted Jazz Trumpet",
            category: "Brass",
            model: WindsV3Model::Trumpet,
            breath_pressure: 0.76,
            embouchure_bite: 0.52,
            subtone_air: 0.32,
            tonguing_attack: 0.46,
            growl: 0.04,
            flutter_tongue: 0.0,
            vibrato_depth: 0.22,
            vibrato_rate_hz: 4.9,
            register_vent: 0.0,
            bore_flare: 0.54,
            tonehole_cutoff: 0.62,
            shockwave_brass: 0.58,
            mute_mode: WindsV3Mute::Harmon,
            mute_stem: 0.54,
            glide_time: 0.22,
            stereo_radiation: 0.34,
            room_mix: 0.26,
            master: 0.84,
        },
        // 9: Cup Mute Trumpet
        WindsV3Preset {
            name: "Cup Mute Trumpet",
            category: "Brass",
            model: WindsV3Model::Trumpet,
            breath_pressure: 0.70,
            embouchure_bite: 0.44,
            subtone_air: 0.28,
            tonguing_attack: 0.36,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.26,
            vibrato_rate_hz: 4.8,
            register_vent: 0.0,
            bore_flare: 0.42,
            tonehole_cutoff: 0.44,
            shockwave_brass: 0.38,
            mute_mode: WindsV3Mute::Cup,
            mute_stem: 0.48,
            glide_time: 0.20,
            stereo_radiation: 0.40,
            room_mix: 0.24,
            master: 0.84,
        },
        // 10: Tenor Trombone Heroic
        WindsV3Preset {
            name: "Tenor Trombone Heroic",
            category: "Brass",
            model: WindsV3Model::Trombone,
            breath_pressure: 0.84,
            embouchure_bite: 0.52,
            subtone_air: 0.20,
            tonguing_attack: 0.56,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.16,
            vibrato_rate_hz: 4.8,
            register_vent: 0.0,
            bore_flare: 0.60,
            tonehole_cutoff: 0.54,
            shockwave_brass: 0.74,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.42,
            stereo_radiation: 0.42,
            room_mix: 0.24,
            master: 0.82,
        },
        // 11: Straight Mute Trombone
        WindsV3Preset {
            name: "Straight Mute Trombone",
            category: "Brass",
            model: WindsV3Model::Trombone,
            breath_pressure: 0.80,
            embouchure_bite: 0.58,
            subtone_air: 0.22,
            tonguing_attack: 0.60,
            growl: 0.08,
            flutter_tongue: 0.0,
            vibrato_depth: 0.20,
            vibrato_rate_hz: 5.0,
            register_vent: 0.0,
            bore_flare: 0.58,
            tonehole_cutoff: 0.60,
            shockwave_brass: 0.68,
            mute_mode: WindsV3Mute::Straight,
            mute_stem: 0.55,
            glide_time: 0.36,
            stereo_radiation: 0.38,
            room_mix: 0.22,
            master: 0.84,
        },
        // 12: French Horn Orchestral
        WindsV3Preset {
            name: "French Horn Orchestral",
            category: "Brass",
            model: WindsV3Model::FrenchHorn,
            breath_pressure: 0.78,
            embouchure_bite: 0.46,
            subtone_air: 0.18,
            tonguing_attack: 0.42,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.14,
            vibrato_rate_hz: 4.7,
            register_vent: 0.0,
            bore_flare: 0.48,
            tonehole_cutoff: 0.44,
            shockwave_brass: 0.56,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.24,
            stereo_radiation: 0.58,
            room_mix: 0.30,
            master: 0.84,
        },
        // 13: Orchestral Tuba
        WindsV3Preset {
            name: "Orchestral Tuba",
            category: "Brass",
            model: WindsV3Model::Tuba,
            breath_pressure: 0.82,
            embouchure_bite: 0.44,
            subtone_air: 0.16,
            tonguing_attack: 0.44,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.10,
            vibrato_rate_hz: 4.2,
            register_vent: 0.0,
            bore_flare: 0.52,
            tonehole_cutoff: 0.42,
            shockwave_brass: 0.52,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.20,
            stereo_radiation: 0.52,
            room_mix: 0.26,
            master: 0.86,
        },
        // 14: Concert Flute Silver
        WindsV3Preset {
            name: "Concert Flute Silver",
            category: "Flutes",
            model: WindsV3Model::ConcertFlute,
            breath_pressure: 0.76,
            embouchure_bite: 0.50,
            subtone_air: 0.34,
            tonguing_attack: 0.48,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.28,
            vibrato_rate_hz: 5.4,
            register_vent: 0.0,
            bore_flare: 0.54,
            tonehole_cutoff: 0.56,
            shockwave_brass: 0.24,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.16,
            stereo_radiation: 0.54,
            room_mix: 0.26,
            master: 0.84,
        },
        // 15: Bamboo Shakuhachi
        WindsV3Preset {
            name: "Bamboo Shakuhachi",
            category: "Flutes",
            model: WindsV3Model::Shakuhachi,
            breath_pressure: 0.78,
            embouchure_bite: 0.48,
            subtone_air: 0.62,
            tonguing_attack: 0.58,
            growl: 0.0,
            flutter_tongue: 0.0,
            vibrato_depth: 0.34,
            vibrato_rate_hz: 4.5,
            register_vent: 0.0,
            bore_flare: 0.48,
            tonehole_cutoff: 0.50,
            shockwave_brass: 0.32,
            mute_mode: WindsV3Mute::Open,
            mute_stem: 0.50,
            glide_time: 0.38,
            stereo_radiation: 0.58,
            room_mix: 0.30,
            master: 0.86,
        },
    ];
}

// ============================================================================
// Parameter Specifications (19 Wired VST/CLAP Controls)
// ============================================================================

pub const WINDS_V3_PARAM_COUNT: usize = 19;

pub const WINDS_V3_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Model", "Instrument", 0.0, 10.0, 0.0, "", true),
    ParamSpec::new(1, "Breath Pressure", "Player", 0.0, 1.0, 0.80, "", false),
    ParamSpec::new(2, "Embouchure Bite", "Exciter", 0.0, 1.0, 0.54, "", false),
    ParamSpec::new(3, "Subtone / Air", "Exciter", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(4, "Tonguing Attack", "Player", 0.0, 1.0, 0.52, "", false),
    ParamSpec::new(5, "Growl", "Player", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(6, "Flutter Tongue", "Player", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(7, "Vibrato Depth", "Player", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(8, "Vibrato Rate", "Player", 2.0, 9.0, 5.1, "Hz", false),
    ParamSpec::new(9, "Register Vent", "Bore", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(10, "Bore Flare", "Bore", 0.0, 1.0, 0.56, "", false),
    ParamSpec::new(11, "Tonehole Cutoff", "Bore", 0.0, 1.0, 0.54, "", false),
    ParamSpec::new(12, "Shockwave Brass", "Bore", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(13, "Mute Mode", "Bore", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(14, "Mute Stem", "Bore", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(15, "Glide Time", "Player", 0.0, 1.0, 0.24, "", false),
    ParamSpec::new(16, "Stereo Radiation", "Space", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(17, "Room Mix", "Space", 0.0, 1.0, 0.20, "", false),
    ParamSpec::new(18, "Master Gain", "Output", 0.0, 1.0, 0.82, "", false),
];

// ============================================================================
// Fractional-Delay Waveguide Primitives (Zero Heap Allocation)
// ============================================================================

/// 1st-order Thiran allpass fractional-delay line (power-of-two ring buffer).
/// Unity magnitude response across all frequencies, unconditionally stable for `frac in [0.5, 1.5]`.
#[derive(Clone)]
struct BoreDelayLine {
    buf: [f32; MAX_BORE_DELAY],
    write_idx: usize,
    ap_x1: f32,
    ap_y1: f32,
}

impl BoreDelayLine {
    fn new() -> Self {
        Self {
            buf: [0.0; MAX_BORE_DELAY],
            write_idx: 0,
            ap_x1: 0.0,
            ap_y1: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = x;
        self.write_idx = (self.write_idx + 1) & BORE_MASK;
    }

    #[inline]
    fn read_thiran(&mut self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.5, (MAX_BORE_DELAY - 8) as f32);
        let n_int = (d - 0.5).floor().max(1.0) as usize;
        let frac = d - n_int as f32;
        let eta = ((1.0 - frac) / (1.0 + frac)).clamp(-0.5, 0.5);

        let r_idx = self.write_idx.wrapping_sub(n_int) & BORE_MASK;
        let raw = self.buf[r_idx];
        let y = eta * (raw - self.ap_y1) + self.ap_x1;
        self.ap_x1 = raw;
        self.ap_y1 = y;
        y
    }

    /// Linear interpolation tap (used for register-vent side tap without disturbing main Thiran state).
    #[inline]
    fn tap_linear(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.0, (MAX_BORE_DELAY - 8) as f32);
        let fl = d.floor();
        let i0 = self.write_idx.wrapping_sub(fl as usize) & BORE_MASK;
        let i1 = self.write_idx.wrapping_sub(fl as usize + 1) & BORE_MASK;
        let frac = d - fl;
        self.buf[i0] + frac * (self.buf[i1] - self.buf[i0])
    }
}

/// Dedicated fractional-delay line for the flute/shakuhachi air-jet travel path.
#[derive(Clone)]
struct JetDelayLine {
    buf: [f32; MAX_JET_DELAY],
    write_idx: usize,
    ap_x1: f32,
    ap_y1: f32,
}

impl JetDelayLine {
    fn new() -> Self {
        Self {
            buf: [0.0; MAX_JET_DELAY],
            write_idx: 0,
            ap_x1: 0.0,
            ap_y1: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = x;
        self.write_idx = (self.write_idx + 1) & JET_MASK;
    }

    #[inline]
    fn read_thiran(&mut self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.5, (MAX_JET_DELAY - 8) as f32);
        let n_int = (d - 0.5).floor().max(1.0) as usize;
        let frac = d - n_int as f32;
        let eta = ((1.0 - frac) / (1.0 + frac)).clamp(-0.5, 0.5);

        let r_idx = self.write_idx.wrapping_sub(n_int) & JET_MASK;
        let raw = self.buf[r_idx];
        let y = eta * (raw - self.ap_y1) + self.ap_x1;
        self.ap_x1 = raw;
        self.ap_y1 = y;
        y
    }
}

/// Short amplitude-modulated delay line for Burgers/Blackstock nonlinear brass shockwave steepening.
#[derive(Clone)]
struct ShockwaveSteepener {
    buf: [f32; SHOCK_DELAY_LEN],
    idx: usize,
    prev_p: f32,
    dc_lp: f32,
    sat: Adaa1Tanh,
}

impl ShockwaveSteepener {
    fn new() -> Self {
        Self {
            buf: [0.0; SHOCK_DELAY_LEN],
            idx: 0,
            prev_p: 0.0,
            dc_lp: 0.0,
            sat: Adaa1Tanh::new(),
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.prev_p = 0.0;
        self.dc_lp = 0.0;
        self.sat.clear();
    }

    /// Steepens high-pressure brass wavefronts when `shock_amt > 0`:
    /// 1. Pressure crests propagate slightly faster than rarefaction troughs (delay modulation).
    /// 2. Burgers-style convective derivative `p * dp/dt` feeds ADAA1 `tanh` harmonic bloom.
    #[inline]
    fn process(&mut self, p: f32, shock_amt: f32) -> f32 {
        self.buf[self.idx] = p;
        let base_delay = 16.0_f32;
        let mod_delay = (base_delay - 7.5 * shock_amt * p.clamp(-1.2, 1.2)).clamp(2.0, 30.0);
        let fl = mod_delay.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & SHOCK_MASK;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & SHOCK_MASK;
        let frac = mod_delay - fl;
        let warped = self.buf[i0] + frac * (self.buf[i1] - self.buf[i0]);
        self.idx = (self.idx + 1) & SHOCK_MASK;

        let dp = (warped - self.prev_p).clamp(-2.0, 2.0);
        self.prev_p = warped;

        if shock_amt <= 1e-4 {
            return p;
        }
        let drive = 1.0 + 4.8 * shock_amt;
        let convective = warped + 1.10 * shock_amt * warped * dp;
        // Scale to normalized wave amplitude so Burgers/tanh steepening generates
        // rich 2f0..10f0 brass harmonics across low/mid registers (C4, G4) as well as C5..G5.
        let shaped_in = convective * 3.0 + 1.15 * shock_amt * (convective * convective * 3.5);
        let raw_steep = self.sat.process((shaped_in + 0.16 * shock_amt) * drive)
            / (2.4 * (1.0 + 0.55 * shock_amt));
        // Remove DC rectification offset produced by asymmetric squared term cleanly
        self.dc_lp = 0.996 * self.dc_lp + 0.004 * raw_steep;
        let steep = raw_steep - self.dc_lp;
        p * (1.0 - 0.76 * shock_amt) + steep * (0.76 * shock_amt + 0.42 * shock_amt * shock_amt)
    }
}

// ============================================================================
// 2-DOF Coupled Mass-Spring Brass Lip Valve
// ============================================================================

/// 2-DOF coupled transverse + swinging brass lip mass-spring-damper oscillator.
/// Sub-stepped 2x per audio sample for rock-solid numerical stability up to high registers.
#[derive(Clone, Copy)]
struct LipValve2Dof {
    y1: f32, // Transverse opening displacement
    v1: f32, // Transverse velocity
    y2: f32, // Longitudinal/swinging lip mode
    v2: f32, // Swinging velocity
}

impl LipValve2Dof {
    const fn new() -> Self {
        Self {
            y1: 0.0,
            v1: 0.0,
            y2: 0.0,
            v2: 0.0,
        }
    }

    fn clear(&mut self) {
        self.y1 = 0.0;
        self.v1 = 0.0;
        self.y2 = 0.0;
        self.v2 = 0.0;
    }

    /// Advance 2-DOF lip valve by one audio sample (2 internal symplectic sub-steps).
    /// Returns regularized Bernoulli volume flow `u_lip`.
    #[inline]
    fn step(
        &mut self,
        p_mouth: f32,
        p_bore: f32,
        freq_hz: f32,
        embouchure_bite: f32,
        rest_aperture: f32,
        collision_thresh: f32,
        fs: f32,
    ) -> f32 {
        let dt = 0.5 / fs.max(8000.0);
        // Clamp lip resonant frequency safely below Nyquist/3 for explicit Euler stability.
        // Slightly below f0 so coupled outward-striking lip+bore phase locks accurately on f0.
        let f_lip = (freq_hz * (0.945 + 0.025 * embouchure_bite)).clamp(30.0, fs * 0.14);
        let w1 = TAU * f_lip;
        let w2 = (w1 * 1.38).min(TAU * fs * 0.18);
        let zeta1 = (0.14 - 0.05 * embouchure_bite).clamp(0.06, 0.22);
        let zeta2 = 0.24_f32;

        let dp = (p_mouth - p_bore).clamp(-2.5, 2.5);
        let p_sum = (p_mouth + p_bore).clamp(-2.5, 2.5);

        let k_p1 = w1 * w1 * 0.42;
        let k_p2 = w2 * w2 * 0.18;
        let k_couple = w1 * w1 * 0.12;
        let k_coll = w1 * w1 * 2.2;

        for _ in 0..2 {
            let closure = (-self.y1 - collision_thresh).max(0.0);
            let a1 = -w1 * w1 * self.y1 - 2.0 * zeta1 * w1 * self.v1 + k_p1 * dp
                + k_couple * self.y2
                + k_coll * closure;
            let a2 = -w2 * w2 * self.y2 - 2.0 * zeta2 * w2 * self.v2 + k_p2 * p_sum
                - k_couple * self.y1;

            self.v1 = (self.v1 + a1 * dt).clamp(-4000.0, 4000.0);
            self.y1 = (self.y1 + self.v1 * dt).clamp(-1.5, 1.5);
            self.v2 = (self.v2 + a2 * dt).clamp(-4000.0, 4000.0);
            self.y2 = (self.y2 + self.v2 * dt).clamp(-1.5, 1.5);
        }

        let aperture = (rest_aperture + self.y1 + 0.28 * self.y2).clamp(0.0, 1.4);
        // Smooth regularized Bernoulli flow: sgn(dp) * sqrt(|dp|)
        let bernoulli = dp / (dp.abs() + 0.08).sqrt();
        aperture * bernoulli
    }
}

// ============================================================================
// Tone-Hole Cutoff Lattice & Acoustic Body/Bell Formant Resonator
// ============================================================================

/// Open tone-hole radiation lattice + 3-band parallel acoustic formant resonator.
#[derive(Clone)]
struct ToneHoleRadiationLattice {
    refl_lp: f32,
    rad_hp_lp: f32,
    formant_svf: [CytomicSvf; 3],
}

impl ToneHoleRadiationLattice {
    fn new() -> Self {
        Self {
            refl_lp: 0.0,
            rad_hp_lp: 0.0,
            formant_svf: [CytomicSvf::new(); 3],
        }
    }

    fn clear(&mut self) {
        self.refl_lp = 0.0;
        self.rad_hp_lp = 0.0;
        for f in &mut self.formant_svf {
            f.clear();
        }
    }

    /// Process bore pressure `p_bore` into directional bell & open tone-hole radiation outputs.
    /// Returns `(p_bell_direct, p_tonehole_radiate)`.
    #[inline]
    fn process_radiation(
        &mut self,
        p_bore: f32,
        geom: &BoreGeometry,
        bore_flare: f32,
        tonehole_ctrl: f32,
        tonehole_scale: f32,
        formant_mix: f32,
        fs: f32,
    ) -> (f32, f32) {
        // Benade open tone-hole radiation high-pass lattice
        let cut_fc = (geom.tonehole_cutoff_hz * tonehole_scale * (0.60 + 0.85 * tonehole_ctrl))
            .clamp(140.0, fs * 0.40);
        let pole_rad = lp_pole(cut_fc, fs);
        self.rad_hp_lp = (1.0 - pole_rad) * p_bore + pole_rad * self.rad_hp_lp;
        let hp_rad = p_bore - self.rad_hp_lp;

        // Three parallel acoustic body / bell / tone-hole vocal formants
        let formant_shift = 0.88 + 0.24 * bore_flare;
        let mut f_sum = 0.0_f32;
        for i in 0..3 {
            let (fc, q, g) = geom.formants[i];
            f_sum += self.formant_svf[i].process(
                p_bore * 0.55 + hp_rad * 0.45,
                fc * formant_shift,
                q,
                SvfMode::Bp12,
                fs,
            ) * g;
        }
        let f_scaled = f_sum * formant_mix;

        // Bell direct radiation favors higher-frequency directivity + formants
        let (bell_direct, hole_radiate) = if geom.bore_profile == BoreProfile::FlaredBrass {
            (
                hp_rad * 0.64 + self.rad_hp_lp * 0.22 + f_scaled * 0.74,
                self.rad_hp_lp * 0.28 + hp_rad * 0.42 + f_scaled * 0.54,
            )
        } else {
            (
                hp_rad * 0.48 + self.rad_hp_lp * 0.42 + f_scaled * 0.56,
                self.rad_hp_lp * 0.52 + hp_rad * 0.24 + f_scaled * 0.44,
            )
        };
        (bell_direct, hole_radiate)
    }

    /// Dedicated bore-loop viscothermal reflection low-pass (never shared with output radiation).
    #[inline]
    fn process_loop_refl(
        &mut self,
        delayed: f32,
        geom: &BoreGeometry,
        bore_flare: f32,
        breath_dyn: f32,
        damp_scale: f32,
        fs: f32,
    ) -> (f32, f32) {
        let damp_fc = (geom.viscothermal_damp_hz
            * damp_scale
            * (0.62 + 0.85 * bore_flare)
            * (0.58 + 0.78 * breath_dyn))
            .clamp(320.0, fs * 0.42);
        let pole_refl = lp_pole(damp_fc, fs);
        self.refl_lp = (1.0 - pole_refl) * delayed + pole_refl * self.refl_lp;
        (self.refl_lp, pole_refl)
    }
}

// ============================================================================
// Multi-Mode Brass Mute Formant Filter Stage
// ============================================================================

#[derive(Clone)]
struct BrassMuteFilter {
    hp: CytomicSvf,
    lp: CytomicSvf,
    formant_a: CytomicSvf,
    formant_b: CytomicSvf,
    bite_sat: Adaa1Tanh,
}

impl BrassMuteFilter {
    fn new() -> Self {
        Self {
            hp: CytomicSvf::new(),
            lp: CytomicSvf::new(),
            formant_a: CytomicSvf::new(),
            formant_b: CytomicSvf::new(),
            bite_sat: Adaa1Tanh::new(),
        }
    }

    fn clear(&mut self) {
        self.hp.clear();
        self.lp.clear();
        self.formant_a.clear();
        self.formant_b.clear();
        self.bite_sat.clear();
    }

    #[inline]
    fn process(
        &mut self,
        x: f32,
        mode: WindsV3Mute,
        stem: f32,
        model: WindsV3Model,
        fs: f32,
    ) -> f32 {
        let c = stem.clamp(0.0, 1.0);
        let is_low_brass = matches!(
            model,
            WindsV3Model::Trombone | WindsV3Model::FrenchHorn | WindsV3Model::Tuba
        );
        match mode {
            WindsV3Mute::Open => x,
            WindsV3Mute::Straight => {
                let (hp_fc, p1_fc, p2_fc, lp_fc) = if is_low_brass {
                    (185.0 + 85.0 * c, 1300.0 + 520.0 * c, 2300.0 + 480.0 * c, 6200.0 + 2000.0 * c)
                } else {
                    (310.0 + 130.0 * c, 2100.0 + 750.0 * c, 3300.0 + 650.0 * c, 7800.0 + 2200.0 * c)
                };
                let thin = self.hp.process(x, hp_fc, 0.72, SvfMode::Hp12, fs);
                let p1 = self.formant_a.process(thin, p1_fc, 3.2, SvfMode::Bp12, fs);
                let p2 = self.formant_b.process(thin, p2_fc, 2.8, SvfMode::Bp12, fs);
                let metal = self.bite_sat.process((thin * 0.56 + p1 * 1.15 + p2 * 0.85) * 1.25);
                self.lp.process(metal, lp_fc, 0.75, SvfMode::Lp12, fs) * 0.90
            }
            WindsV3Mute::Cup => {
                let (hp_fc, body_fc, lp_fc) = if is_low_brass {
                    (115.0 + 45.0 * c, 520.0 + 240.0 * c, 960.0 + 820.0 * c)
                } else {
                    (190.0 + 60.0 * c, 760.0 + 360.0 * c, 1280.0 + 1020.0 * c)
                };
                let clean = self.hp.process(x, hp_fc, 0.70, SvfMode::Hp12, fs);
                let dark = self.lp.process(clean, lp_fc, 0.82, SvfMode::Lp24, fs);
                let warmth = self.formant_a.process(dark, body_fc, 1.8, SvfMode::Bp12, fs);
                (dark * 0.78 + warmth * 0.58) * 0.96
            }
            WindsV3Mute::Harmon => {
                let (hp_fc, nasal_fc, bite_fc, lp_fc) = if is_low_brass {
                    (250.0 + 100.0 * c, 840.0 + 1120.0 * c, 1850.0 + 920.0 * c, 4600.0 + 2600.0 * c)
                } else {
                    (380.0 + 140.0 * c, 1300.0 + 1200.0 * c, 2850.0 + 1050.0 * c, 5800.0 + 2800.0 * c)
                };
                let thin = self.hp.process(x, hp_fc, 0.84, SvfMode::Hp12, fs);
                let nasal = self.formant_a.process(thin, nasal_fc, 4.2, SvfMode::Bp12, fs);
                let zing = self.formant_b.process(thin, bite_fc, 3.2, SvfMode::Bp12, fs);
                let driven = self.bite_sat.process((thin * 0.25 + nasal * 1.60 + zing * 0.90) * 1.42);
                self.lp.process(driven, lp_fc, 0.78, SvfMode::Lp12, fs) * 0.88
            }
        }
    }
}

// ============================================================================
// SympWindsV3Engine
// ============================================================================

/// Expressive Physical-Modeling Woodwinds, Conical-Bore Saxophones & Brass V3 Engine.
#[derive(Clone)]
pub struct SympWindsV3Engine {
    sample_rate: f32,
    model: WindsV3Model,
    mute_mode: WindsV3Mute,
    rng: DetRng,

    // Physical bore & exciter state
    bore_delay: BoreDelayLine,
    jet_delay: JetDelayLine,
    lip_valve: LipValve2Dof,
    shockwave: ShockwaveSteepener,
    tonehole: ToneHoleRadiationLattice,
    mute_filter: BrassMuteFilter,
    loop_dc: SrDcBlocker,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
    loop_sat: Adaa1Tanh,
    jet_sat: Adaa1Tanh,
    conical_hp_lp: f32,
    last_bore_p: f32,
    last_refl_pole: f32,

    // Breath chiff & pitch-synchronous residual shaping + dual L/R body IR
    residual_shaper: PitchSyncResidualShaper,
    body_ir_l: BodyIrConvolver,
    body_ir_r: BodyIrConvolver,
    calibration: WindsV3Calibration,
    key_click_lp: f32,
    osc_phase: f32,
    fund_lp: f32,
    attack_age_s: f32,
    legato_attack: bool,

    // Directional stereo decorrelation micro-delay & FDN room space
    decorr_buf: [f32; STEREO_DECORR_LEN],
    decorr_idx: usize,
    space: FdnSpace,

    // Raw parameter storage (native ranges matching WINDS_V3_PARAM_SPECS)
    p_breath_pressure: f32,
    p_embouchure_bite: f32,
    p_subtone_air: f32,
    p_tonguing_attack: f32,
    p_growl: f32,
    p_flutter_tongue: f32,
    p_vibrato_depth: f32,
    p_vibrato_rate_hz: f32,
    p_register_vent: f32,
    p_bore_flare: f32,
    p_tonehole_cutoff: f32,
    p_shockwave_brass: f32,
    p_mute_stem: f32,
    p_glide_time: f32,
    p_stereo_radiation: f32,
    p_room_mix: f32,
    p_master: f32,

    // Per-sample smoothers (zero zipper noise)
    s_breath: Smoother,
    s_embouchure: Smoother,
    s_subtone: Smoother,
    s_growl: Smoother,
    s_flutter: Smoother,
    s_vib_depth: Smoother,
    s_vib_rate: Smoother,
    s_register_vent: Smoother,
    s_bore_flare: Smoother,
    s_tonehole: Smoother,
    s_shockwave: Smoother,
    s_mute_stem: Smoother,
    s_stereo_rad: Smoother,
    s_room_mix: Smoother,
    s_master: Smoother,

    // Continuous player performance state
    active_note: Option<u8>,
    target_midi: f32,
    pitch_sm: Smoother,
    pitch_bend_semi: f32,
    note_velocity: f32,
    breath_gate: Smoother,
    tongue_env: f32,
    scoop_env: f32,
    legato_dip_env: f32,
    key_click_env: f32,
    vibrato_phase: f32,
    vibrato_onset: f32,
    growl_phase: f32,
    flutter_phase: f32,
    human_drift_lp: f32,
}

impl SympWindsV3Engine {
    pub fn new(sample_rate: f32) -> Self {
        let fs = sample_rate.max(8000.0);
        let p = WindsV3Preset::ALL[0];
        let mut eng = Self {
            sample_rate: fs,
            model: p.model,
            mute_mode: p.mute_mode,
            rng: DetRng::new(0x5359_4D50_5749_4E33),
            bore_delay: BoreDelayLine::new(),
            jet_delay: JetDelayLine::new(),
            lip_valve: LipValve2Dof::new(),
            shockwave: ShockwaveSteepener::new(),
            tonehole: ToneHoleRadiationLattice::new(),
            mute_filter: BrassMuteFilter::new(),
            loop_dc: SrDcBlocker::new(fs, 14.0),
            out_dc_l: SrDcBlocker::new(fs, 16.0),
            out_dc_r: SrDcBlocker::new(fs, 16.0),
            loop_sat: Adaa1Tanh::new(),
            jet_sat: Adaa1Tanh::new(),
            conical_hp_lp: 0.0,
            last_bore_p: 0.0,
            last_refl_pole: lp_pole(3200.0, fs),
            residual_shaper: PitchSyncResidualShaper::new(fs),
            body_ir_l: BodyIrConvolver::with_ir_48k(winds_body_ir_48k(p.model.as_index()), fs),
            body_ir_r: BodyIrConvolver::with_ir_48k(winds_body_ir_48k(p.model.as_index()), fs),
            calibration: WindsV3Calibration::for_model(p.model),
            key_click_lp: 0.0,
            osc_phase: 0.0,
            fund_lp: 0.0,
            attack_age_s: WINDS_ATTACK_WINDOW_S,
            legato_attack: false,
            decorr_buf: [0.0; STEREO_DECORR_LEN],
            decorr_idx: 0,
            space: FdnSpace::new(fs),
            p_breath_pressure: p.breath_pressure,
            p_embouchure_bite: p.embouchure_bite,
            p_subtone_air: p.subtone_air,
            p_tonguing_attack: p.tonguing_attack,
            p_growl: p.growl,
            p_flutter_tongue: p.flutter_tongue,
            p_vibrato_depth: p.vibrato_depth,
            p_vibrato_rate_hz: p.vibrato_rate_hz,
            p_register_vent: p.register_vent,
            p_bore_flare: p.bore_flare,
            p_tonehole_cutoff: p.tonehole_cutoff,
            p_shockwave_brass: p.shockwave_brass,
            p_mute_stem: p.mute_stem,
            p_glide_time: p.glide_time,
            p_stereo_radiation: p.stereo_radiation,
            p_room_mix: p.room_mix,
            p_master: p.master,
            s_breath: Smoother::new(p.breath_pressure, 5.0, fs),
            s_embouchure: Smoother::new(p.embouchure_bite, 8.0, fs),
            s_subtone: Smoother::new(p.subtone_air, 10.0, fs),
            s_growl: Smoother::new(p.growl, 10.0, fs),
            s_flutter: Smoother::new(p.flutter_tongue, 10.0, fs),
            s_vib_depth: Smoother::new(p.vibrato_depth, 8.0, fs),
            s_vib_rate: Smoother::new(p.vibrato_rate_hz, 15.0, fs),
            s_register_vent: Smoother::new(p.register_vent, 12.0, fs),
            s_bore_flare: Smoother::new(p.bore_flare, 12.0, fs),
            s_tonehole: Smoother::new(p.tonehole_cutoff, 12.0, fs),
            s_shockwave: Smoother::new(p.shockwave_brass, 10.0, fs),
            s_mute_stem: Smoother::new(p.mute_stem, 12.0, fs),
            s_stereo_rad: Smoother::new(p.stereo_radiation, 15.0, fs),
            s_room_mix: Smoother::new(p.room_mix, 15.0, fs),
            s_master: Smoother::new(p.master, 5.0, fs),
            active_note: None,
            target_midi: 69.0,
            pitch_sm: Smoother::new(69.0, 20.0, fs),
            pitch_bend_semi: 0.0,
            note_velocity: 0.85,
            breath_gate: Smoother::new(0.0, 22.0, fs),
            tongue_env: 0.0,
            scoop_env: 0.0,
            legato_dip_env: 0.0,
            key_click_env: 0.0,
            vibrato_phase: 0.0,
            vibrato_onset: 0.0,
            growl_phase: 0.0,
            flutter_phase: 0.0,
            human_drift_lp: 0.0,
        };
        eng.apply_preset_immediate(p);
        eng
    }

    pub fn from_preset(sample_rate: f32, preset_index: usize) -> Self {
        let mut eng = Self::new(sample_rate);
        let idx = preset_index.min(WINDS_V3_PRESET_COUNT - 1);
        eng.apply_preset_immediate(WindsV3Preset::ALL[idx]);
        eng
    }

    #[inline]
    pub fn model(&self) -> WindsV3Model {
        self.model
    }

    #[inline]
    pub fn calibration(&self) -> &WindsV3Calibration {
        &self.calibration
    }

    #[inline]
    pub fn set_calibration(&mut self, cal: WindsV3Calibration) {
        self.calibration = cal;
    }

    fn clear_acoustic_state(&mut self) {
        self.bore_delay.clear();
        self.jet_delay.clear();
        self.lip_valve.clear();
        self.shockwave.clear();
        self.tonehole.clear();
        self.mute_filter.clear();
        self.loop_dc.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
        self.loop_sat.clear();
        self.jet_sat.clear();
        self.conical_hp_lp = 0.0;
        self.last_bore_p = 0.0;
        self.residual_shaper.clear();
        self.body_ir_l.clear();
        self.body_ir_r.clear();
        self.key_click_lp = 0.0;
        self.osc_phase = 0.0;
        self.fund_lp = 0.0;
        self.decorr_buf.fill(0.0);
        self.decorr_idx = 0;
    }

    fn apply_preset_immediate(&mut self, p: WindsV3Preset) {
        self.model = p.model;
        self.mute_mode = p.mute_mode;
        self.calibration = WindsV3Calibration::for_model(p.model);
        let ir = winds_body_ir_48k(p.model.as_index());
        self.body_ir_l.load_ir_48k(ir, self.sample_rate);
        self.body_ir_r.load_ir_48k(ir, self.sample_rate);
        self.body_ir_l.clear();
        self.body_ir_r.clear();
        self.residual_shaper.clear();
        self.p_breath_pressure = p.breath_pressure;
        self.p_embouchure_bite = p.embouchure_bite;
        self.p_subtone_air = p.subtone_air;
        self.p_tonguing_attack = p.tonguing_attack;
        self.p_growl = p.growl;
        self.p_flutter_tongue = p.flutter_tongue;
        self.p_vibrato_depth = p.vibrato_depth;
        self.p_vibrato_rate_hz = p.vibrato_rate_hz;
        self.p_register_vent = p.register_vent;
        self.p_bore_flare = p.bore_flare;
        self.p_tonehole_cutoff = p.tonehole_cutoff;
        self.p_shockwave_brass = p.shockwave_brass;
        self.p_mute_stem = p.mute_stem;
        self.p_glide_time = p.glide_time;
        self.p_stereo_radiation = p.stereo_radiation;
        self.p_room_mix = p.room_mix;
        self.p_master = p.master;

        self.s_breath.reset(p.breath_pressure);
        self.s_embouchure.reset(p.embouchure_bite);
        self.s_subtone.reset(p.subtone_air);
        self.s_growl.reset(p.growl);
        self.s_flutter.reset(p.flutter_tongue);
        self.s_vib_depth.reset(p.vibrato_depth);
        self.s_vib_rate.reset(p.vibrato_rate_hz);
        self.s_register_vent.reset(p.register_vent);
        self.s_bore_flare.reset(p.bore_flare);
        self.s_tonehole.reset(p.tonehole_cutoff);
        self.s_shockwave.reset(p.shockwave_brass);
        self.s_mute_stem.reset(p.mute_stem);
        self.s_stereo_rad.reset(p.stereo_radiation);
        self.s_room_mix.reset(p.room_mix);
        self.s_master.reset(p.master);
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        self.loop_dc.set_sample_rate(fs, 14.0);
        self.out_dc_l.set_sample_rate(fs, 16.0);
        self.out_dc_r.set_sample_rate(fs, 16.0);
        self.residual_shaper.set_sample_rate(fs);
        let ir = winds_body_ir_48k(self.model.as_index());
        self.body_ir_l.load_ir_48k(ir, fs);
        self.body_ir_r.load_ir_48k(ir, fs);
        self.space = FdnSpace::new(fs);

        self.s_breath.set_time_ms(5.0, fs);
        self.s_embouchure.set_time_ms(8.0, fs);
        self.s_subtone.set_time_ms(10.0, fs);
        self.s_growl.set_time_ms(10.0, fs);
        self.s_flutter.set_time_ms(10.0, fs);
        self.s_vib_depth.set_time_ms(8.0, fs);
        self.s_vib_rate.set_time_ms(15.0, fs);
        self.s_register_vent.set_time_ms(12.0, fs);
        self.s_bore_flare.set_time_ms(12.0, fs);
        self.s_tonehole.set_time_ms(12.0, fs);
        self.s_shockwave.set_time_ms(10.0, fs);
        self.s_mute_stem.set_time_ms(12.0, fs);
        self.s_stereo_rad.set_time_ms(15.0, fs);
        self.s_room_mix.set_time_ms(15.0, fs);
        self.s_master.set_time_ms(5.0, fs);
        self.breath_gate.set_time_ms(22.0, fs);
        self.pitch_sm.set_time_ms(20.0, fs);
    }

    pub fn reset(&mut self) {
        self.rng = DetRng::new(0x5359_4D50_5749_4E33);
        self.clear_acoustic_state();
        self.space.clear();
        self.active_note = None;
        self.pitch_bend_semi = 0.0;
        self.breath_gate.reset(0.0);
        self.tongue_env = 0.0;
        self.scoop_env = 0.0;
        self.legato_dip_env = 0.0;
        self.key_click_env = 0.0;
        self.vibrato_phase = 0.0;
        self.vibrato_onset = 0.0;
        self.growl_phase = 0.0;
        self.flutter_phase = 0.0;
        self.human_drift_lp = 0.0;
        self.attack_age_s = WINDS_ATTACK_WINDOW_S;
        self.legato_attack = false;
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let was_active = self.active_note.is_some();
        self.active_note = Some(note);
        self.target_midi = note as f32;
        self.note_velocity = velocity.clamp(0.05, 1.0);

        let glide_ms = match self.model {
            WindsV3Model::Trombone => 18.0 + 210.0 * self.p_glide_time,
            WindsV3Model::Shakuhachi => 16.0 + 160.0 * self.p_glide_time,
            WindsV3Model::Trumpet => 6.0 + 55.0 * self.p_glide_time,
            _ => 10.0 + 100.0 * self.p_glide_time,
        };

        if was_active {
            self.pitch_sm.set_time_ms(glide_ms, self.sample_rate);
            self.pitch_sm.set_target(self.target_midi);
            self.legato_dip_env = match self.model {
                WindsV3Model::Trombone | WindsV3Model::Shakuhachi => 0.30,
                WindsV3Model::Trumpet => 0.72,
                _ => 0.50,
            };
            self.tongue_env = 0.28 * self.p_tonguing_attack;
            self.key_click_env = 0.85;
            self.attack_age_s = 0.045;
            self.legato_attack = true;
            self.vibrato_onset *= 0.45;
        } else {
            self.pitch_sm.reset(self.target_midi);
            self.scoop_env = match self.model {
                WindsV3Model::TenorSax | WindsV3Model::AltoSax => 0.85,
                WindsV3Model::Trombone | WindsV3Model::Shakuhachi => 0.90,
                WindsV3Model::Trumpet | WindsV3Model::FrenchHorn => 0.55,
                _ => 0.35,
            };
            self.tongue_env = (0.40 + 0.60 * self.note_velocity) * self.p_tonguing_attack;
            self.legato_dip_env = 0.0;
            self.key_click_env = 0.75;
            self.attack_age_s = 0.0;
            self.legato_attack = false;
            self.vibrato_onset = 0.0;

            let attack_ms = match self.model {
                WindsV3Model::Tuba | WindsV3Model::FrenchHorn => {
                    44.0 - 20.0 * self.note_velocity
                }
                WindsV3Model::Trombone | WindsV3Model::Shakuhachi => {
                    34.0 - 16.0 * self.note_velocity
                }
                WindsV3Model::Trumpet => 20.0 - 11.0 * self.note_velocity,
                _ => 26.0 - 14.0 * self.note_velocity,
            };
            self.breath_gate
                .set_time_ms(attack_ms.max(6.0), self.sample_rate);
        }
        self.breath_gate.set_target(1.0);
    }

    fn note_off(&mut self, note: u8) {
        if self.active_note == Some(note) {
            self.active_note = None;
            let rel_ms = match self.model {
                WindsV3Model::Tuba | WindsV3Model::FrenchHorn => 62.0,
                WindsV3Model::Trombone => 50.0,
                _ => 38.0,
            };
            self.breath_gate.set_time_ms(rel_ms, self.sample_rate);
            self.breath_gate.set_target(0.0);
        }
    }

    #[inline]
    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
            SympEventKind::NoteOff { note } => self.note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => {
                        self.p_vibrato_depth = v;
                        self.s_vib_depth.set_target(v);
                    }
                    2 | 11 => {
                        self.p_breath_pressure = v;
                        self.s_breath.set_target(v);
                    }
                    71 => {
                        self.p_embouchure_bite = v;
                        self.s_embouchure.set_target(v);
                    }
                    74 => {
                        self.p_bore_flare = v;
                        self.s_bore_flare.set_target(v);
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                let v = pressure.clamp(0.0, 1.0);
                self.p_growl = v;
                self.s_growl.set_target(v);
            }
            SympEventKind::ParamSet { id, norm } => {
                let v = norm.clamp(0.0, 1.0);
                match id {
                    symp_model::ParamId::Expression => {
                        self.p_breath_pressure = v;
                        self.s_breath.set_target(v);
                    }
                    symp_model::ParamId::BowPressure => {
                        self.p_embouchure_bite = v;
                        self.s_embouchure.set_target(v);
                    }
                    symp_model::ParamId::RosinNoise => {
                        self.p_subtone_air = v;
                        self.s_subtone.set_target(v);
                    }
                    symp_model::ParamId::VibratoDepth => {
                        self.p_vibrato_depth = v;
                        self.s_vib_depth.set_target(v);
                    }
                    symp_model::ParamId::VibratoRate => {
                        let hz = 2.0 + 7.0 * v;
                        self.p_vibrato_rate_hz = hz;
                        self.s_vib_rate.set_target(hz);
                    }
                    symp_model::ParamId::PortamentoMs => {
                        self.p_glide_time = v;
                    }
                    symp_model::ParamId::RoomMix => {
                        self.p_room_mix = v;
                        self.s_room_mix.set_target(v);
                    }
                    symp_model::ParamId::MasterGain => {
                        self.p_master = v;
                        self.s_master.set_target(v);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn process_voice_stereo(&mut self) -> (f32, f32) {
        let fs = self.sample_rate;
        let geom = self.model.geometry();

        // Continuous smoothed controls
        let breath_ctrl = self.s_breath.next();
        let embouchure = self.s_embouchure.next();
        let subtone = self.s_subtone.next();
        let growl = self.s_growl.next();
        let flutter = self.s_flutter.next();
        let vib_depth = self.s_vib_depth.next();
        let vib_rate = self.s_vib_rate.next();
        let reg_vent = self.s_register_vent.next();
        let bore_flare = self.s_bore_flare.next();
        let tonehole_ctrl = self.s_tonehole.next();
        let shockwave_ctrl = self.s_shockwave.next();
        let mute_stem = self.s_mute_stem.next();
        let stereo_rad = self.s_stereo_rad.next();

        // White noise & slow organic human air-stream micro-drift (~1.6 Hz)
        let white = self.rng.next_bipolar();
        let drift_pole = lp_pole(1.6, fs);
        self.human_drift_lp = (1.0 - drift_pole) * white + drift_pole * self.human_drift_lp;
        let human_drift = (self.human_drift_lp * 12.0).clamp(-1.0, 1.0);

        // Articulation transient decays
        self.tongue_env *= sr_decay(0.018, fs);
        self.scoop_env *= sr_decay(0.030, fs);
        self.legato_dip_env *= sr_decay(0.024, fs);
        self.key_click_env *= sr_decay(0.004, fs);

        // Delayed human vibrato onset
        if self.active_note.is_some() {
            self.vibrato_onset = (self.vibrato_onset + 1.0 / (0.32 * fs)).min(1.0);
        } else {
            self.vibrato_onset = (self.vibrato_onset - 1.0 / (0.09 * fs)).max(0.0);
        }
        self.vibrato_phase += (vib_rate + 0.16 * human_drift) / fs;
        if self.vibrato_phase >= 1.0 {
            self.vibrato_phase -= 1.0;
        }
        let vib_wave = (self.vibrato_phase * TAU).sin();
        let vib_env = self.vibrato_onset * self.vibrato_onset;
        let vib_semi = vib_wave * vib_depth * 0.18 * vib_env;

        // 32 Hz vocal-tract growl AM
        self.growl_phase += (32.0 + 2.2 * human_drift) / fs;
        if self.growl_phase >= 1.0 {
            self.growl_phase -= 1.0;
        }
        let growl_wave = (self.growl_phase * TAU).sin();
        let growl_am = 1.0 - growl * 0.36 * (0.5 + 0.5 * growl_wave);

        // 26 Hz flutter-tongue trill
        self.flutter_phase += (26.0 + 1.4 * human_drift) / fs;
        if self.flutter_phase >= 1.0 {
            self.flutter_phase -= 1.0;
        }
        let flutter_wave = (self.flutter_phase * TAU).sin();
        let flutter_am = 1.0 - flutter * 0.50 * (0.5 + 0.5 * flutter_wave);

        // Startup embouchure scoop + M1/M2 [0, 80 ms] trajectory (decays strictly to 0.0 by 80 ms)
        let profile = winds_acoustic_profile(self.model.as_index());
        let (scoop_gate, attack_cents, attack_burst) = if self.attack_age_s < WINDS_ATTACK_WINDOW_S
        {
            let t_norm = (self.attack_age_s / WINDS_ATTACK_WINDOW_S).clamp(0.0, 1.0);
            let leg_scale = if self.legato_attack { 0.25 } else { 1.0 };
            let tail_fade = ((1.0 - t_norm) * 4.0).clamp(0.0, 1.0);
            let c = eval_curve_16(&profile.attack_pitch_cents, t_norm)
                * leg_scale
                * self.calibration.scoop_cents_scale;
            let b = eval_curve_16(&profile.attack_noise_burst, t_norm)
                * leg_scale
                * tail_fade
                * self.calibration.attack_burst_scale;
            self.attack_age_s += 1.0 / fs;
            (1.0 - t_norm, c, b)
        } else {
            (0.0, 0.0, 0.0)
        };

        let scoop_semi = match geom.exciter {
            WindsV3Exciter::LipValve => -0.16 * self.scoop_env * scoop_gate,
            WindsV3Exciter::AirJet => -0.18 * self.scoop_env * scoop_gate,
            WindsV3Exciter::SingleReed => -0.14 * self.scoop_env * scoop_gate,
        } * self.calibration.scoop_cents_scale
            + attack_cents * 0.01;

        let (f_lo, f_hi) = geom.pitch_range_hz;
        let midi_pitch =
            self.pitch_sm.next() + self.pitch_bend_semi + vib_semi + scoop_semi;
        let base_freq = midi_note_to_hz(midi_pitch).clamp(f_lo, f_hi);

        // Register-vent overblowing: smoothly shifts effective standing-wave mode when reg_vent > 0.55
        let overblow_mult = if reg_vent > 0.55 {
            if geom.bore_profile == BoreProfile::CylindricalStopped {
                3.0 // Clarinet 12th register key
            } else {
                2.0 // Sax / Oboe / Flute / Brass octave overblow
            }
        } else {
            1.0
        };
        let target_freq = (base_freq * overblow_mult).clamp(f_lo, (fs * 0.36).min(3600.0));
        let period = (fs / target_freq).clamp(6.0, (MAX_BORE_DELAY - 16) as f32);

        let gate = self.breath_gate.next();
        if gate < 1e-5 && self.last_bore_p.abs() < 1e-5 {
            return (0.0, 0.0);
        }

        // Coupled breath pressure (CC2/CC11 + velocity + tongue burst + vibrato/growl/flutter AM)
        let legato_scale = 1.0 - 0.22 * self.legato_dip_env;
        let breath_am = 1.0 + 0.025 * human_drift + 0.05 * vib_wave * vib_depth * vib_env;
        let raw_dyn = (breath_ctrl * (0.42 + 0.58 * self.note_velocity) * legato_scale
            + 0.16 * self.tongue_env)
            .clamp(0.0, 1.0);
        let p_breath = gate * (0.28 + 0.72 * raw_dyn) * breath_am * growl_am * flutter_am;

        // Exact phase-delay compensation for viscothermal 1-pole LP in the waveguide loop
        let lp_delay = lp_phase_delay_samples(self.last_refl_pole, target_freq, fs);
        let eff_refl_gain = (geom.refl_gain * self.calibration.refl_gain_scale).clamp(0.80, 0.994);
        let damp_scale = self.calibration.viscothermal_damp_scale.clamp(0.25, 2.0);
        let slope_scale = self.calibration.exciter_slope_scale.clamp(0.50, 1.60);
        let res_params = self.calibration.residual_params();

        // Advance excitation cycle phase & compute pitch-synchronous 24 dB/oct residual shaper
        self.osc_phase += TAU * target_freq / fs;
        if self.osc_phase >= TAU {
            self.osc_phase -= TAU;
        }
        let fund_pole = lp_pole((target_freq * 1.35).clamp(40.0, fs * 0.40), fs);
        self.fund_lp = (1.0 - fund_pole) * self.last_bore_p + fund_pole * self.fund_lp;
        let fund_rms = self.fund_lp.abs() * 1.1;

        let res_trans_env =
            (self.tongue_env * 0.60 + self.key_click_env * 0.25 + attack_burst * 0.25 * gate)
                .clamp(0.0, 1.5);
        let res_depth = ((0.35 + 0.65 * subtone) * gate).clamp(0.0, 1.2);
        let shaped_res = self.residual_shaper.process(
            white,
            target_freq,
            self.osc_phase,
            fund_rms,
            res_trans_env,
            res_depth,
            &res_params,
            fs,
        );

        // ====================================================================
        // Dedicated Physical Exciter + Bore Waveguide Loop
        // ====================================================================
        let p_bore_out = match geom.exciter {
            WindsV3Exciter::SingleReed => {
                let is_cyl = geom.bore_profile == BoreProfile::CylindricalStopped;
                let bore_d = if is_cyl {
                    (0.5 * period - lp_delay - 0.5).clamp(2.0, (MAX_BORE_DELAY - 16) as f32)
                } else {
                    // Compensate subtle phase lead from conical radiation tilt & reed compliance
                    (period * 1.006 - lp_delay - 0.5).clamp(2.0, (MAX_BORE_DELAY - 16) as f32)
                };

                let delayed = self.bore_delay.read_thiran(bore_d);
                let (refl_lp, pole_used) = self.tonehole.process_loop_refl(
                    delayed,
                    &geom,
                    bore_flare,
                    raw_dyn,
                    damp_scale,
                    fs,
                );
                self.last_refl_pole = pole_used;

                // Register-vent shunt tap attenuates fundamental when partially open
                let vent_tap = if reg_vent > 0.02 && reg_vent <= 0.55 {
                    let v_frac = if is_cyl { 0.333 } else { 0.5 };
                    self.bore_delay.tap_linear((bore_d * v_frac).max(1.5)) * reg_vent * 0.22
                } else {
                    0.0
                };

                // Cylindrical bore inverts pressure at open end (-1); conical bore preserves (+1)
                let p_minus = if is_cyl {
                    -eff_refl_gain * (refl_lp - vent_tap)
                } else {
                    // Conical spherical-wave subtle high-pass radiation tilt (preserve f0 stability at pp)
                    let con_pole = lp_pole(target_freq * 0.38, fs);
                    self.conical_hp_lp =
                        (1.0 - con_pole) * refl_lp + con_pole * self.conical_hp_lp;
                    let conical_wave = refl_lp - 0.08 * self.conical_hp_lp;
                    eff_refl_gain * (conical_wave - vent_tap)
                };

                // Embouchure bite couples to breath pressure; subtone softens reed stiffness.
                // Scale p_mouth into the active Smith reed reflection regime across pp..ff so
                // neither pp under-oscillates nor ff enters the +1.0 closed-reed deadzone.
                let p_reed_breath =
                    gate * (0.42 + 0.34 * raw_dyn) * breath_am * growl_am * flutter_am;
                let p_mouth =
                    p_reed_breath * (0.60 + 0.14 * embouchure) + shaped_res * (0.14 + 0.24 * subtone);
                let dp = p_minus - p_mouth;

                // Single/Double reed reflection table with smooth mouthpiece facing beating
                let eff_offset = (geom.exciter_bias - 0.10 * (embouchure - 0.5) + 0.06 * subtone)
                    .clamp(0.45, 0.85);
                let eff_slope = (geom.exciter_slope
                    * slope_scale
                    * (0.85 + 0.42 * embouchure)
                    * (1.0 - 0.18 * subtone))
                    .clamp(-0.78, -0.24);
                let reed_refl = (eff_offset + eff_slope * dp).clamp(-1.0, 1.0);

                // Smooth asymmetric mouthpiece facing beating saturation (amplitude-preserving pp-to-ff bloom)
                let mut p_plus = p_mouth + dp * reed_refl;
                let reed_bloom = (((raw_dyn - self.calibration.shockwave_threshold)
                    / (1.0 - self.calibration.shockwave_threshold).max(0.1))
                .clamp(0.0, 1.0))
                    * self.calibration.shockwave_bloom_scale;
                let beat_drive = 1.0 + 2.25 * shockwave_ctrl * reed_bloom * (0.5 + 0.5 * embouchure);
                if p_plus.abs() > geom.beating_thresh * 0.65 {
                    let drive = beat_drive.sqrt();
                    let asym = 0.20 * (beat_drive - 1.0);
                    let shaped = self.loop_sat.process(p_plus * drive + asym) - asym * 0.5;
                    p_plus = shaped / (1.0 + 0.10 * (drive - 1.0));
                }
                let p_in = self.loop_sat.process(self.loop_dc.process(p_plus) * 1.12);
                self.bore_delay.push(p_in);
                p_in
            }

            WindsV3Exciter::LipValve => {
                // Brass bore: full-period standing wave + 2-DOF mass-spring lip valve + NESS shockwave.
                // Compensate the ~0.150-cycle phase lead introduced by the resonant outward-striking lip valve.
                let bore_d =
                    (period * 1.150 - lp_delay - 0.5).clamp(2.0, (MAX_BORE_DELAY - 16) as f32);
                let delayed = self.bore_delay.read_thiran(bore_d);
                let (refl_lp, pole_used) = self.tonehole.process_loop_refl(
                    delayed,
                    &geom,
                    bore_flare,
                    raw_dyn,
                    damp_scale,
                    fs,
                );
                self.last_refl_pole = pole_used;

                let p_bore_refl = eff_refl_gain * refl_lp;

                // 2-DOF mass-spring lip valve driven by breath pressure & shaped turbulence (no raw white).
                // Smooth low-dynamic lip-buzz coupling keeps combined pp (vel=0.25, CC11=0.25) cleanly above threshold
                // without shifting mf/ff timbre or shockwave bloom.
                let lip_pp_boost = 1.0 + 0.75 * (1.0 - raw_dyn) * (1.0 - raw_dyn);
                let p_mouth =
                    p_breath * (1.02 + 0.24 * raw_dyn) * lip_pp_boost + shaped_res * 0.10;
                let u_lip = self.lip_valve.step(
                    p_mouth,
                    p_bore_refl,
                    target_freq,
                    embouchure,
                    geom.exciter_bias * (1.14 + 0.08 * raw_dyn),
                    geom.beating_thresh,
                    fs,
                );

                let coupled = p_bore_refl + geom.exciter_slope * slope_scale * 0.48 * u_lip;
                let p_in = self.loop_sat.process(self.loop_dc.process(coupled) * 1.08);
                self.bore_delay.push(p_in);

                // Calibrated nonlinear brass shockwave steepening on propagating wave (velvet pp -> brassy ff)
                let thresh = self.calibration.shockwave_threshold.clamp(0.10, 0.80);
                let shock_amt = ((((raw_dyn - thresh) / (1.0 - thresh).max(0.1)).clamp(0.0, 1.0))
                    .powf(1.15)
                    * shockwave_ctrl
                    * self.calibration.shockwave_bloom_scale)
                    .clamp(0.0, 1.0);
                self.shockwave.process(p_in, shock_amt)
            }

            WindsV3Exciter::AirJet => {
                // Open-open cylindrical / notched bamboo bore + phase-aligned air-jet delay line
                let bore_d = (period - lp_delay - 0.5).clamp(2.0, (MAX_BORE_DELAY - 16) as f32);
                let delayed = self.bore_delay.read_thiran(bore_d);
                let (refl_lp, pole_used) = self.tonehole.process_loop_refl(
                    delayed,
                    &geom,
                    bore_flare,
                    raw_dyn,
                    damp_scale,
                    fs,
                );
                self.last_refl_pole = pole_used;

                // Jet travel delay: 0.5 * period with inverted bore feedback => 0 rad phase error at f0!
                let jet_d = (period * geom.exciter_bias).clamp(2.0, (MAX_JET_DELAY - 16) as f32);
                let u_jet = self.jet_delay.read_thiran(jet_d);

                // Smooth bounded jet-labium deflection nonlinearity (tanh - cubic vortex)
                let j_clamped = u_jet.clamp(-1.4, 1.4);
                let jet_nl = self.jet_sat.process(j_clamped * geom.exciter_slope * slope_scale)
                    - 0.22 * j_clamped * j_clamped * j_clamped;

                // Overblow vortex boosts 2nd-harmonic symmetry breaking
                let vortex = if reg_vent > 0.05 {
                    0.18 * reg_vent * (j_clamped * j_clamped - 0.25)
                } else {
                    0.0
                };

                // Pitch-synchronous shaped chiff turbulence feeds the air jet (no raw white hiss)
                let jet_in = p_breath * (0.52 + 0.24 * embouchure)
                    + shaped_res * (0.55 + 0.85 * subtone)
                    - 0.62 * refl_lp;
                self.jet_delay.push(jet_in.clamp(-2.0, 2.0));

                let bore_in = eff_refl_gain * 0.84 * refl_lp + 0.44 * (jet_nl + vortex);
                let p_in = self.loop_sat.process(self.loop_dc.process(bore_in) * 1.06);
                self.bore_delay.push(p_in);
                p_in
            }
        };

        self.last_bore_p = p_bore_out;

        // ====================================================================
        // Tone-Hole & Bell Formant Radiation + Shaped Residual + Dual Body IR
        // ====================================================================
        let (bell_sig, hole_sig) = self.tonehole.process_radiation(
            p_bore_out,
            &geom,
            bore_flare,
            tonehole_ctrl,
            self.calibration.tonehole_cutoff_scale.clamp(0.30, 1.80),
            self.calibration.formant_mix.clamp(0.15, 1.60),
            fs,
        );

        // Subtle padded key-click / valve micro-transient (decays with key_click_env tau = 4 ms)
        let click_pole = lp_pole(1100.0, fs);
        self.key_click_lp =
            (1.0 - click_pole) * (white * self.key_click_env) + click_pole * self.key_click_lp;
        let mech_click = match geom.exciter {
            WindsV3Exciter::SingleReed => self.key_click_lp * 0.016,
            WindsV3Exciter::AirJet => self.key_click_lp * 0.012,
            WindsV3Exciter::LipValve => self.key_click_lp * 0.009,
        };

        let air_layer = shaped_res * 0.85 + mech_click;

        // Apply brass mute stage (active for LipValve instruments when mute != Open)
        let (bell_post, hole_post) = if geom.exciter == WindsV3Exciter::LipValve
            && self.mute_mode != WindsV3Mute::Open
        {
            let muted = self.mute_filter.process(
                bell_sig * 0.65 + hole_sig * 0.35,
                self.mute_mode,
                mute_stem,
                self.model,
                fs,
            );
            (muted, muted * 0.72)
        } else {
            (bell_sig, hole_sig)
        };

        // Directional Bell vs. Tone-Hole Stereo Radiation:
        // Bell is focused slightly right/center; tone-hole radiation decorrelates smoothly into L/R.
        self.decorr_buf[self.decorr_idx] = hole_post;
        let d_l = ((0.00038 * fs) as usize).clamp(4, STEREO_DECORR_LEN - 4);
        let d_r = ((0.00057 * fs) as usize).clamp(6, STEREO_DECORR_LEN - 4);
        let hole_l = self.decorr_buf[self.decorr_idx.wrapping_sub(d_l) & STEREO_MASK];
        let hole_r = self.decorr_buf[self.decorr_idx.wrapping_sub(d_r) & STEREO_MASK];
        self.decorr_idx = (self.decorr_idx + 1) & STEREO_MASK;

        let width = stereo_rad * 0.42;
        let trim = geom.output_trim;
        let raw_l = (bell_post * (0.62 - 0.10 * width)
            + hole_l * (0.38 + 0.25 * width)
            + air_layer)
            * trim;
        let raw_r = (bell_post * (0.62 + 0.10 * width)
            + hole_r * (0.38 - 0.12 * width)
            + hole_post * (0.14 * width)
            + air_layer)
            * trim;

        // Dual L/R deconvolved body/bell impulse response convolution prior to stereo room
        let ir_l = self.body_ir_l.process_sample(raw_l);
        let ir_r = self.body_ir_r.process_sample(raw_r);
        let ir_mix = self.calibration.body_ir_mix.clamp(0.0, 1.0);
        let body_l = raw_l * (1.0 - ir_mix) + ir_l * ir_mix;
        let body_r = raw_r * (1.0 - ir_mix) + ir_r * ir_mix;

        let out_l = self.out_dc_l.process(body_l);
        let out_r = self.out_dc_r.process(body_r);
        if out_l.is_finite() && out_r.is_finite() {
            (out_l, out_r)
        } else {
            self.clear_acoustic_state();
            (0.0, 0.0)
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

            let (dry_l, dry_r) = self.process_voice_stereo();
            let room_mix = self.s_room_mix.next();
            let master_norm = self.s_master.next();
            let master_db = -24.0 + 30.0 * master_norm;
            let master_lin = 10.0_f32.powf(master_db * 0.05);

            let mono_send = 0.5 * (dry_l + dry_r);
            let (wet_l, wet_r) = self.space.process(mono_send);
            let dry_gain = 1.0 - room_mix * 0.32;

            out_l[i] = soft_limit((dry_l * dry_gain + wet_l * room_mix) * master_lin);
            out_r[i] = soft_limit((dry_r * dry_gain + wet_r * room_mix) * master_lin);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// SympInstrument Implementation
// ============================================================================

impl SympInstrument for SympWindsV3Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.winds_v3"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Winds & Brass V3"
    }

    fn category(&self) -> &'static str {
        "Winds"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        WINDS_V3_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.model.as_index() as f32,
            1 => self.p_breath_pressure,
            2 => self.p_embouchure_bite,
            3 => self.p_subtone_air,
            4 => self.p_tonguing_attack,
            5 => self.p_growl,
            6 => self.p_flutter_tongue,
            7 => self.p_vibrato_depth,
            8 => self.p_vibrato_rate_hz,
            9 => self.p_register_vent,
            10 => self.p_bore_flare,
            11 => self.p_tonehole_cutoff,
            12 => self.p_shockwave_brass,
            13 => self.mute_mode.as_index() as f32,
            14 => self.p_mute_stem,
            15 => self.p_glide_time,
            16 => self.p_stereo_radiation,
            17 => self.p_room_mix,
            18 => self.p_master,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = WINDS_V3_PARAM_SPECS.get(id as usize) else {
            return;
        };
        let v = spec.clamp(value);
        match id {
            0 => {
                let next = WindsV3Model::from_index(v as usize);
                if next != self.model {
                    self.model = next;
                    self.calibration = WindsV3Calibration::for_model(next);
                    let ir = winds_body_ir_48k(next.as_index());
                    self.body_ir_l.load_ir_48k(ir, self.sample_rate);
                    self.body_ir_r.load_ir_48k(ir, self.sample_rate);
                    self.clear_acoustic_state();
                }
            }
            1 => {
                self.p_breath_pressure = v;
                self.s_breath.set_target(v);
            }
            2 => {
                self.p_embouchure_bite = v;
                self.s_embouchure.set_target(v);
            }
            3 => {
                self.p_subtone_air = v;
                self.s_subtone.set_target(v);
            }
            4 => {
                self.p_tonguing_attack = v;
            }
            5 => {
                self.p_growl = v;
                self.s_growl.set_target(v);
            }
            6 => {
                self.p_flutter_tongue = v;
                self.s_flutter.set_target(v);
            }
            7 => {
                self.p_vibrato_depth = v;
                self.s_vib_depth.set_target(v);
            }
            8 => {
                self.p_vibrato_rate_hz = v;
                self.s_vib_rate.set_target(v);
            }
            9 => {
                self.p_register_vent = v;
                self.s_register_vent.set_target(v);
            }
            10 => {
                self.p_bore_flare = v;
                self.s_bore_flare.set_target(v);
            }
            11 => {
                self.p_tonehole_cutoff = v;
                self.s_tonehole.set_target(v);
            }
            12 => {
                self.p_shockwave_brass = v;
                self.s_shockwave.set_target(v);
            }
            13 => {
                let next_mute = WindsV3Mute::from_index(v as usize);
                if next_mute != self.mute_mode {
                    self.mute_mode = next_mute;
                    self.mute_filter.clear();
                }
            }
            14 => {
                self.p_mute_stem = v;
                self.s_mute_stem.set_target(v);
            }
            15 => {
                self.p_glide_time = v;
            }
            16 => {
                self.p_stereo_radiation = v;
                self.s_stereo_rad.set_target(v);
            }
            17 => {
                self.p_room_mix = v;
                self.s_room_mix.set_target(v);
            }
            18 => {
                self.p_master = v;
                self.s_master.set_target(v);
            }
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        WINDS_V3_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(WINDS_V3_PRESET_COUNT - 1);
        let p = WindsV3Preset::ALL[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP Factory",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(WINDS_V3_PRESET_COUNT - 1);
        let p = WindsV3Preset::ALL[idx];
        let model_changed = p.model != self.model;
        let mute_changed = p.mute_mode != self.mute_mode;

        self.model = p.model;
        self.mute_mode = p.mute_mode;
        self.p_breath_pressure = p.breath_pressure;
        self.p_embouchure_bite = p.embouchure_bite;
        self.p_subtone_air = p.subtone_air;
        self.p_tonguing_attack = p.tonguing_attack;
        self.p_growl = p.growl;
        self.p_flutter_tongue = p.flutter_tongue;
        self.p_vibrato_depth = p.vibrato_depth;
        self.p_vibrato_rate_hz = p.vibrato_rate_hz;
        self.p_register_vent = p.register_vent;
        self.p_bore_flare = p.bore_flare;
        self.p_tonehole_cutoff = p.tonehole_cutoff;
        self.p_shockwave_brass = p.shockwave_brass;
        self.p_mute_stem = p.mute_stem;
        self.p_glide_time = p.glide_time;
        self.p_stereo_radiation = p.stereo_radiation;
        self.p_room_mix = p.room_mix;
        self.p_master = p.master;

        self.s_breath.set_target(p.breath_pressure);
        self.s_embouchure.set_target(p.embouchure_bite);
        self.s_subtone.set_target(p.subtone_air);
        self.s_growl.set_target(p.growl);
        self.s_flutter.set_target(p.flutter_tongue);
        self.s_vib_depth.set_target(p.vibrato_depth);
        self.s_vib_rate.set_target(p.vibrato_rate_hz);
        self.s_register_vent.set_target(p.register_vent);
        self.s_bore_flare.set_target(p.bore_flare);
        self.s_tonehole.set_target(p.tonehole_cutoff);
        self.s_shockwave.set_target(p.shockwave_brass);
        self.s_mute_stem.set_target(p.mute_stem);
        self.s_stereo_rad.set_target(p.stereo_radiation);
        self.s_room_mix.set_target(p.room_mix);
        self.s_master.set_target(p.master);

        if model_changed {
            self.calibration = WindsV3Calibration::for_model(p.model);
            let ir = winds_body_ir_48k(p.model.as_index());
            self.body_ir_l.load_ir_48k(ir, self.sample_rate);
            self.body_ir_r.load_ir_48k(ir, self.sample_rate);
            self.clear_acoustic_state();
        } else if mute_changed {
            self.mute_filter.clear();
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        SympWindsV3Engine::set_sample_rate(self, sr);
    }

    fn reset(&mut self) {
        SympWindsV3Engine::reset(self);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympWindsV3Engine::process(self, events, out_l, out_r);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Render `blocks` of 64 stereo samples after a `NoteOn` and return `(rms, peak, mono_tail)`.
    fn render_preset(
        eng: &mut SympWindsV3Engine,
        note: u8,
        blocks: usize,
    ) -> (f32, f32, alloc::vec::Vec<f32>) {
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note,
                velocity: 0.88,
            },
        }];

        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        let mut tail = alloc::vec::Vec::new();
        for blk in 0..blocks {
            let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
            eng.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite stereo sample!");
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
                if blk >= blocks / 2 {
                    tail.push(0.5 * (l + r));
                }
            }
        }
        let rms = (energy / (blocks as f32 * 128.0)).sqrt();
        (rms, peak, tail)
    }

    /// Estimate fundamental frequency via normalized autocorrelation around `expected_hz`.
    fn estimate_pitch_hz(samples: &[f32], fs: f32, expected_hz: f32) -> f32 {
        let lag_min = ((fs / (expected_hz * 1.35)) as usize).max(16);
        let lag_max = ((fs / (expected_hz * 0.65)) as usize).min(samples.len() / 2);
        let n = samples.len().saturating_sub(lag_max);
        let mut best_lag = lag_min;
        let mut best_corr = -1e9_f32;

        for lag in lag_min..=lag_max {
            let mut num = 0.0_f32;
            let mut d0 = 0.0_f32;
            let mut d1 = 0.0_f32;
            for i in 0..n {
                let a = samples[i];
                let b = samples[i + lag];
                num += a * b;
                d0 += a * a;
                d1 += b * b;
            }
            let corr = num / (d0 * d1).sqrt().max(1e-12);
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }
        fs / best_lag as f32
    }

    #[test]
    fn all_16_presets_render_finite_bounded_musical_stereo() {
        // Musical idiomatic test MIDI notes per preset
        let test_notes: [u8; WINDS_V3_PRESET_COUNT] = [
            57, // 0: Tenor Sax Jazz Solo (A3)
            57, // 1: Tenor Sax Subtone Ballad (A3)
            62, // 2: Alto Sax Funk Lead (D4)
            69, // 3: Soprano Sax Lyric (A4)
            62, // 4: Bb Clarinet Classical (D4)
            60, // 5: Bb Clarinet Jazz Warm (C4)
            69, // 6: Concert Oboe Pastoral (A4)
            69, // 7: Concert Bb Trumpet (A4)
            69, // 8: Muted Jazz Trumpet (A4)
            65, // 9: Cup Mute Trumpet (F4)
            57, // 10: Tenor Trombone Heroic (A3)
            57, // 11: Straight Mute Trombone (A3)
            57, // 12: French Horn Orchestral (A3)
            45, // 13: Orchestral Tuba (A2)
            69, // 14: Concert Flute Silver (A4)
            62, // 15: Bamboo Shakuhachi (D4)
        ];

        for idx in 0..WINDS_V3_PRESET_COUNT {
            let mut eng = SympWindsV3Engine::from_preset(48_000.0, idx);
            let meta = eng.preset_meta(idx);
            let (rms, peak, _) = render_preset(&mut eng, test_notes[idx], 320);
            assert!(
                rms > 0.015,
                "Preset {idx} '{}' too quiet: rms={rms}",
                meta.name
            );
            assert!(
                peak <= 1.0,
                "Preset {idx} '{}' exceeded limiter 1.0: peak={peak}",
                meta.name
            );
        }
    }

    #[test]
    fn pitch_stability_on_a4_440hz_and_a3_220hz() {
        let fs = 48_000.0_f32;
        // Test A4 (440 Hz) across all 3 physical exciters: Soprano Sax, Clarinet, Trumpet, Concert Flute
        for &preset_idx in &[3usize, 4, 7, 14] {
            let mut eng = SympWindsV3Engine::from_preset(fs, preset_idx);
            // Disable vibrato & room for clean pitch measurement
            eng.set_param(7, 0.0);
            eng.set_param(17, 0.0);
            let (_, _, tail) = render_preset(&mut eng, 69, 400);
            let est = estimate_pitch_hz(&tail, fs, 440.0);
            let err_pct = ((est - 440.0) / 440.0).abs() * 100.0;
            assert!(
                err_pct < 3.5,
                "Preset {} A4=440Hz pitch error too high: est={est:.2} Hz ({err_pct:.2}%)",
                eng.preset_meta(preset_idx).name
            );
        }

        // Test A3 (220 Hz) across Tenor Sax, Trombone, French Horn
        for &preset_idx in &[0usize, 10, 12] {
            let mut eng = SympWindsV3Engine::from_preset(fs, preset_idx);
            eng.set_param(7, 0.0);
            eng.set_param(17, 0.0);
            let (_, _, tail) = render_preset(&mut eng, 57, 440);
            let est = estimate_pitch_hz(&tail, fs, 220.0);
            let err_pct = ((est - 220.0) / 220.0).abs() * 100.0;
            assert!(
                err_pct < 3.5,
                "Preset {} A3=220Hz pitch error too high: est={est:.2} Hz ({err_pct:.2}%)",
                eng.preset_meta(preset_idx).name
            );
        }
    }

    #[test]
    fn brass_shockwave_blooms_from_pp_to_ff() {
        let fs = 48_000.0_f32;
        for &note in &[60u8, 69u8] {
            let mut eng_pp = SympWindsV3Engine::from_preset(fs, 7); // Concert Bb Trumpet
            eng_pp.set_param(1, 0.38); // pp
            eng_pp.set_param(7, 0.0);
            eng_pp.set_param(17, 0.0);
            let (rms_pp, _, _) = render_preset(&mut eng_pp, note, 340);

            let mut eng_ff = SympWindsV3Engine::from_preset(fs, 7);
            eng_ff.set_param(1, 0.96); // ff shockwave
            eng_ff.set_param(7, 0.0);
            eng_ff.set_param(17, 0.0);
            let (rms_ff, pk_ff, _) = render_preset(&mut eng_ff, note, 340);
            assert!(rms_ff > rms_pp * 1.15, "Expected ff > pp: pp={rms_pp}, ff={rms_ff}");
            assert!(pk_ff <= 1.0);
        }
    }

    #[test]
    fn param_roundtrip_zero_trademarks_and_send_bound() {
        fn assert_send<T: Send>() {}
        assert_send::<SympWindsV3Engine>();

        let mut eng = SympWindsV3Engine::new(48_000.0);
        assert_eq!(eng.instrument_id(), "org.symp.winds_v3");
        assert_eq!(eng.display_name(), "SYMP Winds & Brass V3");
        assert_eq!(eng.category(), "Winds");
        assert_eq!(eng.param_specs().len(), WINDS_V3_PARAM_COUNT);
        assert_eq!(eng.preset_count(), WINDS_V3_PRESET_COUNT);

        const FORBIDDEN: &[&str] = &[
            "swam", "modo", "juno", "moog", "prophet", "rhodes", "dx7",
            "fender", "les paul", "p-bass", "j-bass", "miles",
            "wurlitzer", "marshall", "ampeg", "suitcase",
        ];
        for spec in eng.param_specs() {
            let lower = spec.name.to_ascii_lowercase();
            for &bad in FORBIDDEN {
                assert!(!lower.contains(bad), "Forbidden trademark '{bad}' in param '{}'", spec.name);
            }
            let mid = 0.5 * (spec.min + spec.max);
            let expected = spec.clamp(mid);
            eng.set_param(spec.id, mid);
            let got = eng.get_param(spec.id);
            assert!(
                (got - expected).abs() < 1e-5,
                "Param {} '{}' round-trip failed: expected {expected}, got {got}",
                spec.id,
                spec.name
            );
        }

        for idx in 0..eng.preset_count() {
            let meta = eng.preset_meta(idx);
            for field in [meta.name, meta.category, meta.author] {
                let lower = field.to_ascii_lowercase();
                for &bad in FORBIDDEN {
                    assert!(!lower.contains(bad), "Forbidden trademark '{bad}' in '{field}'");
                }
            }
        }
    }

    #[test]
    fn zero_heap_allocations_in_process_and_controls() {
        let mut eng = SympWindsV3Engine::from_preset(48_000.0, 0);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 69,
                velocity: 0.85,
            },
        }];

        crate::tests::assert_zero_allocs("SympWindsV3Engine::process", || {
            for idx in 0..WINDS_V3_PRESET_COUNT {
                eng.load_preset(idx);
                eng.set_param(1, 0.82);
                for blk in 0..8 {
                    let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                    eng.process(evs, &mut out_l, &mut out_r);
                }
            }
        });
    }

    #[test]
    fn sustain_breath_floor_le_minus_35_db_and_zero_alloc_11_model_switch() {
        fn fft_mag_db_floor(samples: &[f32], f0_hz: f32, fs: f32) -> f32 {
            let n = 2048usize;
            let mut re = [0.0_f32; 2048];
            let mut im = [0.0_f32; 2048];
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
                if (f - k_near * f0_hz).abs() > 0.28 * f0_hz {
                    let m = (re[b] * re[b] + im[b] * im[b]).sqrt();
                    res_e += m * m;
                    res_cnt += 1;
                }
            }
            let res_rms = (res_e / res_cnt.max(1) as f32).sqrt();
            20.0 * (res_rms / f0_pk).max(1e-6).log10()
        }

        let fs = 48_000.0_f32;
        for &(preset_idx, note, f0) in &[
            (0usize, 57u8, 220.0_f32),
            (7usize, 69u8, 440.0_f32),
            (14usize, 69u8, 440.0_f32),
        ] {
            let mut eng = SympWindsV3Engine::from_preset(fs, preset_idx);
            eng.set_param(7, 0.0); // Vibrato Depth = 0
            eng.set_param(17, 0.0); // Room Mix = 0
            let (_, _, tail) = render_preset(&mut eng, note, 360);
            let start = tail.len().saturating_sub(2048);
            let floor_db = fft_mag_db_floor(&tail[start..start + 2048], f0, fs);
            assert!(
                floor_db <= -35.0,
                "Preset {} sustain breath floor too loud: {floor_db:.2} dB (> -35 dB)",
                eng.preset_meta(preset_idx).name
            );
        }

        // Verify zero-alloc switching across all 11 WindsV3Model variants via set_param(0, ...)
        let mut eng = alloc::boxed::Box::new(SympWindsV3Engine::new(fs));
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        crate::tests::assert_zero_allocs("SympWindsV3Engine::11_model_switch", || {
            for model_idx in 0..WindsV3Model::COUNT {
                eng.set_param(0, model_idx as f32);
                eng.process(&[], &mut out_l, &mut out_r);
            }
        });
    }

    #[test]
    fn trumpet_c4_to_g5_pitch_within_15_cents() {
        fn estimate_pitch_parabolic_hz(samples: &[f32], fs: f32, expected_hz: f32) -> f32 {
            let lag_min = ((fs / (expected_hz * 1.35)) as usize).max(16);
            let lag_max = ((fs / (expected_hz * 0.65)) as usize).min(samples.len() / 2);
            let n = samples.len().saturating_sub(lag_max + 2);
            let mut corrs = alloc::vec::Vec::with_capacity(lag_max - lag_min + 3);
            let mut best_i = 0usize;
            let mut best_corr = -1e9_f32;
            for lag in (lag_min - 1)..=(lag_max + 1) {
                let mut num = 0.0_f32;
                let mut d0 = 0.0_f32;
                let mut d1 = 0.0_f32;
                for i in 0..n {
                    let a = samples[i];
                    let b = samples[i + lag];
                    num += a * b;
                    d0 += a * a;
                    d1 += b * b;
                }
                let c = num / (d0 * d1).sqrt().max(1e-12);
                let idx = corrs.len();
                corrs.push(c);
                if lag >= lag_min && lag <= lag_max && c > best_corr {
                    best_corr = c;
                    best_i = idx;
                }
            }
            let c_m = corrs[best_i.saturating_sub(1)];
            let c_0 = corrs[best_i];
            let c_p = corrs[(best_i + 1).min(corrs.len() - 1)];
            let denom = 2.0 * (c_m - 2.0 * c_0 + c_p);
            let delta = if denom.abs() > 1e-9 {
                ((c_m - c_p) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let exact_lag = (lag_min - 1 + best_i) as f32 + delta;
            fs / exact_lag
        }

        let fs = 48_000.0_f32;
        for &note in &[60u8, 67, 72, 76, 79] {
            let mut eng = SympWindsV3Engine::from_preset(fs, 7); // Concert Bb Trumpet
            eng.set_param(7, 0.0); // Vibrato Depth = 0
            eng.set_param(17, 0.0); // Room Mix = 0
            let (_, _, tail) = render_preset(&mut eng, note, 420);
            let expected = 440.0 * 2.0_f32.powf((note as f32 - 69.0) / 12.0);
            let actual = estimate_pitch_parabolic_hz(&tail, fs, expected);
            let cents = 1200.0 * (actual / expected).log2();
            assert!(
                cents.abs() <= 15.0,
                "Trumpet MIDI {note}: actual={actual:.2} Hz expected={expected:.2} Hz ({cents:+.1} cents)"
            );
        }
    }
}
