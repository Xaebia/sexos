//! SYMP OB-X — Clean-Room Pure-Rust 8-Voice Vintage Analog Polysynth (`obx.rs`).
//!
//! Architecture:
//! - 8 polyphonic voices with voice stealing (oldest released, then oldest active)
//! - Dual band-limited PolyBLEP / PolyBLAMP oscillators per voice (Saw, DC-compensated PWM Pulse,
//!   Triangle) with Osc 2 semitone & cent detune, audio-rate X-Mod (Osc 2 -> Osc 1 FM), and
//!   Hard Sync (Osc 1 master -> Osc 2 slave)
//! - Authentic per-voice analog voice-card detune spread & filter variance + stereo pan spread
//! - 2-pole State-Variable Morphing Filter (smooth continuous LP -> Notch -> HP morph, plus
//!   Bandpass switch, 4-pole 24 dB/oct cascade switch, pre-filter ADAA1 drive, and clean
//!   self-oscillation)
//! - Dual sample-rate-invariant ADSR envelopes (Amp + Filter) & multi-target LFO
//! - Stereo BBD-style dual-LFO Chorus + Dattorro Plate Reverb + safety soft limiter
//!
//! Hard real-time & numerical invariants:
//! - Zero external dependencies beyond `symp-model`
//! - Zero heap allocations inside `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, `reset()`
//! - Exact sample-rate-invariant time constants (`exp(-1 / (tau * fs))`)
//! - Bit-deterministic (`DetRng`), zero NaNs/Infs, bounded output (`peak <= 1.0`)

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument, TuningTable};

use crate::primitives::{Adaa1Tanh, PlateReverb, SrDcBlocker};
use crate::rng::DetRng;
use crate::simd_core::{F32x4, SimdCytomicSvf4, VoiceSleepGate};
use crate::smoother::Smoother;
use crate::space::soft_limit;

pub const OBX_MAX_VOICES: usize = 8;
pub const OBX_PARAM_COUNT: usize = 31;
pub const OBX_PRESET_COUNT: usize = 12;

const CHORUS_BUF_LEN: usize = 4096;
const CHORUS_BUF_MASK: usize = CHORUS_BUF_LEN - 1;

// Deterministic per-voice analog card spread profiles (cents factor & pan position in [-1, 1])
const VOICE_DETUNE_PROFILE: [f32; OBX_MAX_VOICES] = [
    -1.00, 0.78, -0.52, 0.94, -0.84, 0.42, -0.28, 0.66,
];
const VOICE_CUTOFF_PROFILE: [f32; OBX_MAX_VOICES] = [
    -0.035, 0.028, -0.018, 0.040, -0.025, 0.015, 0.032, -0.030,
];
const VOICE_PAN_PROFILE: [f32; OBX_MAX_VOICES] = [
    -1.00, 1.00, -0.72, 0.72, -0.44, 0.44, -0.18, 0.18,
];
const VOICE_ENV_PROFILE: [f32; OBX_MAX_VOICES] = [
    -0.032, 0.026, -0.018, 0.035, -0.024, 0.014, 0.029, -0.028,
];

// ============================================================================
// Public Enums, Parameter Specs & Preset Data
// ============================================================================

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObxWave {
    Saw = 0,
    Pulse = 1,
    Tri = 2,
}

impl ObxWave {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Saw,
            1 => Self::Pulse,
            _ => Self::Tri,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObxLfoTarget {
    Filter = 0,
    Pitch = 1,
    Pwm = 2,
    All = 3,
}

impl ObxLfoTarget {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Filter,
            1 => Self::Pitch,
            2 => Self::Pwm,
            _ => Self::All,
        }
    }
}

/// Complete VST/CLAP parameter specification table for SYMP OB-X (31 wired parameters).
pub const OBX_PARAM_SPECS: [ParamSpec; OBX_PARAM_COUNT] = [
    ParamSpec::new(0, "Osc 1 Wave", "Osc", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(1, "Osc 2 Wave", "Osc", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(2, "Osc Mix", "Osc", 0.0, 1.0, 0.5, "", false),
    ParamSpec::new(3, "Osc 2 Semi", "Osc", -24.0, 24.0, 0.0, "st", true),
    ParamSpec::new(4, "Detune", "Osc", -50.0, 50.0, 9.0, "ct", false),
    ParamSpec::new(5, "Pulse Width", "Osc", 0.05, 0.95, 0.50, "", false),
    ParamSpec::new(6, "X-Mod", "Osc", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(7, "Hard Sync", "Osc", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(8, "Voice Spread", "Voice", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(9, "Pan Spread", "Voice", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(10, "Filter Morph", "Filter", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(11, "Filter Bandpass", "Filter", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(12, "Filter 4-Pole", "Filter", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(13, "Cutoff", "Filter", 20.0, 18_000.0, 2200.0, "Hz", false),
    ParamSpec::new(14, "Resonance", "Filter", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(15, "Filter Env Amt", "Filter", -1.0, 1.0, 0.45, "", false),
    ParamSpec::new(16, "Drive", "Filter", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(17, "Amp Attack", "Amp Env", 0.001, 5.0, 0.025, "s", false),
    ParamSpec::new(18, "Amp Decay", "Amp Env", 0.005, 6.0, 0.45, "s", false),
    ParamSpec::new(19, "Amp Sustain", "Amp Env", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(20, "Amp Release", "Amp Env", 0.005, 8.0, 0.45, "s", false),
    ParamSpec::new(21, "Filt Attack", "Filt Env", 0.001, 5.0, 0.04, "s", false),
    ParamSpec::new(22, "Filt Decay", "Filt Env", 0.005, 6.0, 0.65, "s", false),
    ParamSpec::new(23, "Filt Sustain", "Filt Env", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(24, "Filt Release", "Filt Env", 0.005, 8.0, 0.55, "s", false),
    ParamSpec::new(25, "LFO Rate", "LFO", 0.05, 20.0, 2.4, "Hz", false),
    ParamSpec::new(26, "LFO Depth", "LFO", 0.0, 1.0, 0.12, "", false),
    ParamSpec::new(27, "LFO Target", "LFO", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(28, "Chorus", "FX", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(29, "Reverb", "FX", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(30, "Master", "Out", 0.0, 1.0, 0.78, "", false),
];

/// Complete parameter state for a SYMP OB-X patch.
#[derive(Debug, Clone, Copy)]
pub struct ObxPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub osc1_wave: ObxWave,
    pub osc2_wave: ObxWave,
    pub osc_mix: f32,
    pub osc2_semi: f32,
    pub detune_cents: f32,
    pub pulse_width: f32,
    pub x_mod: f32,
    pub hard_sync: bool,
    pub voice_spread: f32,
    pub pan_spread: f32,
    pub filter_morph: f32,
    pub filter_bp: bool,
    pub filter_4pole: bool,
    pub cutoff_hz: f32,
    pub resonance: f32,
    pub filter_env_amt: f32,
    pub drive: f32,
    pub amp_a: f32,
    pub amp_d: f32,
    pub amp_s: f32,
    pub amp_r: f32,
    pub filt_a: f32,
    pub filt_d: f32,
    pub filt_s: f32,
    pub filt_r: f32,
    pub lfo_rate: f32,
    pub lfo_depth: f32,
    pub lfo_target: ObxLfoTarget,
    pub chorus: f32,
    pub reverb: f32,
    pub master: f32,
}

/// 12 trademark-free factory presets showcasing the full SYMP OB-X palette.
pub const OBX_FACTORY_PRESETS: [ObxPreset; OBX_PRESET_COUNT] = [
    // 0: Lush Brass Swell
    ObxPreset {
        name: "Lush Brass Swell",
        category: "Brass",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Saw,
        osc_mix: 0.50,
        osc2_semi: 0.0,
        detune_cents: 11.0,
        pulse_width: 0.50,
        x_mod: 0.0,
        hard_sync: false,
        voice_spread: 0.45,
        pan_spread: 0.72,
        filter_morph: 0.0,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 680.0,
        resonance: 0.28,
        filter_env_amt: 0.62,
        drive: 0.22,
        amp_a: 0.14,
        amp_d: 0.60,
        amp_s: 0.85,
        amp_r: 0.55,
        filt_a: 0.24,
        filt_d: 0.85,
        filt_s: 0.48,
        filt_r: 0.60,
        lfo_rate: 4.5,
        lfo_depth: 0.08,
        lfo_target: ObxLfoTarget::Pitch,
        chorus: 0.35,
        reverb: 0.28,
        master: 0.78,
    },
    // 1: Jump Poly Brass
    ObxPreset {
        name: "Jump Poly Brass",
        category: "Brass",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Saw,
        osc_mix: 0.50,
        osc2_semi: 0.0,
        detune_cents: 14.0,
        pulse_width: 0.50,
        x_mod: 0.0,
        hard_sync: false,
        voice_spread: 0.52,
        pan_spread: 0.80,
        filter_morph: 0.0,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 2400.0,
        resonance: 0.22,
        filter_env_amt: 0.55,
        drive: 0.32,
        amp_a: 0.008,
        amp_d: 0.32,
        amp_s: 0.82,
        amp_r: 0.22,
        filt_a: 0.015,
        filt_d: 0.28,
        filt_s: 0.58,
        filt_r: 0.25,
        lfo_rate: 5.2,
        lfo_depth: 0.04,
        lfo_target: ObxLfoTarget::Pitch,
        chorus: 0.28,
        reverb: 0.20,
        master: 0.80,
    },
    // 2: Cinema Pad
    ObxPreset {
        name: "Cinema Pad",
        category: "Pad",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Pulse,
        osc_mix: 0.48,
        osc2_semi: -12.0,
        detune_cents: 12.0,
        pulse_width: 0.36,
        x_mod: 0.06,
        hard_sync: false,
        voice_spread: 0.65,
        pan_spread: 0.90,
        filter_morph: 0.14,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 520.0,
        resonance: 0.34,
        filter_env_amt: 0.52,
        drive: 0.15,
        amp_a: 0.65,
        amp_d: 1.40,
        amp_s: 0.82,
        amp_r: 1.80,
        filt_a: 0.95,
        filt_d: 1.80,
        filt_s: 0.42,
        filt_r: 1.90,
        lfo_rate: 0.55,
        lfo_depth: 0.28,
        lfo_target: ObxLfoTarget::Pwm,
        chorus: 0.55,
        reverb: 0.48,
        master: 0.76,
    },
    // 3: Warm Analog Strings
    ObxPreset {
        name: "Warm Analog Strings",
        category: "Strings",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Pulse,
        osc_mix: 0.44,
        osc2_semi: 12.0,
        detune_cents: 8.5,
        pulse_width: 0.42,
        x_mod: 0.0,
        hard_sync: false,
        voice_spread: 0.58,
        pan_spread: 0.85,
        filter_morph: 0.08,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 1650.0,
        resonance: 0.18,
        filter_env_amt: 0.26,
        drive: 0.14,
        amp_a: 0.32,
        amp_d: 0.80,
        amp_s: 0.88,
        amp_r: 0.95,
        filt_a: 0.42,
        filt_d: 1.10,
        filt_s: 0.62,
        filt_r: 0.90,
        lfo_rate: 4.8,
        lfo_depth: 0.14,
        lfo_target: ObxLfoTarget::All,
        chorus: 0.62,
        reverb: 0.36,
        master: 0.76,
    },
    // 4: Funky Poly Stab
    ObxPreset {
        name: "Funky Poly Stab",
        category: "Keys",
        osc1_wave: ObxWave::Pulse,
        osc2_wave: ObxWave::Saw,
        osc_mix: 0.55,
        osc2_semi: 0.0,
        detune_cents: 6.0,
        pulse_width: 0.28,
        x_mod: 0.04,
        hard_sync: false,
        voice_spread: 0.28,
        pan_spread: 0.55,
        filter_morph: 0.0,
        filter_bp: false,
        filter_4pole: true,
        cutoff_hz: 420.0,
        resonance: 0.48,
        filter_env_amt: 0.78,
        drive: 0.35,
        amp_a: 0.003,
        amp_d: 0.24,
        amp_s: 0.12,
        amp_r: 0.14,
        filt_a: 0.002,
        filt_d: 0.18,
        filt_s: 0.08,
        filt_r: 0.16,
        lfo_rate: 3.0,
        lfo_depth: 0.05,
        lfo_target: ObxLfoTarget::Filter,
        chorus: 0.18,
        reverb: 0.15,
        master: 0.82,
    },
    // 5: Deep Analog Bass
    ObxPreset {
        name: "Deep Analog Bass",
        category: "Bass",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Pulse,
        osc_mix: 0.45,
        osc2_semi: -12.0,
        detune_cents: 5.0,
        pulse_width: 0.50,
        x_mod: 0.0,
        hard_sync: false,
        voice_spread: 0.12,
        pan_spread: 0.15,
        filter_morph: 0.0,
        filter_bp: false,
        filter_4pole: true,
        cutoff_hz: 260.0,
        resonance: 0.36,
        filter_env_amt: 0.68,
        drive: 0.45,
        amp_a: 0.003,
        amp_d: 0.38,
        amp_s: 0.65,
        amp_r: 0.15,
        filt_a: 0.004,
        filt_d: 0.26,
        filt_s: 0.18,
        filt_r: 0.18,
        lfo_rate: 1.5,
        lfo_depth: 0.0,
        lfo_target: ObxLfoTarget::Filter,
        chorus: 0.0,
        reverb: 0.06,
        master: 0.84,
    },
    // 6: Glassy Bell Lead
    ObxPreset {
        name: "Glassy Bell Lead",
        category: "Lead",
        osc1_wave: ObxWave::Tri,
        osc2_wave: ObxWave::Tri,
        osc_mix: 0.45,
        osc2_semi: 19.0,
        detune_cents: 3.0,
        pulse_width: 0.50,
        x_mod: 0.48,
        hard_sync: false,
        voice_spread: 0.22,
        pan_spread: 0.58,
        filter_morph: 0.38,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 2800.0,
        resonance: 0.42,
        filter_env_amt: 0.35,
        drive: 0.12,
        amp_a: 0.004,
        amp_d: 1.25,
        amp_s: 0.18,
        amp_r: 0.90,
        filt_a: 0.004,
        filt_d: 0.85,
        filt_s: 0.25,
        filt_r: 0.70,
        lfo_rate: 5.5,
        lfo_depth: 0.10,
        lfo_target: ObxLfoTarget::Pitch,
        chorus: 0.32,
        reverb: 0.42,
        master: 0.78,
    },
    // 7: Detuned Super Pad
    ObxPreset {
        name: "Detuned Super Pad",
        category: "Pad",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Saw,
        osc_mix: 0.50,
        osc2_semi: 0.0,
        detune_cents: 24.0,
        pulse_width: 0.50,
        x_mod: 0.0,
        hard_sync: false,
        voice_spread: 0.88,
        pan_spread: 1.00,
        filter_morph: 0.06,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 1150.0,
        resonance: 0.24,
        filter_env_amt: 0.38,
        drive: 0.18,
        amp_a: 0.55,
        amp_d: 1.20,
        amp_s: 0.88,
        amp_r: 1.65,
        filt_a: 0.80,
        filt_d: 1.60,
        filt_s: 0.52,
        filt_r: 1.50,
        lfo_rate: 0.35,
        lfo_depth: 0.22,
        lfo_target: ObxLfoTarget::Filter,
        chorus: 0.68,
        reverb: 0.50,
        master: 0.75,
    },
    // 8: Dark Synthwave Arp
    ObxPreset {
        name: "Dark Synthwave Arp",
        category: "Pluck",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Pulse,
        osc_mix: 0.46,
        osc2_semi: -12.0,
        detune_cents: 7.0,
        pulse_width: 0.32,
        x_mod: 0.0,
        hard_sync: false,
        voice_spread: 0.32,
        pan_spread: 0.60,
        filter_morph: 0.0,
        filter_bp: false,
        filter_4pole: true,
        cutoff_hz: 360.0,
        resonance: 0.44,
        filter_env_amt: 0.72,
        drive: 0.28,
        amp_a: 0.002,
        amp_d: 0.22,
        amp_s: 0.20,
        amp_r: 0.18,
        filt_a: 0.002,
        filt_d: 0.16,
        filt_s: 0.10,
        filt_r: 0.18,
        lfo_rate: 1.8,
        lfo_depth: 0.12,
        lfo_target: ObxLfoTarget::Pwm,
        chorus: 0.40,
        reverb: 0.24,
        master: 0.80,
    },
    // 9: Velvet Keys
    ObxPreset {
        name: "Velvet Keys",
        category: "Keys",
        osc1_wave: ObxWave::Tri,
        osc2_wave: ObxWave::Pulse,
        osc_mix: 0.38,
        osc2_semi: 12.0,
        detune_cents: 4.5,
        pulse_width: 0.46,
        x_mod: 0.05,
        hard_sync: false,
        voice_spread: 0.30,
        pan_spread: 0.52,
        filter_morph: 0.0,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 1250.0,
        resonance: 0.16,
        filter_env_amt: 0.36,
        drive: 0.14,
        amp_a: 0.008,
        amp_d: 0.95,
        amp_s: 0.42,
        amp_r: 0.48,
        filt_a: 0.010,
        filt_d: 0.65,
        filt_s: 0.28,
        filt_r: 0.42,
        lfo_rate: 3.4,
        lfo_depth: 0.14,
        lfo_target: ObxLfoTarget::Pwm,
        chorus: 0.45,
        reverb: 0.30,
        master: 0.78,
    },
    // 10: Sync Lead
    ObxPreset {
        name: "Sync Lead",
        category: "Lead",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Saw,
        osc_mix: 0.72,
        osc2_semi: 7.0,
        detune_cents: 12.0,
        pulse_width: 0.50,
        x_mod: 0.12,
        hard_sync: true,
        voice_spread: 0.24,
        pan_spread: 0.40,
        filter_morph: 0.0,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 1950.0,
        resonance: 0.38,
        filter_env_amt: 0.60,
        drive: 0.42,
        amp_a: 0.005,
        amp_d: 0.35,
        amp_s: 0.85,
        amp_r: 0.24,
        filt_a: 0.008,
        filt_d: 0.42,
        filt_s: 0.45,
        filt_r: 0.28,
        lfo_rate: 5.8,
        lfo_depth: 0.18,
        lfo_target: ObxLfoTarget::Pitch,
        chorus: 0.24,
        reverb: 0.22,
        master: 0.80,
    },
    // 11: Space Sweep
    ObxPreset {
        name: "Space Sweep",
        category: "FX",
        osc1_wave: ObxWave::Saw,
        osc2_wave: ObxWave::Pulse,
        osc_mix: 0.52,
        osc2_semi: 7.0,
        detune_cents: 16.0,
        pulse_width: 0.30,
        x_mod: 0.26,
        hard_sync: false,
        voice_spread: 0.72,
        pan_spread: 0.95,
        filter_morph: 0.48,
        filter_bp: false,
        filter_4pole: false,
        cutoff_hz: 780.0,
        resonance: 0.74,
        filter_env_amt: 0.65,
        drive: 0.22,
        amp_a: 0.45,
        amp_d: 1.50,
        amp_s: 0.75,
        amp_r: 2.20,
        filt_a: 1.20,
        filt_d: 2.00,
        filt_s: 0.35,
        filt_r: 2.00,
        lfo_rate: 0.42,
        lfo_depth: 0.48,
        lfo_target: ObxLfoTarget::Filter,
        chorus: 0.58,
        reverb: 0.56,
        master: 0.76,
    },
];

// ============================================================================
// Internal Band-Limited Oscillators, Morphing SVF, ADSR & Stereo Chorus
// ============================================================================

#[inline]
fn exp_coeff(tau_sec: f32, sample_rate: f32) -> f32 {
    let samples = (tau_sec.max(0.0005) * sample_rate.max(8000.0)).max(1.0);
    1.0 - (-1.0 / samples).exp()
}

#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if dt <= 1e-7 {
        return 0.0;
    }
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
fn poly_blamp(t: f32, dt: f32) -> f32 {
    if dt <= 1e-7 {
        return 0.0;
    }
    if t < dt {
        let u = t / dt - 1.0;
        -0.333_333_34 * u * u * u * dt
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt + 1.0;
        0.333_333_34 * u * u * u * dt
    } else {
        0.0
    }
}

#[inline]
fn render_wave(wave: ObxWave, p: f32, dt: f32, pw: f32) -> f32 {
    match wave {
        ObxWave::Saw => (2.0 * p - 1.0) - poly_blep(p, dt),
        ObxWave::Pulse => {
            let w = pw.clamp(0.05, 0.95);
            let mut y = if p < w { 1.0 } else { -1.0 };
            y += poly_blep(p, dt);
            let mut p2 = p - w;
            if p2 < 0.0 {
                p2 += 1.0;
            }
            y -= poly_blep(p2, dt);
            y - (2.0 * w - 1.0)
        }
        ObxWave::Tri => {
            let naive = if p < 0.5 { 4.0 * p - 1.0 } else { 3.0 - 4.0 * p };
            let mut p2 = p + 0.5;
            if p2 >= 1.0 {
                p2 -= 1.0;
            }
            naive + 8.0 * poly_blamp(p, dt) - 8.0 * poly_blamp(p2, dt)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct AdsrEnv {
    stage: EnvStage,
    level: f32,
}

impl AdsrEnv {
    const fn new() -> Self {
        Self {
            stage: EnvStage::Idle,
            level: 0.0,
        }
    }

    fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.level = 0.0;
    }

    fn trigger(&mut self) {
        self.stage = EnvStage::Attack;
    }

    fn release(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    #[inline]
    fn is_idle(&self) -> bool {
        self.stage == EnvStage::Idle
    }

    #[inline]
    fn next(&mut self, a: f32, d: f32, s: f32, r: f32, sr: f32) -> f32 {
        match self.stage {
            EnvStage::Idle => {
                self.level = 0.0;
            }
            EnvStage::Attack => {
                // Concave analog RC attack (target = 1.25 asymptotic curve for snappy transients)
                let c = exp_coeff(a * 0.62, sr);
                self.level += c * (1.25 - self.level);
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                let c = exp_coeff(d * 0.32, sr);
                self.level += c * (s - self.level);
                if (self.level - s).abs() < 1e-4 {
                    self.level = s;
                    self.stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => {
                let c = exp_coeff(0.01, sr);
                self.level += c * (s - self.level);
            }
            EnvStage::Release => {
                let c = exp_coeff(r * 0.35, sr);
                self.level += c * (0.0 - self.level);
                if self.level < 1e-4 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
            }
        }
        self.level
    }
}

/// Slow deterministic per-voice analog thermal drift (smooth random walk in `[-1, 1]`).
#[derive(Debug, Clone, Copy)]
struct ObxThermalDrift {
    value: f32,
    target: f32,
    phase: f32,
    rate_hz: f32,
    init_value: f32,
    init_target: f32,
    init_phase: f32,
}

impl ObxThermalDrift {
    fn new(rng: &mut DetRng) -> Self {
        let init_value = rng.next_bipolar() * 0.25;
        let init_target = rng.next_bipolar() * 0.5;
        let init_phase = (rng.next_bipolar() * 0.5 + 0.5) * 0.99;
        Self {
            value: init_value,
            target: init_target,
            phase: init_phase,
            rate_hz: 0.12 + (rng.next_bipolar() * 0.5 + 0.5) * 0.18,
            init_value,
            init_target,
            init_phase,
        }
    }

    fn reset(&mut self) {
        self.value = self.init_value;
        self.target = self.init_target;
        self.phase = self.init_phase;
    }

    #[inline]
    fn next(&mut self, sr: f32, rng: &mut DetRng) -> f32 {
        self.phase += self.rate_hz / sr;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.target = rng.next_bipolar();
        }
        let c = exp_coeff(0.90, sr);
        self.value += c * (self.target - self.value);
        self.value
    }
}

#[derive(Debug, Clone, Copy)]
struct ObxVoice {
    active: bool,
    sleep_gate: VoiceSleepGate,
    gate: bool,
    note: u8,
    velocity: f32,
    age: u64,
    phase1: f32,
    phase2: f32,
    amp_env: AdsrEnv,
    filt_env: AdsrEnv,
    drive_shaper: Adaa1Tanh,
    drift: ObxThermalDrift,
    mpe_pressure: f32,
    mpe_pitch_offset: f32,
    mpe_timbre: f32,
}

impl ObxVoice {
    fn new(sample_rate: f32, rng: &mut DetRng) -> Self {
        let mut sleep_gate = VoiceSleepGate::from_hold_ms(20.0, sample_rate);
        sleep_gate.sleep_now();
        Self {
            active: false,
            sleep_gate,
            gate: false,
            note: 60,
            velocity: 0.0,
            age: 0,
            phase1: 0.0,
            phase2: 0.0,
            amp_env: AdsrEnv::new(),
            filt_env: AdsrEnv::new(),
            drive_shaper: Adaa1Tanh::new(),
            drift: ObxThermalDrift::new(rng),
            mpe_pressure: 0.0,
            mpe_pitch_offset: 0.0,
            mpe_timbre: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        let was_asleep = self.sleep_gate.is_asleep();
        self.sleep_gate = VoiceSleepGate::from_hold_ms(20.0, sample_rate);
        if was_asleep {
            self.sleep_gate.sleep_now();
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.sleep_gate.sleep_now();
        self.gate = false;
        self.velocity = 0.0;
        self.phase1 = 0.0;
        self.phase2 = 0.0;
        self.amp_env.reset();
        self.filt_env.reset();
        self.drive_shaper.clear();
        self.drift.reset();
        self.mpe_pressure = 0.0;
        self.mpe_pitch_offset = 0.0;
        self.mpe_timbre = 0.0;
    }
}

/// Zero-allocation stereo BBD-style analog chorus with warm reconstruction lowpass.
#[derive(Clone)]
struct ObxStereoChorus {
    buf_l: [f32; CHORUS_BUF_LEN],
    buf_r: [f32; CHORUS_BUF_LEN],
    idx: usize,
    lfo_phase: f32,
    lp_l: f32,
    lp_r: f32,
}

impl ObxStereoChorus {
    fn new() -> Self {
        Self {
            buf_l: [0.0; CHORUS_BUF_LEN],
            buf_r: [0.0; CHORUS_BUF_LEN],
            idx: 0,
            lfo_phase: 0.0,
            lp_l: 0.0,
            lp_r: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.idx = 0;
        self.lfo_phase = 0.0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn read_linear(buf: &[f32; CHORUS_BUF_LEN], idx: usize, delay: f32) -> f32 {
        let d = delay.clamp(1.0, (CHORUS_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = idx.wrapping_sub(fl as usize) & CHORUS_BUF_MASK;
        let i1 = idx.wrapping_sub(fl as usize + 1) & CHORUS_BUF_MASK;
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, mix: f32, sr: f32) -> (f32, f32) {
        self.buf_l[self.idx] = in_l;
        self.buf_r[self.idx] = in_r;

        self.lfo_phase += 0.42 / sr;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let s1 = (self.lfo_phase * TAU).sin();
        let s2 = ((self.lfo_phase + 0.5) * TAU).sin();

        let base_ms = 6.5;
        let depth_ms = 2.6;
        let d_l = (base_ms + depth_ms * s1) * 0.001 * sr;
        let d_r = (base_ms + depth_ms * s2) * 0.001 * sr;

        let raw_l = Self::read_linear(&self.buf_l, self.idx, d_l);
        let raw_r = Self::read_linear(&self.buf_r, self.idx, d_r);

        // Authentic BBD reconstruction lowpass (~9.8 kHz, sample-rate invariant)
        let lp_a = (-TAU * 9800.0 / sr.max(8000.0)).exp().clamp(0.05, 0.98);
        self.lp_l = (1.0 - lp_a) * raw_l + lp_a * self.lp_l;
        self.lp_r = (1.0 - lp_a) * raw_r + lp_a * self.lp_r;
        let wet_l = self.lp_l;
        let wet_r = self.lp_r;

        self.idx = (self.idx + 1) & CHORUS_BUF_MASK;

        let m = mix.clamp(0.0, 1.0);
        let out_l = in_l * (1.0 - 0.35 * m) + (0.70 * wet_l + 0.30 * wet_r) * (0.65 * m);
        let out_r = in_r * (1.0 - 0.35 * m) + (0.70 * wet_r + 0.30 * wet_l) * (0.65 * m);
        (out_l, out_r)
    }
}

// ============================================================================
// SYMP OB-X Engine (`SympObxEngine`)
// ============================================================================

/// 8-voice lush vintage analog polysynth implementing `SympInstrument`.
pub struct SympObxEngine {
    sample_rate: f32,
    preset_index: usize,
    params: [f32; OBX_PARAM_COUNT],

    // Per-sample smoothers for zipper-free real-time modulation
    sm_cutoff: Smoother,
    sm_reso: Smoother,
    sm_morph: Smoother,
    sm_pw: Smoother,
    sm_xmod: Smoother,
    sm_osc_mix: Smoother,
    sm_master: Smoother,

    voices: [ObxVoice; OBX_MAX_VOICES],
    /// Two lockstep 4-wide SIMD Cytomic ZDF-SVF banks (stage 1 + 4-pole stage 2).
    simd_svf_s1: [SimdCytomicSvf4; 2],
    simd_svf_s2: [SimdCytomicSvf4; 2],
    voice_counter: u64,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    tuning: TuningTable,
    lfo_phase: f32,
    rng: DetRng,
    rng_init: DetRng,

    chorus: Box<ObxStereoChorus>,
    plate: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympObxEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut rng = DetRng::new(0x0B08_594D_5001_0001);
        let voices = core::array::from_fn(|_| ObxVoice::new(sr, &mut rng));
        let rng_init = rng.clone();
        let mut engine = Self {
            sample_rate: sr,
            preset_index: 0,
            params: [0.0; OBX_PARAM_COUNT],
            sm_cutoff: Smoother::new(2200.0, 8.0, sr),
            sm_reso: Smoother::new(0.25, 8.0, sr),
            sm_morph: Smoother::new(0.0, 8.0, sr),
            sm_pw: Smoother::new(0.5, 8.0, sr),
            sm_xmod: Smoother::new(0.0, 8.0, sr),
            sm_osc_mix: Smoother::new(0.5, 8.0, sr),
            sm_master: Smoother::new(0.78, 8.0, sr),
            voices,
            simd_svf_s1: [SimdCytomicSvf4::new(); 2],
            simd_svf_s2: [SimdCytomicSvf4::new(); 2],
            voice_counter: 0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            tuning: TuningTable::default(),
            lfo_phase: 0.0,
            rng,
            rng_init,
            chorus: Box::new(ObxStereoChorus::new()),
            plate: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
        };
        engine.load_preset(0);
        engine
    }

    pub fn active_preset(&self) -> usize {
        self.preset_index
    }

    /// Install a Scala `.scl` or custom 128-note microtuning table (zero-alloc, RT-safe).
    pub fn set_tuning(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
    }

    /// Read the active 128-note microtuning table.
    pub fn tuning(&self) -> &TuningTable {
        &self.tuning
    }

    pub fn active_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.active && !v.sleep_gate.is_asleep())
            .count()
    }

    fn apply_preset_struct(&mut self, p: &ObxPreset) {
        self.params[0] = p.osc1_wave as u8 as f32;
        self.params[1] = p.osc2_wave as u8 as f32;
        self.params[2] = p.osc_mix;
        self.params[3] = p.osc2_semi;
        self.params[4] = p.detune_cents;
        self.params[5] = p.pulse_width;
        self.params[6] = p.x_mod;
        self.params[7] = if p.hard_sync { 1.0 } else { 0.0 };
        self.params[8] = p.voice_spread;
        self.params[9] = p.pan_spread;
        self.params[10] = p.filter_morph;
        self.params[11] = if p.filter_bp { 1.0 } else { 0.0 };
        self.params[12] = if p.filter_4pole { 1.0 } else { 0.0 };
        self.params[13] = p.cutoff_hz;
        self.params[14] = p.resonance;
        self.params[15] = p.filter_env_amt;
        self.params[16] = p.drive;
        self.params[17] = p.amp_a;
        self.params[18] = p.amp_d;
        self.params[19] = p.amp_s;
        self.params[20] = p.amp_r;
        self.params[21] = p.filt_a;
        self.params[22] = p.filt_d;
        self.params[23] = p.filt_s;
        self.params[24] = p.filt_r;
        self.params[25] = p.lfo_rate;
        self.params[26] = p.lfo_depth;
        self.params[27] = p.lfo_target as u8 as f32;
        self.params[28] = p.chorus;
        self.params[29] = p.reverb;
        self.params[30] = p.master;

        for i in 0..OBX_PARAM_COUNT {
            self.params[i] = OBX_PARAM_SPECS[i].clamp(self.params[i]);
        }

        self.sm_osc_mix.reset(self.params[2]);
        self.sm_pw.reset(self.params[5]);
        self.sm_xmod.reset(self.params[6]);
        self.sm_morph.reset(self.params[10]);
        self.sm_cutoff.reset(self.params[13]);
        self.sm_reso.reset(self.params[14]);
        self.sm_master.reset(self.params[30]);
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let vel = velocity.clamp(0.01, 1.0);
        // 1) Reuse idle voice, else oldest released voice, else oldest active voice
        let mut chosen = 0usize;
        let mut found_idle = false;
        for i in 0..OBX_MAX_VOICES {
            if !self.voices[i].active || self.voices[i].sleep_gate.is_asleep() {
                chosen = i;
                found_idle = true;
                break;
            }
        }
        if !found_idle {
            let mut best_released: Option<(usize, u64)> = None;
            let mut oldest_active: (usize, u64) = (0, u64::MAX);
            for i in 0..OBX_MAX_VOICES {
                let v = &self.voices[i];
                if !v.gate {
                    if best_released.map_or(true, |(_, age)| v.age < age) {
                        best_released = Some((i, v.age));
                    }
                }
                if v.age < oldest_active.1 {
                    oldest_active = (i, v.age);
                }
            }
            chosen = best_released.map(|(i, _)| i).unwrap_or(oldest_active.0);
        }

        self.voice_counter = self.voice_counter.wrapping_add(1);
        let v = &mut self.voices[chosen];
        v.active = true;
        v.sleep_gate.wake();
        v.gate = true;
        v.note = note;
        v.velocity = vel;
        v.age = self.voice_counter;
        v.mpe_pressure = 0.0;
        v.mpe_pitch_offset = 0.0;
        v.mpe_timbre = 0.0;
        // Free-running analog-style phase offset using deterministic PRNG
        v.phase1 = (self.rng.next_bipolar() * 0.5 + 0.5).clamp(0.0, 0.9999);
        v.phase2 = (self.rng.next_bipolar() * 0.5 + 0.5).clamp(0.0, 0.9999);
        v.amp_env.trigger();
        v.filt_env.trigger();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.gate && v.note == note {
                v.gate = false;
                v.amp_env.release();
                v.filt_env.release();
            }
        }
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.note_off(note);
                } else {
                    self.note_on(note, velocity);
                }
            }
            SympEventKind::NoteOff { note } => self.note_off(note),
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::PolyPressure { note, pressure } => {
                let p = pressure.clamp(0.0, 1.0);
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.mpe_pressure = p;
                    }
                }
            }
            SympEventKind::NotePitchOffset { note, semitones } => {
                let st = semitones.clamp(-48.0, 48.0);
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.mpe_pitch_offset = st;
                    }
                }
            }
            SympEventKind::NoteTimbre { note, value } => {
                let t = value.clamp(-1.0, 1.0);
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.mpe_timbre = t;
                    }
                }
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    74 => self.set_param(13, 80.0 * (16_000.0 / 80.0_f32).powf(v)),
                    71 => self.set_param(14, v),
                    91 => self.set_param(29, v),
                    93 => self.set_param(28, v),
                    123 => {
                        for voice in &mut self.voices {
                            voice.gate = false;
                            voice.amp_env.release();
                            voice.filt_env.release();
                        }
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = self.mod_wheel.max(pressure.clamp(0.0, 1.0));
            }
            SympEventKind::ParamSet { id, norm } => {
                let idx = id.index();
                if idx < OBX_PARAM_COUNT {
                    let spec = OBX_PARAM_SPECS[idx];
                    let val = spec.min + norm.clamp(0.0, 1.0) * (spec.max - spec.min);
                    self.set_param(spec.id, val);
                }
            }
        }
    }
}

impl SympInstrument for SympObxEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.obx"
    }

    fn display_name(&self) -> &'static str {
        "SYMP OB-X"
    }

    fn category(&self) -> &'static str {
        "Synth"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &OBX_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < OBX_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= OBX_PARAM_COUNT {
            return;
        }
        let v = OBX_PARAM_SPECS[idx].clamp(value);
        self.params[idx] = v;
        match idx {
            2 => self.sm_osc_mix.set_target(v),
            5 => self.sm_pw.set_target(v),
            6 => self.sm_xmod.set_target(v),
            10 => self.sm_morph.set_target(v),
            13 => self.sm_cutoff.set_target(v),
            14 => self.sm_reso.set_target(v),
            30 => self.sm_master.set_target(v),
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        OBX_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(OBX_PRESET_COUNT - 1);
        let p = &OBX_FACTORY_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(OBX_PRESET_COUNT - 1);
        self.preset_index = idx;
        let p = OBX_FACTORY_PRESETS[idx];
        self.apply_preset_struct(&p);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8000.0);
        self.sample_rate = sr;
        self.sm_cutoff.set_time_ms(8.0, sr);
        self.sm_reso.set_time_ms(8.0, sr);
        self.sm_morph.set_time_ms(8.0, sr);
        self.sm_pw.set_time_ms(8.0, sr);
        self.sm_xmod.set_time_ms(8.0, sr);
        self.sm_osc_mix.set_time_ms(8.0, sr);
        self.sm_master.set_time_ms(8.0, sr);
        for v in &mut self.voices {
            v.set_sample_rate(sr);
        }
        self.plate.set_sample_rate(sr);
        self.dc_l.set_sample_rate(sr, 15.0);
        self.dc_r.set_sample_rate(sr, 15.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        for b in 0..2 {
            self.simd_svf_s1[b].clear();
            self.simd_svf_s2[b].clear();
        }
        self.voice_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.lfo_phase = 0.0;
        self.rng = self.rng_init.clone();
        self.sm_osc_mix.reset(self.params[2]);
        self.sm_pw.reset(self.params[5]);
        self.sm_xmod.reset(self.params[6]);
        self.sm_morph.reset(self.params[10]);
        self.sm_cutoff.reset(self.params[13]);
        self.sm_reso.reset(self.params[14]);
        self.sm_master.reset(self.params[30]);
        self.chorus.clear();
        self.plate.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let sr = self.sample_rate;
        let mut ev_idx = 0usize;

        for i in 0..n {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let osc1_wave = ObxWave::from_u32(self.params[0] as u32);
            let osc2_wave = ObxWave::from_u32(self.params[1] as u32);
            let osc2_semi = self.params[3];
            let detune_cents = self.params[4];
            let hard_sync = self.params[7] >= 0.5;
            let voice_spread = self.params[8];
            let pan_spread = self.params[9];
            let filter_bp = self.params[11] >= 0.5;
            let filter_4pole = self.params[12] >= 0.5;
            let filt_env_amt = self.params[15];
            let drive = self.params[16];
            let amp_a = self.params[17];
            let amp_d = self.params[18];
            let amp_s = self.params[19];
            let amp_r = self.params[20];
            let filt_a = self.params[21];
            let filt_d = self.params[22];
            let filt_s = self.params[23];
            let filt_r = self.params[24];
            let lfo_rate = self.params[25];
            let lfo_depth = self.params[26];
            let lfo_target = ObxLfoTarget::from_u32(self.params[27] as u32);
            let chorus_mix = self.params[28];
            let reverb_mix = self.params[29];
            let osc2_ratio_base = 2.0_f32.powf((osc2_semi + detune_cents * 0.01) / 12.0);

            let osc_mix = self.sm_osc_mix.next();
            let base_pw = self.sm_pw.next();
            let x_mod = self.sm_xmod.next();
            let morph = self.sm_morph.next();
            let base_cutoff = self.sm_cutoff.next();
            let reso = self.sm_reso.next();
            let master = self.sm_master.next();

            // Global LFO
            self.lfo_phase += lfo_rate / sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo_val = (self.lfo_phase * TAU).sin();
            let eff_lfo = lfo_val * (lfo_depth + 0.35 * self.mod_wheel).clamp(0.0, 1.0);

            let (lfo_pitch_semi, lfo_filt_oct, lfo_pw_mod) = match lfo_target {
                ObxLfoTarget::Filter => (0.0, eff_lfo * 2.2, 0.0),
                ObxLfoTarget::Pitch => (eff_lfo * 0.45, 0.0, 0.0),
                ObxLfoTarget::Pwm => (0.0, 0.0, eff_lfo * 0.32),
                ObxLfoTarget::All => (eff_lfo * 0.22, eff_lfo * 0.9, eff_lfo * 0.22),
            };

            let pw = (base_pw + lfo_pw_mod).clamp(0.05, 0.95);
            let tol = 0.20 + 0.80 * voice_spread;
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            let drive_clamped = drive.clamp(0.0, 1.0);
            let drive_gain = 1.0 + 4.5 * drive_clamped;
            let inv_drive_norm = 1.0 / (1.0 + 0.55 * drive_clamped);
            let r_clamped = reso.clamp(0.0, 1.0);
            let k1 = (2.0 * (1.0 - r_clamped * 0.988)).max(1.0 / 18.0);
            let q1 = (1.0 / k1).clamp(0.5, 18.0);
            let k2 = (1.414 - 0.85 * r_clamped).max(0.35);
            let q2 = (1.0 / k2).clamp(0.5, 18.0);

            // Process 8 voices as 2 lockstep 4-wide SIMD filter banks (skipping completely asleep banks).
            for bank in 0..2usize {
                let base_v = bank * 4;
                let bank_has_active = (0..4).any(|lane| {
                    let v = &self.voices[base_v + lane];
                    v.active && !v.sleep_gate.is_asleep()
                });
                if !bank_has_active {
                    for lane in 0..4 {
                        self.voices[base_v + lane].active = false;
                    }
                    continue;
                }

                let mut lane_active = [false; 4];
                let mut lane_amp = [0.0_f32; 4];
                let mut lane_driven = [0.0_f32; 4];
                let mut lane_cutoff = [1000.0_f32; 4];
                let mut lane_lp_w = [1.0_f32; 4];
                let mut lane_hp_w = [0.0_f32; 4];
                let mut any_lane_active = false;

                for lane in 0..4usize {
                    let v_idx = base_v + lane;
                    let v = &mut self.voices[v_idx];
                    if !v.active || v.sleep_gate.is_asleep() {
                        v.active = false;
                        continue;
                    }

                    let env_scale = 1.0 + VOICE_ENV_PROFILE[v_idx] * tol;
                    let amp = v
                        .amp_env
                        .next(amp_a * env_scale, amp_d * env_scale, amp_s, amp_r * env_scale, sr);
                    let fenv = v
                        .filt_env
                        .next(filt_a * env_scale, filt_d * env_scale, filt_s, filt_r * env_scale, sr);

                    if v.amp_env.is_idle() {
                        v.active = false;
                        v.sleep_gate.sleep_now();
                        continue;
                    }

                    lane_active[lane] = true;
                    lane_amp[lane] = amp;
                    any_lane_active = true;

                    // Per-voice vintage detune spread (±18 cents max) + organic thermal drift + Scala/MPE
                    let drift = v.drift.next(sr, &mut self.rng) * tol;
                    let spread_cents =
                        VOICE_DETUNE_PROFILE[v_idx] * voice_spread * 18.0 + drift * 3.5;
                    let tuned_hz = self.tuning.note_to_hz(v.note);
                    let pitch_semi = self.pitch_bend_semi
                        + v.mpe_pitch_offset
                        + lfo_pitch_semi
                        + spread_cents * 0.01;
                    let f1_base = if pitch_semi.abs() > 1e-6 {
                        tuned_hz * 2.0_f32.powf(pitch_semi / 12.0)
                    } else {
                        tuned_hz
                    };
                    let f2 = (f1_base * osc2_ratio_base).clamp(10.0, sr * 0.46);
                    let dt2 = (f2 / sr).clamp(1e-6, 0.46);

                    // Render Osc 2 first so it can drive audio-rate X-Mod into Osc 1
                    let mut osc2_sig = render_wave(osc2_wave, v.phase2, dt2, pw);
                    if hard_sync {
                        // Smooth Hann window across master cycle suppresses hard-sync edge aliasing
                        let sync_win = 0.5 * (1.0 - (v.phase1 * TAU).cos());
                        osc2_sig *= sync_win;
                    }

                    // Audio-rate X-Mod (Osc 2 -> Osc 1 frequency)
                    let f1 = (f1_base * (1.0 + x_mod * 1.35 * osc2_sig)).clamp(10.0, sr * 0.46);
                    let dt1 = (f1 / sr).clamp(1e-6, 0.46);
                    let osc1_sig = render_wave(osc1_wave, v.phase1, dt1, pw);

                    // Advance Osc 1 & handle Hard Sync (Osc 1 master resets Osc 2 slave)
                    let prev_p1 = v.phase1;
                    v.phase1 += dt1;
                    let wrapped1 = v.phase1 >= 1.0;
                    if wrapped1 {
                        v.phase1 -= 1.0;
                    }

                    if hard_sync && wrapped1 {
                        let frac_after_wrap = if dt1 > 1e-7 {
                            (v.phase1 / dt1).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let _ = prev_p1;
                        v.phase2 = (frac_after_wrap * dt2).clamp(0.0, 0.9999);
                    } else {
                        v.phase2 += dt2;
                        if v.phase2 >= 1.0 {
                            v.phase2 -= 1.0;
                        }
                    }

                    let osc_sum = osc1_sig * (1.0 - osc_mix) + osc2_sig * osc_mix;
                    // Subtle even-harmonic analog OTA/CP3 pre-filter warmth before ADAA1 drive
                    let pre = osc_sum * drive_gain;
                    let warm = pre + 0.07 * pre * pre;
                    lane_driven[lane] = v.drive_shaper.process(warm) * inv_drive_norm;

                    // Keyboard tracking + per-voice analog cutoff variance + organic drift + Filter Env + LFO + MPE
                    let kbd_oct = ((v.note as f32 - 60.0) / 12.0) * 0.35;
                    let voice_fc_scale = 1.0 + VOICE_CUTOFF_PROFILE[v_idx] * tol + drift * 0.025;
                    let mpe_cut_oct = v.mpe_pressure * 1.5 + v.mpe_timbre * 1.0;
                    let mod_oct = fenv * filt_env_amt * 5.5 + lfo_filt_oct + kbd_oct + mpe_cut_oct;
                    lane_cutoff[lane] = (base_cutoff * voice_fc_scale * 2.0_f32.powf(mod_oct))
                        .clamp(20.0, sr * 0.44);

                    let m = (morph + v.mpe_timbre * 0.25).clamp(0.0, 1.0);
                    lane_lp_w[lane] = if m <= 0.5 { 1.0 } else { 2.0 * (1.0 - m) };
                    lane_hp_w[lane] = if m >= 0.5 { 1.0 } else { 2.0 * m };
                }

                if !any_lane_active {
                    continue;
                }

                // Lockstep 4-wide SIMD Cytomic ZDF-SVF (2-pole or 4-pole morphing / bandpass)
                self.simd_svf_s1[bank].set_params(lane_cutoff, [q1; 4], sr);
                let (lp1, bp1, hp1) =
                    self.simd_svf_s1[bank].process_all(F32x4::from_array(lane_driven));
                let lp_w_v = F32x4::from_array(lane_lp_w);
                let hp_w_v = F32x4::from_array(lane_hp_w);
                let stage1_vec = if filter_bp {
                    bp1
                } else {
                    lp_w_v * lp1 + hp_w_v * hp1
                };
                let filtered_vec = if !filter_4pole {
                    stage1_vec
                } else {
                    self.simd_svf_s2[bank].set_params(lane_cutoff, [q2; 4], sr);
                    let (lp2, bp2, hp2) = self.simd_svf_s2[bank].process_all(stage1_vec);
                    if filter_bp {
                        bp2
                    } else {
                        lp_w_v * lp2 + hp_w_v * hp2
                    }
                };
                let filtered_arr = filtered_vec.to_array();

                for lane in 0..4usize {
                    if !lane_active[lane] {
                        continue;
                    }
                    let v_idx = base_v + lane;
                    let v = &mut self.voices[v_idx];
                    let amp = lane_amp[lane];
                    // Velocity-sensitive voice gain with polyphonic headroom + MPE pressure lift
                    let voice_sig = filtered_arr[lane]
                        * amp
                        * (0.35 + 0.65 * v.velocity)
                        * (1.0 + v.mpe_pressure * 0.35)
                        * 0.42;
                    if v.amp_env.stage == EnvStage::Attack {
                        v.sleep_gate.wake();
                    } else if v.amp_env.stage == EnvStage::Release || amp <= 1e-4 {
                        if !v.sleep_gate.update_sample(voice_sig) {
                            v.active = false;
                            continue;
                        }
                    } else if voice_sig.abs() > v.sleep_gate.threshold() {
                        v.sleep_gate.wake();
                    }

                    // Equal-power per-voice stereo pan spread
                    let pan = (VOICE_PAN_PROFILE[v_idx] * pan_spread).clamp(-1.0, 1.0);
                    let angle = (pan + 1.0) * 0.25 * PI;
                    sum_l += voice_sig * angle.cos();
                    sum_r += voice_sig * angle.sin();
                }
            }

            // Stereo Analog Chorus
            let (ch_l, ch_r) = self.chorus.process(sum_l, sum_r, chorus_mix, sr);

            // Plate Reverb
            let (rev_l, rev_r) = self.plate.process(ch_l, ch_r, 0.68, 0.38);
            let wet = reverb_mix.clamp(0.0, 1.0);
            let mix_l = ch_l * (1.0 - 0.35 * wet) + rev_l * (0.65 * wet);
            let mix_r = ch_r * (1.0 - 0.35 * wet) + rev_r * (0.65 * wet);

            // DC block + Master Gain + Soft Safety Limiter (guaranteed peak <= 1.0)
            let dl = self.dc_l.process(mix_l) * master * 1.32;
            let dr = self.dc_r.process(mix_r) * master * 1.32;

            out_l[i] = soft_limit(dl);
            out_r[i] = soft_limit(dr);
        }

        // Process any remaining events clamped to the end of the block
        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obx_metadata_and_counts() {
        let engine = Box::new(SympObxEngine::new(48_000.0));
        assert_eq!(engine.instrument_id(), "org.symp.obx");
        assert_eq!(engine.display_name(), "SYMP OB-X");
        assert_eq!(engine.category(), "Synth");
        assert!(engine.param_specs().len() >= 18);
        assert!(engine.preset_count() >= 12);
    }

    #[test]
    fn obx_all_params_round_trip() {
        let mut engine = Box::new(SympObxEngine::new(48_000.0));
        let specs = engine.param_specs();
        for spec in specs {
            let mid = spec.clamp(0.5 * (spec.min + spec.max));
            engine.set_param(spec.id, mid);
            let got = engine.get_param(spec.id);
            assert!(
                (got - mid).abs() < 1e-4,
                "Param {} ({}) did not round-trip: set {mid}, got {got}",
                spec.id,
                spec.name
            );
            // Boundary clamp check
            engine.set_param(spec.id, spec.max + 999.0);
            assert!((engine.get_param(spec.id) - spec.max).abs() < 1e-4);
            engine.set_param(spec.id, spec.min - 999.0);
            assert!((engine.get_param(spec.id) - spec.min).abs() < 1e-4);
        }
    }

    #[test]
    fn obx_all_12_presets_audible_finite_bounded() {
        let mut engine = Box::new(SympObxEngine::new(48_000.0));
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.80 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.80 } },
        ];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        for idx in 0..engine.preset_count() {
            engine.reset();
            engine.load_preset(idx);
            let meta = engine.preset_meta(idx);
            assert!(!meta.name.is_empty());

            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for blk in 0..160 {
                let evs: &[SympEvent] = if blk == 0 { &chord } else { &[] };
                engine.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(l.is_finite() && r.is_finite(), "Non-finite on preset {idx} ({})", meta.name);
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }
            assert!(peak <= 1.0, "Limiter violated on preset {idx} ({}): peak={peak}", meta.name);
            let rms = (energy / (160.0 * 128.0)).sqrt();
            assert!(rms > 0.005, "Preset {idx} ({}) too quiet: rms={rms}", meta.name);
        }
    }

    #[test]
    fn obx_morph_filter_and_self_oscillation_bounded() {
        let mut engine = Box::new(SympObxEngine::new(48_000.0));
        engine.load_preset(1);
        engine.set_param(14, 1.0); // Max resonance (self-oscillation)
        engine.set_param(16, 1.0); // Max drive
        engine.set_param(13, 1200.0);

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 },
        }];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        // Sweep morph continuously from LP (0.0) -> Notch (0.5) -> HP (1.0), plus BP and 4-pole
        for step in 0..24 {
            let morph = (step as f32 / 23.0).clamp(0.0, 1.0);
            engine.set_param(10, morph);
            engine.set_param(11, if step % 6 == 5 { 1.0 } else { 0.0 });
            engine.set_param(12, if step >= 12 { 1.0 } else { 0.0 });
            let evs: &[SympEvent] = if step == 0 { &note_on } else { &[] };
            engine.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite());
                assert!(l.abs() <= 1.0 && r.abs() <= 1.0);
            }
        }
    }

    #[test]
    fn obx_bit_deterministic_and_sample_rate_invariant() {
        let mut a = Box::new(SympObxEngine::new(48_000.0));
        let mut b = Box::new(SympObxEngine::new(48_000.0));
        a.load_preset(1);
        b.load_preset(1);
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 62, velocity: 0.85 },
        }];
        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];
        a.process(&evs, &mut al, &mut ar);
        b.process(&evs, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        // 48 kHz vs 96 kHz invariance
        let mut e48 = Box::new(SympObxEngine::new(48_000.0));
        let mut e96 = Box::new(SympObxEngine::new(96_000.0));
        e48.load_preset(1);
        e96.load_preset(1);
        let mut l48 = [0.0_f32; 256];
        let mut r48 = [0.0_f32; 256];
        let mut l96 = [0.0_f32; 512];
        let mut r96 = [0.0_f32; 512];
        let mut energy48 = 0.0_f32;
        let mut energy96 = 0.0_f32;
        for blk in 0..16 {
            let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
            e48.process(e, &mut l48, &mut r48);
            e96.process(e, &mut l96, &mut r96);
            for &s in &l48 {
                assert!(s.is_finite() && s.abs() <= 1.0);
                energy48 += s * s;
            }
            for &s in &l96 {
                assert!(s.is_finite() && s.abs() <= 1.0);
                energy96 += s * s;
            }
        }
        let rms48 = (energy48 / (16.0 * 256.0)).sqrt();
        let rms96 = (energy96 / (16.0 * 512.0)).sqrt();
        assert!(rms48 > 0.01 && rms96 > 0.01);
        let ratio = (rms48 / rms96).max(rms96 / rms48);
        assert!(ratio < 1.5, "Sample rate RMS diverged: rms48={rms48}, rms96={rms96}");
    }

    #[test]
    fn obx_reset_determinism_and_prime_block_invariance() {
        let sr = 48_000.0_f32;
        let total = 1024usize;
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.88 } },
            SympEvent { sample_offset: 137, kind: SympEventKind::NoteOn { note: 67, velocity: 0.82 } },
            SympEvent { sample_offset: 401, kind: SympEventKind::ControlChange { cc: 74, value: 0.65 } },
            SympEvent { sample_offset: 709, kind: SympEventKind::NoteOff { note: 60 } },
        ];

        // 1) Bit-determinism across reset()
        let mut eng = Box::new(SympObxEngine::new(sr));
        eng.load_preset(10); // Sync Lead (exercises windowed hard sync + thermal drift)
        let (mut l1, mut r1) = (vec![0.0; total], vec![0.0; total]);
        let (mut l2, mut r2) = (vec![0.0; total], vec![0.0; total]);
        eng.process(&evs, &mut l1, &mut r1);
        eng.reset();
        eng.load_preset(10);
        eng.process(&evs, &mut l2, &mut r2);
        assert_eq!(l1, l2, "OB-X L not bit-deterministic across reset()");
        assert_eq!(r1, r2, "OB-X R not bit-deterministic across reset()");

        // 2) Prime block-size invariance
        let mut a = Box::new(SympObxEngine::new(sr));
        let mut b = Box::new(SympObxEngine::new(sr));
        a.load_preset(1);
        b.load_preset(1);
        let (mut al, mut ar) = (vec![0.0; total], vec![0.0; total]);
        let (mut bl, mut br) = (vec![0.0; total], vec![0.0; total]);
        a.process(&evs, &mut al, &mut ar);
        let primes = [1usize, 3, 7, 13, 37, 113, 257];
        let mut pos = 0;
        let mut pi = 0;
        while pos < total {
            let len = primes[pi % primes.len()].min(total - pos);
            pi += 1;
            let sub: Vec<SympEvent> = evs
                .iter()
                .filter(|e| (e.sample_offset as usize) >= pos && (e.sample_offset as usize) < pos + len)
                .map(|e| SympEvent { sample_offset: e.sample_offset - pos as u32, kind: e.kind })
                .collect();
            b.process(&sub, &mut bl[pos..pos + len], &mut br[pos..pos + len]);
            pos += len;
        }
        for i in 0..total {
            assert!((al[i] - bl[i]).abs() <= 1e-6);
            assert!((ar[i] - br[i]).abs() <= 1e-6);
        }
    }

    #[test]
    fn voice_sleep_gate_sleeps_after_decay_and_wakes_on_note_on() {
        let mut engine = Box::new(SympObxEngine::new(48_000.0));
        engine.load_preset(1);
        engine.set_param(17, 0.002); // Amp Attack
        engine.set_param(18, 0.02); // Amp Decay
        engine.set_param(19, 0.0); // Amp Sustain = 0 (zero-sustain pluck)
        engine.set_param(20, 0.01); // Amp Release
        engine.set_param(28, 0.0); // Chorus off
        engine.set_param(29, 0.0); // Reverb off

        assert_eq!(engine.active_voice_count(), 0);

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.9,
            },
        }];
        let mut l = [0.0_f32; 256];
        let mut r = [0.0_f32; 256];

        // Trigger note: wakes immediately and produces audible output
        engine.process(&note_on, &mut l, &mut r);
        assert_eq!(engine.active_voice_count(), 1);
        assert!(l.iter().any(|&s| s.abs() > 1e-3), "Expected audible attack");

        // Render ~250 ms without NoteOff: zero-sustain pluck must decay and sleep automatically
        for _ in 0..48 {
            engine.process(&[], &mut l, &mut r);
        }
        assert_eq!(
            engine.active_voice_count(),
            0,
            "Zero-sustain OB-X voice should be gated asleep after decay"
        );

        // Update sample rate while asleep, then trigger a new note to verify immediate wake
        engine.set_sample_rate(96_000.0);
        assert_eq!(engine.active_voice_count(), 0);
        engine.process(&note_on, &mut l, &mut r);
        assert_eq!(engine.active_voice_count(), 1);
        assert!(l.iter().any(|&s| s.abs() > 1e-3), "Expected immediate wake on NoteOn");
    }

    fn estimate_fundamental_hz(samples: &[f32], sample_rate: f32) -> f32 {
        let start = samples.len() / 4;
        let mut crossings = 0usize;
        let mut first_idx = None;
        let mut last_idx = 0usize;
        for i in (start + 1)..samples.len() {
            if samples[i - 1] <= 0.0 && samples[i] > 0.0 {
                if first_idx.is_none() {
                    first_idx = Some(i);
                } else {
                    crossings += 1;
                }
                last_idx = i;
            }
        }
        let first = first_idx.expect("expected zero crossings in steady-state signal");
        assert!(crossings >= 4, "expected at least 4 cycles, got {crossings}");
        let avg_period = (last_idx - first) as f32 / crossings as f32;
        sample_rate / avg_period
    }

    #[test]
    fn obx_scl_microtuning_shifts_pitch_accurately_zero_alloc() {
        let sr = 48_000.0_f32;
        let scl_ji = "\
! 5-limit JI
5-limit Just Intonation
 7
 9/8
 5/4
 4/3
 3/2
 5/3
 15/8
 2/1
";
        let ji_table = TuningTable::from_scl(scl_ji, 60, 261.62558).unwrap();

        let render_note_hz = |tuning: Option<TuningTable>| -> f32 {
            let mut engine = Box::new(SympObxEngine::new(sr));
            engine.load_preset(1);
            engine.set_param(0, ObxWave::Tri as u8 as f32);
            engine.set_param(2, 0.0); // Osc 1 only
            engine.set_param(6, 0.0); // X-Mod off
            engine.set_param(7, 0.0); // Sync off
            engine.set_param(8, 0.0); // Voice spread 0
            engine.set_param(9, 0.0); // Pan center
            engine.set_param(13, 12_000.0); // Open filter
            engine.set_param(14, 0.0); // No resonance
            engine.set_param(15, 0.0); // No filter env
            engine.set_param(16, 0.0); // No drive
            engine.set_param(17, 0.002); // Fast attack
            engine.set_param(19, 1.0); // Full sustain
            engine.set_param(26, 0.0); // LFO off
            engine.set_param(28, 0.0); // Chorus off
            engine.set_param(29, 0.0); // Reverb off
            engine.reset();
            if let Some(t) = tuning {
                engine.set_tuning(t);
            }
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 61, velocity: 0.9 },
            }];
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            crate::tests::assert_zero_allocs("obx_scl", || {
                engine.process(&ev, &mut l, &mut r);
            });
            estimate_fundamental_hz(&l, sr)
        };

        let hz_12tet = render_note_hz(None);
        let hz_ji = render_note_hz(Some(ji_table));

        // 12-TET MIDI 61 = 277.18 Hz; 5-limit JI degree 1 (9/8 above C4) = 294.33 Hz
        assert!(
            (hz_12tet - 277.18).abs() < 2.0,
            "expected ~277.18 Hz in 12-TET, got {hz_12tet:.2} Hz"
        );
        assert!(
            (hz_ji - 294.33).abs() < 2.0,
            "expected ~294.33 Hz in 5-limit JI (9/8), got {hz_ji:.2} Hz"
        );
    }

    #[test]
    fn obx_mpe_per_note_expression_isolation_zero_alloc() {
        let sr = 48_000.0_f32;
        let setup = |engine: &mut SympObxEngine| {
            engine.load_preset(1);
            engine.set_param(8, 0.0); // Voice spread 0
            engine.set_param(9, 0.0); // Pan center
            engine.set_param(13, 800.0);
            engine.set_param(15, 0.0);
            engine.set_param(26, 0.0); // LFO off
            engine.set_param(28, 0.0); // Chorus off
            engine.set_param(29, 0.0); // Reverb off
            engine.reset();
        };

        // 1. Voice-level isolation with 2 simultaneous notes + zero-alloc check
        let mut engine = Box::new(SympObxEngine::new(sr));
        setup(&mut engine);
        let events = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 5.0 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NoteTimbre { note: 67, value: 0.75 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.6 } },
        ];
        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        crate::tests::assert_zero_allocs("obx_mpe", || {
            engine.process(&events, &mut l, &mut r);
        });

        let v60 = engine.voices.iter().find(|v| v.active && v.note == 60).unwrap();
        let v67 = engine.voices.iter().find(|v| v.active && v.note == 67).unwrap();
        assert_eq!(v60.mpe_pitch_offset, 0.0);
        assert_eq!(v60.mpe_timbre, 0.0);
        assert_eq!(v60.mpe_pressure, 0.0);
        assert!((v67.mpe_pitch_offset - 5.0).abs() < 1e-6);
        assert!((v67.mpe_timbre - 0.75).abs() < 1e-6);
        assert!((v67.mpe_pressure - 0.6).abs() < 1e-6);

        // 2. Audio-level isolation: MPE for note 67 does NOT alter note 60; MPE for note 60 DOES alter it
        let mut eng_base = Box::new(SympObxEngine::new(sr));
        let mut eng_other = Box::new(SympObxEngine::new(sr));
        let mut eng_target = Box::new(SympObxEngine::new(sr));
        setup(&mut eng_base);
        setup(&mut eng_other);
        setup(&mut eng_target);

        let mut lb = vec![0.0_f32; 2048];
        let mut rb = vec![0.0_f32; 2048];
        let mut lo = vec![0.0_f32; 2048];
        let mut ro = vec![0.0_f32; 2048];
        let mut lt = vec![0.0_f32; 2048];
        let mut rt = vec![0.0_f32; 2048];

        eng_base.process(
            &[SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } }],
            &mut lb,
            &mut rb,
        );
        eng_other.process(
            &[
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 7.0 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteTimbre { note: 67, value: 0.9 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.9 } },
            ],
            &mut lo,
            &mut ro,
        );
        eng_target.process(
            &[
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NotePitchOffset { note: 60, semitones: 7.0 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteTimbre { note: 60, value: 0.9 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::PolyPressure { note: 60, pressure: 0.9 } },
            ],
            &mut lt,
            &mut rt,
        );

        assert_eq!(lb, lo, "MPE targeting note 67 must not affect note 60 audio");
        let max_diff = lb
            .iter()
            .zip(lt.iter())
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_diff > 0.05,
            "MPE targeting note 60 must audibly change output (max_diff={max_diff})"
        );
    }

    #[test]
    fn obx_punch_loudness_crest_and_stereo_width_calibrated() {
        let sr = 48_000.0_f32;
        let mut eng = Box::new(SympObxEngine::new(sr));
        eng.load_preset(1); // Jump Poly Brass
        eng.reset();
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
        ];
        let mut l = vec![0.0_f32; 12_000];
        let mut r = vec![0.0_f32; 12_000];
        crate::tests::assert_zero_allocs("obx_punch", || {
            eng.process(&chord, &mut l, &mut r);
        });
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        let mut side_sq = 0.0_f64;
        let mut mid_sq = 0.0_f64;
        for (&sl, &sr_s) in l.iter().zip(r.iter()) {
            assert!(sl.is_finite() && sr_s.is_finite());
            peak = peak.max(sl.abs()).max(sr_s.abs());
            sum_sq += (sl * sl + sr_s * sr_s) as f64;
            let m = 0.5 * (sl + sr_s) as f64;
            let s = 0.5 * (sl - sr_s) as f64;
            mid_sq += m * m;
            side_sq += s * s;
        }
        let rms = (sum_sq / (2.0 * l.len() as f64)).sqrt() as f32;
        let rms_db = 20.0 * rms.max(1e-9).log10();
        let crest_db = 20.0 * (peak / rms.max(1e-9)).log10();
        let width = (side_sq / mid_sq.max(1e-12)).sqrt();
        assert!(peak <= 1.0, "OB-X peak exceeded 1.0: {peak}");
        assert!(rms_db > -20.0 && rms_db < -6.0, "OB-X RMS out of calibrated range: {rms_db:.2} dBFS");
        assert!(crest_db > 3.5, "OB-X crest factor too flat: {crest_db:.2} dB");
        assert!(width > 0.10, "OB-X poly chord should have wide stereo field: {width:.4}");
    }

    #[test]
    fn obx_simd_svf4_matches_scalar_cytomic_svf_within_1e4() {
        use crate::primitives::{CytomicSvf, SvfMode};

        let sr = 48_000.0_f32;
        let cutoffs = [310.0_f32, 880.0, 2300.0, 5800.0];
        let q1 = 2.6_f32;

        for mode in [SvfMode::Lp12, SvfMode::Bp12, SvfMode::Hp12, SvfMode::Notch] {
            let mut scalar = [CytomicSvf::new(); 4];
            let mut simd = SimdCytomicSvf4::new();
            let mut max_err = 0.0_f32;

            crate::tests::assert_zero_allocs("obx_simd_svf4_parity", || {
                for i in 0..512usize {
                    let t = i as f32 / sr;
                    let x = [
                        (TAU * 130.0 * t).sin(),
                        (TAU * 277.0 * t).sin(),
                        (TAU * 611.0 * t).sin(),
                        (TAU * 1420.0 * t).sin(),
                    ];
                    let mut sc_out = [0.0_f32; 4];
                    for lane in 0..4 {
                        sc_out[lane] = scalar[lane].process(x[lane], cutoffs[lane], q1, mode, sr);
                    }

                    simd.set_params(cutoffs, [q1; 4], sr);
                    let (lp, bp, hp) = simd.process_all(F32x4::from_array(x));
                    let simd_out = match mode {
                        SvfMode::Lp12 => lp.to_array(),
                        SvfMode::Bp12 => bp.to_array(),
                        SvfMode::Hp12 => hp.to_array(),
                        SvfMode::Notch => (lp + hp).to_array(),
                        SvfMode::Lp24 => unreachable!(),
                    };

                    for lane in 0..4 {
                        max_err = max_err.max((sc_out[lane] - simd_out[lane]).abs());
                    }
                }
            });

            assert!(
                max_err < 1e-4,
                "OB-X SimdCytomicSvf4 diverged from scalar CytomicSvf on {mode:?}: max_err={max_err}"
            );
        }
    }
}
